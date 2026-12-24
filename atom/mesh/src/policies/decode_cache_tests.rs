use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::config::PolicyConfig;
use crate::core::{
    steps::worker::local::MAX_NUM_SEQS_LABEL, DPAwareWorkerBuilder, WorkerLoadGuard, WorkerType,
};
use crate::policies::{
    LoadBalancingPolicy, PolicyFactory, SelectWorkerInfo, SessionAffinityPolicy,
};
use crate::routers::comm::header_utils::PARENT_SESSION_HEADER;

/// `count` ranks of one decode instance, `seats` seats and `pool` KV tokens each.
fn ranks(count: usize, seats: usize, pool: usize) -> Vec<Arc<dyn Worker>> {
    let labels: HashMap<_, _> = [
        (MAX_NUM_SEQS_LABEL.to_string(), seats.to_string()),
        (MAX_POOL_TOKENS_LABEL.to_string(), pool.to_string()),
    ]
    .into();
    (0..count)
        .map(|rank| {
            let worker = DPAwareWorkerBuilder::new("grpc://decode:8000", rank, count)
                .worker_type(WorkerType::Decode)
                .labels(labels.clone())
                .build();
            Arc::new(worker) as Arc<dyn Worker>
        })
        .collect()
}

fn units_held(model: &DecodeCacheModel, worker: &Arc<dyn Worker>, units: &[u64]) -> (usize, usize) {
    let (instance, rank) = model.instance(worker).unwrap();
    let lru = instance.ranks[rank].lock();
    (lru.held.len(), lru.held_prefix(units))
}

#[test]
fn prompt_units_are_atoms_prefix_chained_block_hashes() {
    let tokens: Vec<u32> = (0..1_000).collect();
    let units = prompt_units(&tokens, 256);
    assert_eq!(units.len(), 3, "full units only");
    let hashes = block_hashes(&tokens, 256);
    for (unit, bytes) in units.iter().zip(hashes.as_chunks::<8>().0) {
        assert_eq!(&unit.to_le_bytes(), bytes);
    }
    let mut late_change = tokens.clone();
    late_change[600] = 9_999;
    let theirs = prompt_units(&late_change, 256);
    assert_eq!(theirs[..2], units[..2]);
    assert_ne!(theirs[2], units[2]);
    let mut early_change = tokens;
    early_change[10] = 9_999;
    let theirs = prompt_units(&early_change, 256);
    assert!(theirs.iter().zip(units.iter()).all(|(a, b)| a != b));
}

#[test]
fn a_rank_frees_a_prompt_tail_first_and_evicts_the_oldest_free_unit_first() {
    let (mut lru, now) = (RankLru::new(4), Instant::now());
    assert!(lru.claim(&[1, 2, 3], &mut Vec::new()));
    assert_eq!((lru.vacant, lru.held.len(), lru.free.len()), (1, 3, 0));
    lru.release(&[1, 2, 3], now);
    let order: Vec<u64> = lru.free.values().map(|(unit, _)| *unit).collect();
    assert_eq!(order, [3, 2, 1]);
    // One never-used unit, then the front of the free list: the prompt's tail.
    assert!(lru.claim(&[7, 8], &mut Vec::new()));
    assert_eq!(lru.held_prefix(&[1, 2, 3]), 2);
    assert!(lru.claim(&[9], &mut Vec::new()));
    assert_eq!((lru.held_prefix(&[1, 2, 3]), lru.vacant), (1, 0));
}

#[test]
fn units_two_prompts_share_stay_held_until_both_end() {
    let (mut lru, now) = (RankLru::new(16), Instant::now());
    lru.claim(&[1, 2, 3], &mut Vec::new());
    lru.claim(&[1, 2, 4], &mut Vec::new());
    assert_eq!(
        (lru.held[&1].0, lru.held[&2].0, lru.held[&3].0, lru.vacant),
        (2, 2, 1, 12)
    );
    lru.release(&[1, 2, 3], now);
    assert_eq!((lru.held.len(), lru.free.len()), (3, 1));
    assert_eq!(lru.held_prefix(&[1, 2, 3]), 3);
    lru.release(&[1, 2, 4], now);
    let order: Vec<u64> = lru.free.values().map(|(unit, _)| *unit).collect();
    assert_eq!(order, [3, 4, 2, 1]);
}

#[test]
fn held_prefix_stops_at_the_first_unit_the_rank_lacks() {
    let (mut lru, now) = (RankLru::new(16), Instant::now());
    lru.claim(&[1, 2, 3, 4], &mut Vec::new());
    lru.release(&[1, 2, 3, 4], now);
    lru.claim(&[1, 2, 5], &mut Vec::new());
    assert_eq!(
        lru.held_prefix(&[1, 2, 3, 4]),
        4,
        "held and free units both count"
    );
    assert_eq!(lru.held_prefix(&[1, 2, 6, 3]), 2);
    assert_eq!(lru.held_prefix(&[6, 1, 2]), 0);
    assert_eq!(lru.held_prefix(&[]), 0);
}

#[test]
fn claims_past_the_free_units_over_commit_until_frees_pay_it_back() {
    let (mut lru, now) = (RankLru::new(2), Instant::now());
    assert!(lru.claim(&[1, 2, 3], &mut Vec::new()));
    assert_eq!(lru.vacant, -1);
    lru.release(&[1, 2, 3], now);
    assert_eq!((lru.vacant, lru.free_units()), (0, 2));
    assert_eq!(
        lru.held_prefix(&[1, 2, 3]),
        2,
        "the paid-back unit is the tail"
    );
}

#[test]
fn an_over_commit_past_the_capacity_resets_the_rank() {
    let mut lru = RankLru::new(2);
    assert!(lru.claim(&[1, 2, 3, 4], &mut Vec::new()));
    assert_eq!(lru.vacant, -2);
    assert!(!lru.claim(&[5], &mut Vec::new()));
    assert_eq!(
        (lru.vacant, lru.held.len(), lru.epoch, lru.claimed_total),
        (2, 0, 1, 0)
    );
    assert!(!lru.trusted());
}

#[test]
fn a_rank_models_its_pool_label_in_units_times_the_scale() {
    let cfg = DpSessionCacheConfig {
        pool_scale: 0.5,
        ..Default::default()
    };
    let model = DecodeCacheModel::new(cfg);
    let workers = ranks(2, 32, 6_694_816);
    let (instance, rank) = model.instance(&workers[1]).unwrap();
    assert_eq!(
        (instance.capacity, instance.ranks.len(), rank),
        (13_075, 2, 1)
    );
    let (same, _) = model.instance(&workers[0]).unwrap();
    assert!(Arc::ptr_eq(&instance, &same));
    let unlabelled: Arc<dyn Worker> = Arc::new(
        DPAwareWorkerBuilder::new("grpc://other:8000", 0, 1)
            .worker_type(WorkerType::Decode)
            .build(),
    );
    assert!(model.instance(&unlabelled).is_none());
    assert!(model.lease(&[1, 2, 3], &unlabelled).is_none());
}

#[test]
fn a_worker_registered_again_gets_a_new_model() {
    let model = DecodeCacheModel::new(DpSessionCacheConfig::default());
    let first = ranks(2, 32, 1_000_000);
    let (instance, _) = model.instance(&first[0]).unwrap();
    let again = ranks(2, 32, 1_000_000);
    let (fresh, _) = model.instance(&again[0]).unwrap();
    assert!(!Arc::ptr_eq(&instance, &fresh));
    let (still, _) = model.instance(&again[1]).unwrap();
    assert!(Arc::ptr_eq(&fresh, &still));
}

#[test]
fn a_lease_claims_once_moves_its_claim_and_frees_it_when_dropped() {
    let cfg = DpSessionCacheConfig {
        unit_tokens: 4,
        ..Default::default()
    };
    let model = DecodeCacheModel::new(cfg);
    let workers = ranks(2, 32, 1_000);
    let tokens: Vec<u32> = (0..10).collect();
    let units = model.units(&tokens);
    let mut lease = model.lease(&tokens, &workers[0]).unwrap();
    assert_eq!(lease.rank(), None);
    assert_eq!(units_held(&model, &workers[0], &units), (0, 0));
    lease.claim(0);
    lease.claim(0);
    let (instance, _) = model.instance(&workers[0]).unwrap();
    assert_eq!(
        instance.ranks[0].lock().held[&units[0]].0,
        1,
        "a claim on its rank is kept"
    );
    lease.claim_on(workers[1].as_ref());
    assert_eq!(
        units_held(&model, &workers[0], &units),
        (0, 0),
        "a claim moved before it was sent leaves nothing cached"
    );
    assert_eq!(units_held(&model, &workers[1], &units), (2, 2));
    lease.sent();
    drop(lease);
    assert_eq!(units_held(&model, &workers[1], &units), (0, 2));
    assert!(model.lease(&[], &workers[0]).is_none());
}

#[test]
fn a_lease_never_sent_caches_nothing_and_counts_toward_no_trust() {
    let cfg = DpSessionCacheConfig {
        unit_tokens: 1,
        ..Default::default()
    };
    let model = DecodeCacheModel::new(cfg);
    let workers = ranks(1, 32, 3);
    let tokens = [1u32, 2, 3];
    let units = model.units(&tokens);
    // Another request holds the first unit and was sent: it stays held.
    let mut other = model.lease(&tokens[..1], &workers[0]).unwrap();
    other.claim(0);
    other.sent();
    let mut unsent = model.lease(&tokens, &workers[0]).unwrap();
    unsent.claim(0);
    assert_eq!(units_held(&model, &workers[0], &units), (3, 3));
    drop(unsent);
    assert_eq!(units_held(&model, &workers[0], &units), (1, 1));
    let (instance, _) = model.instance(&workers[0]).unwrap();
    {
        let lru = instance.ranks[0].lock();
        assert!(lru.free.is_empty(), "an unsent claim freed units as cached");
        assert_eq!((lru.claimed_total, lru.vacant), (1, 2));
    }
    // Only the sent claim counts toward trust.
    assert!(model.held(&workers, &[0], &units, 3).is_none());
    let mut sent = model.lease(&tokens, &workers[0]).unwrap();
    sent.claim(0);
    sent.sent();
    drop(sent);
    assert_eq!(units_held(&model, &workers[0], &units), (1, 3));
    assert!(model.held(&workers, &[0], &units, 3).is_some());
}

#[test]
fn an_unsent_claim_dropped_last_leaves_a_cached_prefix_cached() {
    let cfg = DpSessionCacheConfig {
        unit_tokens: 1,
        ..Default::default()
    };
    let tokens = [10u32, 11];
    let claim = |model: &DecodeCacheModel, worker: &Arc<dyn Worker>, sent: bool| {
        let mut lease = model.lease(&tokens, worker).unwrap();
        lease.claim(0);
        if sent {
            lease.sent();
        }
        lease
    };
    // A sent request ended, then one claims the prefix and is never sent.
    let model = DecodeCacheModel::new(cfg);
    let workers = ranks(1, 32, 8);
    let units = model.units(&tokens);
    drop(claim(&model, &workers[0], true));
    drop(claim(&model, &workers[0], false));
    assert_eq!(units_held(&model, &workers[0], &units), (0, 2));
    // Both in flight, either one ending first.
    for sent_first in [true, false] {
        let model = DecodeCacheModel::new(cfg);
        let workers = ranks(1, 32, 8);
        let sent = claim(&model, &workers[0], true);
        let unsent = claim(&model, &workers[0], false);
        if sent_first {
            drop((sent, unsent));
        } else {
            drop((unsent, sent));
        }
        assert_eq!(
            units_held(&model, &workers[0], &units),
            (0, 2),
            "{sent_first}"
        );
    }
    // Unsent before the sent one claims: the sent claim still caches the prefix.
    let model = DecodeCacheModel::new(cfg);
    let workers = ranks(1, 32, 8);
    let unsent = claim(&model, &workers[0], false);
    let sent = claim(&model, &workers[0], true);
    drop((sent, unsent));
    assert_eq!(units_held(&model, &workers[0], &units), (0, 2));
    // Only unsent claims: nothing cached, and the room comes back.
    let model = DecodeCacheModel::new(cfg);
    let workers = ranks(1, 32, 8);
    drop(claim(&model, &workers[0], false));
    assert_eq!(units_held(&model, &workers[0], &units), (0, 0));
    let (instance, _) = model.instance(&workers[0]).unwrap();
    assert_eq!(instance.ranks[0].lock().vacant, 8);
}

#[test]
fn an_unsent_lease_dropped_leaves_the_free_cache_as_it_was() {
    let cfg = DpSessionCacheConfig {
        unit_tokens: 1,
        ..Default::default()
    };
    let model = DecodeCacheModel::new(cfg);
    let workers = ranks(1, 32, 4);
    let lease = |tokens: &[u32]| {
        let mut lease = model.lease(tokens, &workers[0]).unwrap();
        lease.claim(0);
        lease
    };
    let snapshot = || {
        let (instance, _) = model.instance(&workers[0]).unwrap();
        let lru = instance.ranks[0].lock();
        let free: Vec<_> = lru.free.iter().map(|(seq, entry)| (*seq, *entry)).collect();
        (free, lru.free_of.clone(), lru.held.len(), lru.vacant)
    };
    // A warm rank: four free cached units, none vacant.
    let mut warm = lease(&[1, 2, 3, 4]);
    warm.sent();
    drop(warm);
    let before = snapshot();
    assert_eq!((before.0.len(), before.3), (4, 0));
    // Reclaims two warm units and evicts the other two for its new ones, never sent.
    drop(lease(&[1, 2, 7, 8]));
    assert_eq!(snapshot(), before);
    // Over-commits past the free units too.
    drop(lease(&[9, 10, 11, 12, 13, 14]));
    assert_eq!(snapshot(), before);
}

#[test]
fn a_check_that_scanned_before_a_reset_does_not_publish_trust() {
    let cfg = DpSessionCacheConfig {
        unit_tokens: 1,
        ..Default::default()
    };
    let model = DecodeCacheModel::new(cfg);
    let workers = ranks(1, 32, 3);
    let mut warm = model.lease(&[1, 2, 3], &workers[0]).unwrap();
    warm.claim(0);
    warm.sent();
    let (instance, _) = model.instance(&workers[0]).unwrap();
    // A check reads the state and finds every rank trusted ...
    let scanned = instance.trust.load(Ordering::Acquire);
    assert!(instance.ranks[0].lock().trusted());
    // ... then an over-commit resets the rank before the check publishes.
    let mut over = model
        .lease(&(10..17).collect::<Vec<u32>>(), &workers[0])
        .unwrap();
    over.claim(0);
    assert!(!instance.publish_trust(scanned));
    assert!(!instance.trusted());
    drop((warm, over));
}

#[test]
fn models_of_instances_whose_workers_left_are_forgotten() {
    let model = DecodeCacheModel::new(DpSessionCacheConfig::default());
    let labels: HashMap<_, _> = [(MAX_POOL_TOKENS_LABEL.to_string(), "1000000".to_string())].into();
    let worker = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            DPAwareWorkerBuilder::new(url, 0, 1)
                .worker_type(WorkerType::Decode)
                .labels(labels.clone())
                .build(),
        )
    };
    let unlabelled = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            DPAwareWorkerBuilder::new(url, 0, 1)
                .worker_type(WorkerType::Decode)
                .build(),
        )
    };
    let kept = worker("grpc://kept:8000");
    model.instance(&kept).unwrap();
    // A rolling replacement: each instance comes up at a new URL and the last leaves,
    // labelled or not.
    let mut current = worker("grpc://decode-0:8000");
    model.instance(&current).unwrap();
    let mut current_unlabelled = unlabelled("grpc://bare-0:8000");
    assert!(model.instance(&current_unlabelled).is_none());
    for generation in 1..50 {
        let next = worker(&format!("grpc://decode-{generation}:8000"));
        drop(std::mem::replace(&mut current, next));
        model.instance(&current).unwrap();
        assert!(
            model.instances.len() <= 2,
            "{} models kept",
            model.instances.len()
        );
        let next = unlabelled(&format!("grpc://bare-{generation}:8000"));
        drop(std::mem::replace(&mut current_unlabelled, next));
        assert!(model.instance(&current_unlabelled).is_none());
        assert_eq!(model.unlabelled.len(), 1);
    }
    assert!(model.instances.contains_key(kept.base_url()));
    assert!(model.instances.contains_key(current.base_url()));
}

#[test]
fn an_instance_is_trusted_once_each_rank_claimed_its_capacity() {
    let cfg = DpSessionCacheConfig {
        unit_tokens: 1,
        ..Default::default()
    };
    let model = DecodeCacheModel::new(cfg);
    let workers = ranks(2, 32, 3);
    let (all, tokens) = ([0, 1], [1u32, 2, 3]);
    let units = model.units(&tokens);
    assert!(model.held(&workers, &all, &units, 3).is_none());
    let mut first = model.lease(&tokens, &workers[0]).unwrap();
    first.claim(0);
    first.sent();
    assert!(model.held(&workers, &all, &units, 3).is_none());
    let mut second = model.lease(&tokens, &workers[1]).unwrap();
    second.claim(1);
    assert!(
        model.held(&workers, &all, &units, 3).is_none(),
        "a claim not sent yet counts toward no trust"
    );
    second.sent();
    assert_eq!(model.held(&workers, &all, &units, 3), Some(vec![3, 3]));
    // An over-commit past the capacity resets the rank: untrusted again, and the claims
    // from before it release nothing.
    let long: Vec<u32> = (10..17).collect();
    let mut over = model.lease(&long, &workers[0]).unwrap();
    over.claim(0);
    assert!(model.held(&workers, &all, &units, 3).is_none());
    drop((first, over));
    assert_eq!(units_held(&model, &workers[0], &units), (0, 0));
    let open = DecodeCacheModel::new(cfg).without_trust_gate();
    assert_eq!(open.held(&workers, &all, &units, 3), Some(vec![0, 0]));
}

fn cost(index: usize, held: usize, rows: usize, kv: usize, admits: bool) -> RankCost {
    RankCost {
        index,
        held,
        rows,
        kv,
        admits,
        ctx: 0.0,
    }
}

#[test]
fn the_cost_weighs_a_row_against_row_tokens_of_cached_prompt() {
    let pair = |rows: usize| [cost(0, 32_768, rows, 0, true), cost(1, 0, 4, 0, true)];
    assert_eq!(cost_pick(&pair(5), 16_384, true), Some((0, false)));
    assert_eq!(cost_pick(&pair(7), 16_384, true), Some((1, false)));
    // Equal costs: the least KV, then the first or one at random.
    let tie = [
        cost(0, 16_384, 3, 900, true),
        cost(1, 0, 2, 800, true),
        cost(2, 0, 2, 800, true),
    ];
    assert_eq!(cost_pick(&tie, 16_384, true), Some((1, false)));
    for _ in 0..32 {
        let (pick, _) = cost_pick(&tie, 16_384, false).unwrap();
        assert!(pick == 1 || pick == 2);
    }
    let full = [cost(0, 0, 1, 0, false), cost(1, 0, 3, 0, true)];
    assert_eq!(cost_pick(&full, 16_384, true), Some((1, false)));
    let none = [cost(0, 0, 4, 0, false), cost(1, 0, 3, 0, false)];
    assert_eq!(cost_pick(&none, 16_384, true), Some((1, true)));
    assert_eq!(cost_pick(&[], 16_384, true), None);
}

const CFG: DpSessionCacheConfig = DpSessionCacheConfig {
    unit_tokens: 256,
    row_tokens: 16_384,
    warm_tokens: 4_096,
    pool_scale: 1.0,
    ctx_weight: 0.0,
    ctx_temp_ms: 0.5,
    ctx_ms_per_mtok: 1.0,
    group_all: false,
};

/// `dp_session(true, 4)` placing by a model that is trusted from its first request.
fn by_content(late_bind: bool) -> SessionAffinityPolicy {
    let model = DecodeCacheModel::new(CFG).without_trust_gate();
    SessionAffinityPolicy::dp_session(true, 4)
        .with_decode_cache(Arc::new(model), late_bind)
        .with_lowest_ties()
}

/// A `len`-token prompt whose content is `tag`'s, so tags share no unit.
fn prompt(tag: u32, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| tag * 1_000_000 + i).collect()
}

fn headers(session: &str, parent: Option<&str>) -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-correlation-id", session.parse().unwrap());
    if let Some(parent) = parent {
        headers.insert(PARENT_SESSION_HEADER, parent.parse().unwrap());
    }
    headers
}

async fn place(
    policy: &dyn LoadBalancingPolicy,
    ranks: &[Arc<dyn Worker>],
    headers: &http::HeaderMap,
    tokens: &[u32],
) -> (usize, &'static str) {
    let info = SelectWorkerInfo {
        headers: Some(headers),
        tokens: Some(tokens),
        ..Default::default()
    };
    let (selected, decision) = policy.select_with_decision(ranks, &info).await;
    (selected.unwrap(), decision.branch)
}

/// A request sent to `rank`'s engine, holding `kv` tokens.
fn sent(rank: &Arc<dyn Worker>, kv: usize) -> WorkerLoadGuard {
    WorkerLoadGuard::new(rank.clone(), None).with_kv_tokens(kv)
}

/// The prompt cached on `rank` by a request that ran there and ended.
fn cache_on(policy: &SessionAffinityPolicy, rank: &Arc<dyn Worker>, tokens: &[u32]) {
    let mut lease = policy.decode_lease(tokens, rank).unwrap();
    lease.claim_on(rank.as_ref());
    lease.sent();
}

#[tokio::test]
async fn a_warm_session_stays_unless_another_rank_is_more_than_its_cached_rows_lighter() {
    let (policy, ranks) = (by_content(false), ranks(4, 32, 10_000_000));
    let turn = |len| prompt(1, len);
    let session = headers("s", None);
    assert_eq!(
        place(&policy, &ranks, &session, &turn(32_768)).await,
        (0, "new")
    );
    cache_on(&policy, &ranks[0], &turn(32_768));
    // Rank 0 caches 2 rows' worth of the next turn: one row more there keeps it.
    let mut load = vec![sent(&ranks[0], 10)];
    assert_eq!(
        place(&policy, &ranks, &session, &turn(33_000)).await,
        (0, "hit")
    );
    // Three rows more outweigh it: the session moves to the least loaded rank.
    load.extend([sent(&ranks[0], 10), sent(&ranks[0], 10)]);
    assert_eq!(
        place(&policy, &ranks, &session, &turn(33_000)).await,
        (1, "moved")
    );
    assert_eq!(
        place(&policy, &ranks, &session, &turn(33_000)).await,
        (1, "hit")
    );
}

#[tokio::test]
async fn a_cold_session_goes_to_the_least_loaded_rank() {
    let (policy, ranks) = (by_content(false), ranks(4, 32, 10_000_000));
    let session = headers("c", None);
    assert_eq!(
        place(&policy, &ranks, &session, &prompt(2, 20_000)).await,
        (0, "new")
    );
    // Its prefix is not cached anywhere (never claimed): it moves for one row.
    let _load = sent(&ranks[0], 10);
    assert_eq!(
        place(&policy, &ranks, &session, &prompt(2, 21_000)).await,
        (1, "cold")
    );
}

#[tokio::test]
async fn a_child_goes_to_the_rank_holding_its_tree_prefix() {
    let (policy, ranks) = (by_content(false), ranks(4, 32, 10_000_000));
    let parent = prompt(3, 30_000);
    cache_on(&policy, &ranks[2], &parent);
    let mut child = parent[..20_000].to_vec();
    child.extend(prompt(4, 3_000));
    // Rank 2 carries a row more, less than the 19,968 cached tokens are worth.
    let _load = sent(&ranks[2], 10);
    let child_headers = headers("child", Some("parent"));
    assert_eq!(
        place(&policy, &ranks, &child_headers, &child).await,
        (2, "new")
    );
}

#[tokio::test]
async fn warm_ranks_keep_the_stay_slack_cold_ranks_need_a_seat_and_none_overflows() {
    let (policy, ranks) = (by_content(false), ranks(2, 2, 10_000_000));
    let session = headers("w", None);
    assert_eq!(
        place(&policy, &ranks, &session, &prompt(5, 4_096)).await,
        (0, "new")
    );
    cache_on(&policy, &ranks[0], &prompt(5, 4_096));
    // Rank 0 is warm and past its 2 seats but within the slack; rank 1 is cold and
    // cheaper (2 rows + 0.25) but has no free seat.
    let mut load: Vec<_> = (0..3).map(|_| sent(&ranks[0], 10)).collect();
    load.extend([sent(&ranks[1], 10), sent(&ranks[1], 10)]);
    assert_eq!(
        place(&policy, &ranks, &session, &prompt(5, 5_000)).await,
        (0, "hit")
    );
    // A seat frees on rank 1: the cheaper rank takes the warm session.
    load.pop();
    assert_eq!(
        place(&policy, &ranks, &session, &prompt(5, 5_000)).await,
        (1, "moved")
    );
    assert_eq!(
        place(&policy, &ranks, &session, &prompt(5, 5_000)).await,
        (1, "hit")
    );
    // Past the slack on rank 0 and no seat on rank 1: the least cost of all, overflowing.
    load.extend((0..4).map(|_| sent(&ranks[0], 10)));
    load.push(sent(&ranks[1], 10));
    assert_eq!(
        place(&policy, &ranks, &session, &prompt(5, 5_000)).await,
        (1, "overflow")
    );
}

#[tokio::test]
async fn untrusted_models_and_prompts_without_tokens_place_as_dp_session_does() {
    let policy = SessionAffinityPolicy::dp_session_with(true, 4, Some(CFG), false);
    let ranks = ranks(4, 32, 10_000_000);
    let _load: Vec<_> = ranks[1..].iter().map(|rank| sent(rank, 10)).collect();
    let parent = headers("p", None);
    assert_eq!(
        place(&policy, &ranks, &parent, &prompt(6, 9_000)).await,
        (0, "new")
    );
    // The cost rule never inherits: this is dp_session's own placement.
    let child = headers("c", Some("p"));
    assert_eq!(
        place(&policy, &ranks, &child, &prompt(6, 9_000)).await,
        (0, "inherit")
    );
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let metrics = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let content = by_content(false);
    let info = SelectWorkerInfo {
        headers: Some(&parent),
        ..Default::default()
    };
    let (selected, decision) = content.select_with_decision(&ranks, &info).await;
    assert_eq!((selected, decision.branch), (Some(0), "new"));
    // Without the prompt's tokens the model decides nothing.
    let rendered = metrics.render();
    assert!(
        !rendered.contains("mesh_decode_cache_prompt_tokens_total"),
        "{rendered}"
    );
}

#[tokio::test]
async fn without_the_model_there_is_no_lease_and_no_late_binder() {
    let ranks = ranks(2, 32, 10_000_000);
    for config in [
        PolicyConfig::DpSession {
            sent_room: true,
            stay_slack: 4,
            cache: None,
            late_bind: false,
        },
        // Validation refuses late binding without the model; built anyway, it is off.
        PolicyConfig::DpSession {
            sent_room: true,
            stay_slack: 4,
            cache: None,
            late_bind: true,
        },
    ] {
        let policy = PolicyFactory::create_from_config(&config);
        assert!(policy.decode_lease(&prompt(7, 1_000), &ranks[0]).is_none());
        assert!(policy.late_binder().is_none());
    }
    let late = PolicyConfig::DpSession {
        sent_room: true,
        stay_slack: 4,
        cache: Some(Box::new(CFG)),
        late_bind: true,
    };
    let policy = PolicyFactory::create_from_config(&late);
    assert!(policy.late_binder().is_some());
    let lease = policy.decode_lease(&prompt(7, 1_000), &ranks[0]).unwrap();
    assert_eq!(lease.rank(), None, "late binding claims at the decode leg");
}

#[tokio::test]
async fn off_configs_decide_the_off_trace_as_dp_session_does() {
    use super::super::dp_session_off_trace::off_trace;
    let off = PolicyFactory::create_from_config(&PolicyConfig::DpSession {
        sent_room: true,
        stay_slack: 4,
        cache: None,
        late_bind: false,
    });
    let (built, _) = off_trace(off.as_ref()).await;
    let (direct, _) = off_trace(&SessionAffinityPolicy::dp_session(true, 4)).await;
    assert_eq!(built, direct);
    assert_eq!(
        direct,
        super::super::dp_session_off_trace::OFF_TRACE_DIGEST_323537638F
    );
}

#[tokio::test]
async fn a_plan_time_lease_is_claimed_carried_by_its_guard_and_freed_with_it() {
    let (policy, ranks) = (by_content(false), ranks(2, 32, 10_000_000));
    let tokens = prompt(8, 2_048);
    let model = policy.decode_cache().unwrap().clone();
    let units = model.units(&tokens);
    let lease = policy.decode_lease(&tokens, &ranks[1]);
    assert_eq!(lease.as_ref().and_then(CacheLease::rank), Some(1));
    let mut guard = WorkerLoadGuard::new(ranks[1].clone(), None)
        .with_kv_tokens(tokens.len())
        .unsent()
        .with_lease(lease);
    assert_eq!(units_held(&model, &ranks[1], &units), (8, 8));
    // Retarget moves every charge; the lease keeps its claim.
    guard.retarget(ranks[0].clone());
    let counts = |rank: &Arc<dyn Worker>| (rank.load(), rank.kv_tokens(), rank.unsent());
    assert_eq!(counts(&ranks[0]), (1, 2_048, (1, 2_048)));
    assert_eq!(counts(&ranks[1]), (0, 0, (0, 0)));
    assert_eq!(guard.lease_mut().and_then(|lease| lease.rank()), Some(1));
    let guard = guard.moved_to(ranks[1].clone());
    assert_eq!(counts(&ranks[1]), (1, 2_048, (1, 2_048)));
    assert_eq!(units_held(&model, &ranks[1], &units), (8, 8));
    // Dropped before it was sent: the claim is taken back, nothing was cached.
    drop(guard);
    assert_eq!(counts(&ranks[1]), (0, 0, (0, 0)));
    assert_eq!(units_held(&model, &ranks[1], &units), (0, 0));
    // Sent, then ended: the prompt stays cached.
    let mut guard = WorkerLoadGuard::new(ranks[1].clone(), None)
        .with_lease(policy.decode_lease(&tokens, &ranks[1]));
    guard.sent();
    drop(guard);
    assert_eq!(units_held(&model, &ranks[1], &units), (0, 8));
}

#[tokio::test]
async fn late_binding_proposes_at_plan_time_and_fixes_the_rank_at_the_decode_leg() {
    let (policy, ranks) = (by_content(true), ranks(4, 32, 10_000_000));
    let model = policy.decode_cache().unwrap().clone();
    let tokens = prompt(9, 40_000);
    let mut ended = policy.decode_lease(&tokens, &ranks[3]).unwrap();
    ended.claim(3);
    ended.sent();
    drop(ended);
    let session = headers("late", None);
    // Rank 3 caches it but carries three requests still prefilling; plan time counts them.
    let _prefilling = [
        sent(&ranks[3], 10).unsent(),
        sent(&ranks[3], 10).unsent(),
        sent(&ranks[3], 10).unsent(),
    ];
    let (planned, branch) = place(&policy, &ranks, &session, &tokens).await;
    assert_eq!((planned, branch), (0, "new"));
    assert_eq!(
        place(&policy, &ranks, &session, &tokens).await.1,
        "new",
        "nothing bound yet"
    );
    let mut lease = policy.decode_lease(&tokens, &ranks[planned]).unwrap();
    let binder = policy.late_binder().unwrap();
    // The decode leg counts only what the engines were sent: rank 3 wins.
    let pick = binder
        .rebind(
            &ranks,
            &ranks[planned],
            &tokens,
            Some(&session),
            Some(&mut lease),
        )
        .await;
    assert_eq!(pick, Some(3));
    assert_eq!(lease.rank(), Some(3));
    let units = model.units(&tokens);
    assert_eq!(units_held(&model, &ranks[3], &units), (156, 156));
    assert_eq!(place(&policy, &ranks, &session, &tokens).await.1, "moved");
    // Without a lease (no model for the instance) the binder keeps the planned rank.
    let none = binder
        .rebind(&ranks, &ranks[0], &tokens, Some(&session), None)
        .await;
    assert_eq!(none, None);
}

/// A planned rank gone unavailable is not offered: the binder still picks among the
/// ranks it was given, by the model when it has one, else the least loaded.
#[tokio::test]
async fn a_planned_rank_no_longer_offered_still_gets_a_pick() {
    let (policy, ranks) = (by_content(true), ranks(3, 32, 10_000_000));
    let tokens = prompt(11, 2_000);
    let session = headers("gone", None);
    let mut lease = policy.decode_lease(&tokens, &ranks[0]).unwrap();
    let binder = policy.late_binder().unwrap();
    let offered = &ranks[1..];
    let pick = binder
        .rebind(
            offered,
            &ranks[0],
            &tokens,
            Some(&session),
            Some(&mut lease),
        )
        .await;
    assert!(matches!(pick, Some(0 | 1)), "{pick:?}");
    assert_eq!(lease.rank(), Some(pick.unwrap() + 1));
    // A cold model: the least-loaded offered rank, never the planned one that left.
    let untrusted = SessionAffinityPolicy::dp_session_with(true, 4, Some(CFG), true);
    let _busy = sent(&ranks[1], 10);
    let mut lease = untrusted.decode_lease(&tokens, &ranks[0]).unwrap();
    let binder = untrusted.late_binder().unwrap();
    let pick = binder
        .rebind(
            offered,
            &ranks[0],
            &tokens,
            Some(&session),
            Some(&mut lease),
        )
        .await;
    assert_eq!(pick, Some(1));
    assert_eq!(lease.rank(), Some(2));
    // The planned rank still offered but down, and no other rank live: no pick.
    ranks[0].set_healthy(false);
    let mut lease = untrusted.decode_lease(&tokens, &ranks[1]).unwrap();
    let none = binder
        .rebind(
            &ranks[..1],
            &ranks[0],
            &tokens,
            Some(&session),
            Some(&mut lease),
        )
        .await;
    assert_eq!(none, None);
}

/// The planned rank leaving while the binder waits for the assignment lock: it is not
/// picked once the lock is taken.
#[tokio::test]
async fn a_planned_rank_that_leaves_during_the_lock_wait_is_not_picked() {
    let policy = SessionAffinityPolicy::dp_session_with(true, 4, Some(CFG), true);
    let ranks = ranks(2, 32, 10_000_000);
    let _busy = sent(&ranks[1], 10);
    let tokens = prompt(12, 3_000);
    let session = headers("waits", None);
    let mut lease = policy.decode_lease(&tokens, &ranks[0]).unwrap();
    let binder = policy.late_binder().unwrap();
    let locked = policy.assign_lock.lock().await;
    let (pick, ()) = tokio::join!(
        binder.rebind(&ranks, &ranks[0], &tokens, Some(&session), Some(&mut lease)),
        async {
            tokio::task::yield_now().await;
            ranks[0].set_healthy(false);
            drop(locked);
        }
    );
    assert_eq!((pick, lease.rank()), (Some(1), Some(1)));
}

#[tokio::test]
async fn an_untrusted_late_binder_keeps_the_planned_rank_and_claims_it() {
    let policy = SessionAffinityPolicy::dp_session_with(true, 4, Some(CFG), true);
    let ranks = ranks(2, 32, 10_000_000);
    let _load = sent(&ranks[1], 10);
    let tokens = prompt(10, 3_000);
    let session = headers("u", None);
    let (planned, branch) = place(&policy, &ranks, &session, &tokens).await;
    assert_eq!((planned, branch), (0, "new"));
    let mut lease = policy.decode_lease(&tokens, &ranks[planned]).unwrap();
    let binder = policy.late_binder().unwrap();
    let pick = binder
        .rebind(&ranks, &ranks[1], &tokens, Some(&session), Some(&mut lease))
        .await;
    assert_eq!((pick, lease.rank()), (Some(1), Some(1)));
}

/// `tests/fixtures/dp_session_cache/parity.json`: a synthetic trace and the decisions the
/// replay's rule made on it.
#[derive(serde::Deserialize)]
struct Parity {
    config: ParityConfig,
    /// Per session: its parent session (-1 for none) and the units it shares with it.
    sessions: Vec<(i64, usize)>,
    /// Per request: its session, full units and tail tokens.
    requests: Vec<(usize, usize, usize)>,
    /// (0 plan, 1 decode leg, 2 end, request).
    events: Vec<(u8, usize)>,
    plan: Vec<(usize, String)>,
    late: Vec<usize>,
}

#[derive(serde::Deserialize)]
struct ParityConfig {
    ranks: usize,
    seats: usize,
    stay_slack: usize,
    pool_tokens: usize,
    unit_tokens: usize,
    row_tokens: usize,
    warm_tokens: usize,
    pool_scale: f64,
}

impl Parity {
    fn node(&self, session: usize, unit: usize) -> u32 {
        let (parent, shared) = self.sessions[session];
        if parent >= 0 && unit < shared {
            return self.node(parent as usize, unit);
        }
        (session * 1_000 + unit + 1) as u32
    }

    /// The request's prompt: each unit filled with its node, so a unit's hash names its path.
    fn tokens(&self, request: usize) -> Vec<u32> {
        let (session, units, tail) = self.requests[request];
        let unit = self.config.unit_tokens;
        let mut tokens = Vec::with_capacity(units * unit + tail);
        for at in 0..units {
            tokens.extend(std::iter::repeat_n(self.node(session, at), unit));
        }
        tokens.extend(std::iter::repeat_n(0, tail));
        tokens
    }
}

#[tokio::test]
async fn the_cost_placement_decides_the_parity_trace_as_the_replayed_rule() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/dp_session_cache/parity.json"
    );
    let trace: Parity = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let c = &trace.config;
    let cfg = DpSessionCacheConfig {
        unit_tokens: c.unit_tokens,
        row_tokens: c.row_tokens,
        warm_tokens: c.warm_tokens,
        pool_scale: c.pool_scale,
        ..Default::default()
    };
    // At weight 0 the context term computes nothing: values that would be NaN decide the same.
    let poisoned = zero_weight_poisoned(cfg, 0.0, f64::NAN);
    for (late, cfg) in [
        (false, cfg),
        (true, cfg),
        (false, poisoned),
        (true, poisoned),
    ] {
        let ranks = ranks(c.ranks, c.seats, c.pool_tokens);
        let model = DecodeCacheModel::new(cfg).without_trust_gate();
        let policy = SessionAffinityPolicy::dp_session(true, c.stay_slack)
            .with_decode_cache(Arc::new(model), late)
            .with_lowest_ties();
        let mut held: HashMap<usize, (WorkerLoadGuard, usize)> = HashMap::new();
        let (mut planned, mut legs) = (Vec::new(), Vec::new());
        for &(kind, request) in &trace.events {
            let tokens = trace.tokens(request);
            let session = headers(&format!("s{}", trace.requests[request].0), None);
            match kind {
                0 => {
                    let (pick, branch) = place(&policy, &ranks, &session, &tokens).await;
                    planned.push((pick, branch.to_string()));
                    let lease = policy.decode_lease(&tokens, &ranks[pick]);
                    let guard = WorkerLoadGuard::new(ranks[pick].clone(), None)
                        .with_kv_tokens(tokens.len())
                        .unsent()
                        .with_lease(lease);
                    held.insert(request, (guard, pick));
                }
                1 => {
                    let (guard, plan) = held.get_mut(&request).unwrap();
                    if late {
                        let binder = policy.late_binder().unwrap();
                        let lease = guard.lease_mut();
                        let planned_rank = &ranks[*plan];
                        let bound =
                            binder.rebind(&ranks, planned_rank, &tokens, Some(&session), lease);
                        let pick = bound.await.unwrap();
                        if pick != *plan {
                            guard.retarget(ranks[pick].clone());
                        }
                        legs.push(pick);
                    }
                    guard.sent();
                }
                _ => {
                    held.remove(&request);
                }
            }
        }
        let (got, want): (Vec<String>, Vec<String>) = if late {
            let show = |picks: &[usize]| picks.iter().map(usize::to_string).collect();
            (show(&legs), show(&trace.late))
        } else {
            let show = |picks: &[(usize, String)]| picks.iter().map(|p| format!("{p:?}")).collect();
            (show(&planned), show(&trace.plan))
        };
        assert_eq!(got.len(), want.len());
        let first = got.iter().zip(&want).position(|(g, w)| g != w);
        let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        assert_eq!(
            differ, 0,
            "late {late} {cfg:?}: first differs at decision {first:?}"
        );
    }
}

/// Run with `--profile ci -- --ignored`: a debug build's timing says nothing.
#[tokio::test]
#[ignore = "timing; run optimized"]
async fn a_170k_prompt_over_16_warm_ranks_is_placed_within_half_a_millisecond() {
    let (policy, ranks) = (by_content(false), ranks(16, 32, 6_694_816));
    // Every rank's modelled pool is full of other prompts' freed units.
    for (rank, worker) in ranks.iter().enumerate() {
        for other in 0..40 {
            cache_on(
                &policy,
                worker,
                &prompt(100 + (rank * 40 + other) as u32, 170_000),
            );
        }
    }
    let mut asked = prompt(100 + 5 * 40 + 39, 150_000);
    asked.extend(prompt(7, 20_000));
    let mut micros = Vec::new();
    for at in 0..400 {
        let session = headers(&format!("bench-{at}"), None);
        let started = Instant::now();
        let (pick, _) = place(&policy, &ranks, &session, &asked).await;
        micros.push(started.elapsed().as_micros());
        assert_eq!(pick, 5);
    }
    micros.sort_unstable();
    let p99 = micros[micros.len() * 99 / 100];
    let model = policy.decode_cache().unwrap();
    let (instance, _) = model.instance(&ranks[0]).unwrap();
    let bytes = instance.approx_bytes();
    println!(
        "p50 {} us, p99 {p99} us, instance ~{} MB",
        micros[micros.len() / 2],
        bytes >> 20
    );
    assert!(p99 < 500, "p99 {p99} us");
    assert!(bytes < 64 << 20, "{bytes} bytes");
}

/// The off trace's digest when the cache model places it (lowest ties, no trust gate), as the
/// yuhua tip 3cfca9f186 gave it: the context term at weight 0 must decide it as before.
const CACHE_OFF_TRACE_DIGEST_3CFCA9F186: u64 = 0x66e6_61fd_6f96_c0a4;

/// `CFG` with the context term at `weight` rows per ms.
fn ctx_cfg(weight: f64) -> DpSessionCacheConfig {
    DpSessionCacheConfig {
        ctx_weight: weight,
        ..CFG
    }
}

/// `dp_session(true, 4)` placing by a `cfg` model trusted from its first request.
fn by_cfg(cfg: DpSessionCacheConfig, late_bind: bool) -> SessionAffinityPolicy {
    let model = DecodeCacheModel::new(cfg).without_trust_gate();
    SessionAffinityPolicy::dp_session(true, 4)
        .with_decode_cache(Arc::new(model), late_bind)
        .with_lowest_ties()
}

fn ms(tokens: usize) -> f64 {
    tokens as f64 / 1e6
}

#[tokio::test]
async fn a_zero_context_weight_decides_the_cache_model_off_trace_as_3cfca9f186_did() {
    use super::super::dp_session_off_trace::off_trace;
    let (tip, _) = off_trace(&by_content(false)).await;
    assert_eq!(tip, CACHE_OFF_TRACE_DIGEST_3CFCA9F186, "{tip:#x}");
    // The weight alone turns the term on: another temperature or slope changes nothing.
    let other = DpSessionCacheConfig {
        ctx_temp_ms: 0.05,
        ctx_ms_per_mtok: 7.0,
        ..CFG
    };
    assert_eq!(off_trace(&by_cfg(other, false)).await.0, tip);
    assert_ne!(off_trace(&by_cfg(ctx_cfg(200.0), false)).await.0, tip);
}

#[tokio::test]
async fn a_warm_session_below_the_mean_context_never_moves_for_context() {
    use super::super::dp_session_off_trace::Xorshift;
    let mut rng = Xorshift(0x5EED_0002);
    for row_tokens in [16_384, 8_192] {
        let cfg = DpSessionCacheConfig {
            row_tokens,
            ..ctx_cfg(200.0)
        };
        let (policy, ranks) = (by_cfg(cfg, false), ranks(16, 32, 20_000_000));
        for draw in 0..60u32 {
            // Contexts around 3.7M tokens a rank, CV 0.05-0.5; rank 0 takes one below the mean.
            let cv = 0.05 + rng.below(450) as f64 / 1_000.0;
            let mut kv: Vec<usize> = (0..16)
                .map(|_| {
                    let z = (rng.below(3_401) as f64 - 1_700.0) / 1_000.0;
                    (3_700_000.0 * (1.0 + cv * z)).max(0.0) as usize
                })
                .collect();
            let mean = kv.iter().sum::<usize>() / kv.len();
            let below: Vec<usize> = (0..16).filter(|&rank| kv[rank] < mean).collect();
            let swap = below[rng.below(below.len() as u64) as usize];
            kv.swap(0, swap);
            let turn = prompt(100 + draw, 8_192 + rng.below(160_000) as usize);
            cache_on(&policy, &ranks[0], &turn);
            let _load: Vec<_> = (0..16).map(|rank| sent(&ranks[rank], kv[rank])).collect();
            let session = headers(&format!("below-{row_tokens}-{draw}"), None);
            let (pick, _) = place(&policy, &ranks, &session, &turn).await;
            assert_eq!(pick, 0, "row_tokens {row_tokens} draw {draw}: {kv:?}");
        }
    }
}

#[tokio::test]
async fn a_warm_session_on_the_top_rank_moves_only_when_the_context_rise_outweighs_its_prefix() {
    let turn = prompt(3, 32_768);
    let kv = [3_000_000, 1_000_000];
    let rises = smooth_max_rises(&kv.map(ms), ms(turn.len()), 0.5);
    // Moving gives up (top - held) / row_tokens = 2 rows of cached prefix for weight x gap.
    let even = 2.0 / (rises[0] - rises[1]);
    for (weight, want) in [(0.9 * even, (0, "hit")), (1.1 * even, (1, "moved"))] {
        let (policy, ranks) = (by_cfg(ctx_cfg(weight), false), ranks(2, 32, 20_000_000));
        let session = headers("top", None);
        assert_eq!(place(&policy, &ranks, &session, &turn).await, (0, "new"));
        cache_on(&policy, &ranks[0], &turn);
        let _load = [sent(&ranks[0], kv[0]), sent(&ranks[1], kv[1])];
        let got = place(&policy, &ranks, &session, &turn).await;
        assert_eq!(got, want, "weight {weight} (even {even})");
    }
}

#[test]
fn the_context_term_takes_each_decode_instances_smooth_max_alone() {
    let instance = |base: &'static str| {
        (0..2).map(move |rank| {
            let worker = DPAwareWorkerBuilder::new(base, rank, 2)
                .worker_type(WorkerType::Decode)
                .build();
            Arc::new(worker) as Arc<dyn Worker>
        })
    };
    let workers: Vec<_> = (instance("grpc://heavy:8000"))
        .chain(instance("grpc://light:8000"))
        .collect();
    let kv = [4_000_000, 3_900_000, 1_000_000, 900_000];
    let terms = ctx_terms(&workers, &kv, 20_000, &ctx_cfg(200.0));
    // The light instance steps at its own busiest rank's pace: its ranks cost as the heavy one's.
    for (light, heavy) in [(2, 0), (3, 1)] {
        let gap = (terms[light] - terms[heavy]).abs();
        assert!(gap <= 1e-9 * terms[heavy], "{terms:?}");
    }
    // One smooth max over both instances would call the light instance's busiest rank free.
    let pooled = smooth_max_rises(&kv.map(ms), ms(20_000), 0.5);
    assert!(terms[2] > 100.0 * 200.0 * pooled[2], "{terms:?} {pooled:?}");
}

/// The planner and the late binder hand a decode policy only available ranks (planner.rs
/// `health_filter`, pair.rs `instance_ranks`): `unavailable` is the rule for one handed anyway.
#[tokio::test]
async fn an_avoided_full_or_unavailable_rank_still_sets_the_instance_context_max() {
    let turn = prompt(4, 32_768);
    let kv = [2_500_000, 1_500_000, 3_500_000];
    let weight = 200.0;
    // Rank 2 is the busiest; without it, rank 0 would look the busiest and a move to rank 1
    // would be worth its 2 rows of cached prefix.
    let all = smooth_max_rises(&kv.map(ms), ms(turn.len()), 0.5);
    let left = smooth_max_rises(&[ms(kv[0]), ms(kv[1])], ms(turn.len()), 0.5);
    assert!(weight * (all[0] - all[1]) < 2.0, "{all:?}");
    assert!(weight * (left[0] - left[1]) > 2.0, "{left:?}");
    for case in ["avoided", "full", "unavailable"] {
        let (policy, ranks) = (by_cfg(ctx_cfg(weight), false), ranks(3, 32, 20_000_000));
        let session = headers(case, None);
        let mut seats = Vec::new();
        match case {
            "avoided" => {
                // The session's rank 2 failed it: it is placed again away from rank 2.
                let _busy = [sent(&ranks[0], 10), sent(&ranks[1], 10)];
                assert_eq!(place(&policy, &ranks, &session, &turn).await, (2, "new"));
                policy.on_dispatch_failed(Some(&session), &ranks[2]);
            }
            // Rank 2's last seat goes below: it admits nothing.
            "full" => seats.extend((1..32).map(|_| sent(&ranks[2], 0))),
            _ => ranks[2].set_healthy(false),
        }
        cache_on(&policy, &ranks[0], &turn);
        let _load: Vec<_> = (0..3).map(|rank| sent(&ranks[rank], kv[rank])).collect();
        let (pick, _) = place(&policy, &ranks, &session, &turn).await;
        assert_eq!(pick, 0, "{case}");
    }
}

#[test]
fn a_huge_prompt_at_the_lowest_temperature_keeps_the_context_term_finite() {
    let cfg = DpSessionCacheConfig {
        ctx_temp_ms: 0.05,
        ..ctx_cfg(200.0)
    };
    let workers = ranks(16, 32, 100_000_000);
    let kv: Vec<usize> = (0..16).map(|rank| 1_000_000 + 400_000 * rank).collect();
    // d / T = 130: the log-space branch. A rise lies within [0, d].
    let terms = ctx_terms(&workers, &kv, 6_500_000, &cfg);
    for term in &terms {
        assert!(
            term.is_finite() && (0.0..=200.0 * 6.5).contains(term),
            "{terms:?}"
        );
    }
    let costs: Vec<RankCost> = (terms.iter().enumerate())
        .map(|(index, &ctx)| RankCost {
            ctx,
            ..cost(index, 0, 1, kv[index], true)
        })
        .collect();
    assert_eq!(cost_pick(&costs, 16_384, false), Some((0, false)));
    // Both branches meet at d / T = 32, and the log-space one is the direct form.
    let (values, temp) = ([3.0_f64, 2.9, 2.5, 1.0], 0.5);
    let total: f64 = values.iter().map(|v| ((v - 3.0) / temp).exp()).sum();
    for grow in [31.999_999, 32.000_001, 40.0] {
        let rises = smooth_max_rises(&values, grow * temp, temp);
        for (value, rise) in values.iter().zip(&rises) {
            let share = ((value - 3.0) / temp).exp() / total;
            let direct = temp * (share * f64::exp_m1(grow)).ln_1p();
            assert!(
                (rise - direct).abs() <= 1e-9 * direct,
                "{grow} {value}: {rise} {direct}"
            );
        }
    }
    // A one-rank instance rises by the whole prompt.
    assert_eq!(smooth_max_rises(&[2.0], 6.5, 0.05), vec![6.5]);
}

#[test]
fn an_extreme_context_slope_keeps_the_context_term_finite() {
    // The bound validation accepts, and far past it: tokens are scaled before the slope.
    for slope in [1e6, 1e308] {
        let cfg = DpSessionCacheConfig {
            ctx_ms_per_mtok: slope,
            ..ctx_cfg(200.0)
        };
        let terms = ctx_terms(&ranks(2, 32, 1_000_000), &[2, 1], 2, &cfg);
        assert!(
            terms.iter().all(|term| term.is_finite()),
            "{slope}: {terms:?}"
        );
    }
}

#[test]
fn the_context_term_ranks_only_ranks_that_admit_and_keeps_the_overflow() {
    let with = |rank: RankCost, ctx: f64| RankCost { ctx, ..rank };
    // A rank without room never wins on context.
    let full = [
        with(cost(0, 0, 1, 0, false), 0.0),
        with(cost(1, 0, 3, 0, true), 100.0),
    ];
    assert_eq!(cost_pick(&full, 16_384, true), Some((1, false)));
    assert!(!ctx_changed(&full, 16_384, 1));
    // No rank admits: the least cost of all, context included, overflowing.
    let none = [
        with(cost(0, 0, 3, 0, false), 0.0),
        with(cost(1, 0, 2, 0, false), 1.5),
    ];
    assert_eq!(cost_pick(&none, 16_384, true), Some((0, true)));
    assert!(ctx_changed(&none, 16_384, 0));
}

#[tokio::test]
async fn the_context_term_leaves_admission_and_the_overflow_branch_as_they_were() {
    let turn = prompt(6, 5_000);
    for weight in [0.0, 200.0] {
        let (policy, ranks) = (by_cfg(ctx_cfg(weight), false), ranks(2, 1, 20_000_000));
        // Each rank's one seat is taken: none admits.
        let _load = [sent(&ranks[0], 3_000_000), sent(&ranks[1], 1_000_000)];
        let got = place(&policy, &ranks, &headers("o", None), &turn).await;
        assert_eq!(got, (1, "overflow"), "weight {weight}");
    }
}

/// Run with `--profile dev-opt -- --ignored`: a debug build's timing says nothing.
#[tokio::test]
#[ignore = "timing; run optimized"]
async fn a_170k_prompt_is_placed_with_the_context_term_within_half_a_millisecond() {
    let (policy, ranks) = (by_cfg(ctx_cfg(200.0), false), ranks(16, 32, 6_694_816));
    for (rank, worker) in ranks.iter().enumerate() {
        for other in 0..40 {
            cache_on(
                &policy,
                worker,
                &prompt(100 + (rank * 40 + other) as u32, 170_000),
            );
        }
    }
    let _load: Vec<_> = (0..16)
        .map(|rank| sent(&ranks[rank], 3_000_000 + 50_000 * rank))
        .collect();
    let mut asked = prompt(100 + 5 * 40 + 39, 150_000);
    asked.extend(prompt(7, 20_000));
    let mut micros = Vec::new();
    for at in 0..400 {
        let session = headers(&format!("bench-{at}"), None);
        let started = Instant::now();
        let (pick, _) = place(&policy, &ranks, &session, &asked).await;
        micros.push(started.elapsed().as_micros());
        assert_eq!(pick, 5);
    }
    micros.sort_unstable();
    let p99 = micros[micros.len() * 99 / 100];
    println!("p50 {} us, p99 {p99} us", micros[micros.len() / 2]);
    assert!(p99 < 500, "p99 {p99} us");
}

/// `cfg` at context weight -0.0 (off, as 0 is) with a temperature and slope validation refuses:
/// were the term computed, `(v - top) / 0` and `NaN x kv` would make every context cost NaN.
fn zero_weight_poisoned(cfg: DpSessionCacheConfig, temp: f64, slope: f64) -> DpSessionCacheConfig {
    DpSessionCacheConfig {
        ctx_weight: -0.0,
        ctx_temp_ms: temp,
        ctx_ms_per_mtok: slope,
        ..cfg
    }
}

#[tokio::test]
async fn a_zero_context_weight_computes_no_context_numerics() {
    use super::super::dp_session_off_trace::off_trace;
    let poisons = [
        (0.0, 1.0),
        (f64::NAN, 1.0),
        (0.5, f64::NAN),
        (0.5, f64::INFINITY),
        (-1.0, -1.0),
    ];
    for (temp, slope) in poisons {
        let cfg = zero_weight_poisoned(CFG, temp, slope);
        let (digest, _) = off_trace(&by_cfg(cfg, false)).await;
        assert_eq!(
            digest, CACHE_OFF_TRACE_DIGEST_3CFCA9F186,
            "{cfg:?}: {digest:#x}"
        );
    }
    // The same poison under a positive weight reaches the costs: the trace above would see it.
    let on = DpSessionCacheConfig {
        ctx_weight: 200.0,
        ..zero_weight_poisoned(CFG, 0.0, 1.0)
    };
    let terms = ctx_terms(&ranks(2, 32, 1_000_000), &[2, 1], 1_000, &on);
    assert!(terms.iter().any(|term| term.is_nan()), "{terms:?}");
}

#[test]
fn the_log_space_rise_keeps_a_rank_whose_weight_underflows() {
    // v = [0, 1000] ms, d = 1001 ms, T = 0.5: rank 0's weight exp(-2000) is 0 in f64, so
    // T ln(1 + w x expm1(d / T) / S) would say 0; its rise is T (2 + ln(1 + e^-2)).
    assert_eq!(f64::exp(-2_000.0), 0.0);
    let rises = smooth_max_rises(&[0.0, 1_000.0], 1_001.0, 0.5);
    let want = 0.5 * (2.0 + f64::exp(-2.0).ln_1p());
    assert!((rises[0] - want).abs() <= 1e-12, "{rises:?}");
    assert!((rises[0] - 1.063_464).abs() < 5e-7, "{rises:?}");
    // The busiest rank rises by the whole prompt, less T ln of a share of 1 - e^-2000.
    assert_eq!(rises[1], 1_001.0);
}

#[test]
fn the_context_term_reads_kv_as_the_load_guards_charge_and_release_it() {
    use super::super::session_affinity::rank_counts;
    let ranks = ranks(2, 32, 10_000_000);
    // (rows, kv) at plan time and at the decode leg.
    let read = |rank: usize| {
        let worker = ranks[rank].as_ref();
        (rank_counts(worker, false), rank_counts(worker, true))
    };
    // Dispatch charges the whole prompt, unsent: plan time counts it, the decode leg not yet.
    let mut guard = sent(&ranks[1], 50_000).unsent();
    assert_eq!(read(1), ((1, 50_000), (0, 0)));
    // The late binder moves it, still unsent, to rank 0.
    guard.retarget(ranks[0].clone());
    assert_eq!(
        (read(0), read(1)),
        (((1, 50_000), (0, 0)), ((0, 0), (0, 0)))
    );
    // Sent: the decode leg counts it too. Its output never adds.
    guard.sent();
    assert_eq!(read(0), ((1, 50_000), (1, 50_000)));
    // It ends, done or aborted: its guard drops and both counts lose it.
    drop(guard);
    assert_eq!(read(0), ((0, 0), (0, 0)));
    // A failed attempt drops its guard, unsent, before the retry is placed: counted once.
    drop(sent(&ranks[0], 70_000).unsent());
    let retry = sent(&ranks[0], 70_000).unsent();
    assert_eq!(read(0), ((1, 70_000), (0, 0)));
    drop(retry);
    assert_eq!((read(0), read(1)), (((0, 0), (0, 0)), ((0, 0), (0, 0))));
}

#[tokio::test]
async fn the_request_bound_at_the_decode_leg_counts_its_prompt_once() {
    let (policy, ranks) = (by_cfg(ctx_cfg(200.0), true), ranks(2, 32, 20_000_000));
    let tokens = prompt(11, 100_000);
    let session = headers("once", None);
    // Rank 0 carries 50K tokens less; equal rows, nothing cached.
    let _load = [sent(&ranks[0], 2_000_000), sent(&ranks[1], 2_050_000)];
    assert_eq!(place(&policy, &ranks, &session, &tokens).await, (0, "new"));
    // Its dispatch charges it on rank 0, unsent; the decode leg adds it as `prompt` alone.
    let lease = policy.decode_lease(&tokens, &ranks[0]);
    let mut guard = WorkerLoadGuard::new(ranks[0].clone(), None)
        .with_kv_tokens(tokens.len())
        .unsent()
        .with_lease(lease);
    let binder = policy.late_binder().unwrap();
    let pick = binder
        .rebind(
            &ranks,
            &ranks[0],
            &tokens,
            Some(&session),
            guard.lease_mut(),
        )
        .await;
    assert_eq!(pick, Some(0));
    // Counted twice, rank 0 would read 2.1M tokens and its term would send the request away.
    let cfg = ctx_cfg(200.0);
    let once = ctx_terms(&ranks, &[2_000_000, 2_050_000], tokens.len(), &cfg);
    let twice = ctx_terms(&ranks, &[2_100_000, 2_050_000], tokens.len(), &cfg);
    assert!(
        once[0] < once[1] && twice[0] > twice[1],
        "{once:?} {twice:?}"
    );
}

/// mesh_decode_ctx_term_changed_total counts a pick where it binds: under late binding at
/// the decode leg alone, once; without it at plan time.
#[tokio::test]
async fn a_context_term_change_is_counted_once_where_the_pick_binds() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let changed = || {
        let rendered = handle.render();
        let count = (rendered.lines())
            .find_map(|line| line.strip_prefix("mesh_decode_ctx_term_changed_total "));
        count.map_or(0, |count| count.parse::<u64>().unwrap())
    };
    let turn = prompt(13, 32_768);
    for late_bind in [true, false] {
        let (policy, ranks) = (by_cfg(ctx_cfg(200.0), late_bind), ranks(2, 32, 20_000_000));
        // Rank 0 caches the prompt (2 rows' worth) but carries 2M tokens more context:
        // without the term it would keep the prompt, with it rank 1 is picked.
        cache_on(&policy, &ranks[0], &turn);
        let _load = [sent(&ranks[0], 3_000_000), sent(&ranks[1], 1_000_000)];
        let session = headers(&format!("counted-{late_bind}"), None);
        let before = changed();
        let (planned, _) = place(&policy, &ranks, &session, &turn).await;
        assert_eq!(planned, 1, "late_bind {late_bind}");
        assert_eq!(
            changed() - before,
            u64::from(!late_bind),
            "plan time, late_bind {late_bind}"
        );
        if late_bind {
            let mut lease = policy.decode_lease(&turn, &ranks[planned]).unwrap();
            let binder = policy.late_binder().unwrap();
            let lease = Some(&mut lease);
            let pick = binder
                .rebind(&ranks, &ranks[planned], &turn, Some(&session), lease)
                .await;
            assert_eq!(pick, Some(1));
            assert_eq!(changed() - before, 1, "the decode leg");
        }
    }
}

/// Two decode URLs, `count` labelled ranks each, numbered from 0 per URL (vLLM hybrid LB).
fn two_urls(count: usize, seats: usize, pool: usize) -> Vec<Arc<dyn Worker>> {
    let labels: HashMap<_, _> = [
        (MAX_NUM_SEQS_LABEL.to_string(), seats.to_string()),
        (MAX_POOL_TOKENS_LABEL.to_string(), pool.to_string()),
    ]
    .into();
    ["grpc://d1:8200", "grpc://d2:8200"]
        .into_iter()
        .flat_map(|url| {
            let labels = labels.clone();
            (0..count).map(move |rank| {
                let worker = DPAwareWorkerBuilder::new(url, rank, count)
                    .worker_type(WorkerType::Decode)
                    .labels(labels.clone())
                    .build();
                Arc::new(worker) as Arc<dyn Worker>
            })
        })
        .collect()
}

#[test]
fn the_instance_group_all_takes_one_smooth_max_over_every_decode_url() {
    let workers = two_urls(2, 32, 1_000);
    let kv = [4_000_000, 3_900_000, 1_000_000, 900_000];
    let all = DpSessionCacheConfig {
        group_all: true,
        ..ctx_cfg(200.0)
    };
    let terms = ctx_terms(&workers, &kv, 20_000, &all);
    let pooled = smooth_max_rises(&kv.map(ms), ms(20_000), 0.5);
    for (term, rise) in terms.iter().zip(pooled) {
        assert!(
            (term - 200.0 * rise).abs() <= 1e-9 * term.abs().max(1.0),
            "{terms:?}"
        );
    }
    // Per URL (the default), d2's busiest rank sets d2's own max.
    let per_url = ctx_terms(&workers, &kv, 20_000, &ctx_cfg(200.0));
    assert!(per_url[2] > 100.0 * terms[2], "{per_url:?} {terms:?}");
}

/// With the group, the decode leg binds across URLs: the lease moves to the picked worker's
/// own URL model and claims its per-URL rank there.
#[tokio::test]
async fn the_instance_group_all_late_binds_across_decode_urls() {
    let cfg = DpSessionCacheConfig {
        group_all: true,
        ..CFG
    };
    let (policy, workers) = (by_cfg(cfg, true), two_urls(2, 32, 10_000_000));
    let model = policy.decode_cache().unwrap().clone();
    let tokens = prompt(5, 40_000);
    // d2 rank 1 caches the prompt.
    let mut ended = policy.decode_lease(&tokens, &workers[3]).unwrap();
    model.claim_on(&mut ended, &workers[3]);
    ended.sent();
    drop(ended);
    let session = headers("cross", None);
    // Planned on d1 rank 0; the lease was taken in d1's model.
    let mut lease = policy.decode_lease(&tokens, &workers[0]).unwrap();
    let binder = policy.late_binder().unwrap();
    let pick = binder
        .rebind(
            &workers,
            &workers[0],
            &tokens,
            Some(&session),
            Some(&mut lease),
        )
        .await;
    assert_eq!(pick, Some(3));
    assert_eq!(lease.rank(), Some(1));
    let units = model.units(&tokens);
    assert_eq!(units_held(&model, &workers[3], &units).0, units.len());
    assert_eq!(units_held(&model, &workers[1], &units), (0, 0));
    lease.sent();
    drop(lease);
    assert_eq!(units_held(&model, &workers[3], &units), (0, units.len()));
}
