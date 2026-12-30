use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, VecDeque},
    hash::{BuildHasherDefault, Hasher},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, RwLock,
    },
};

use dashmap::{mapref::entry::Entry, DashMap};
use tracing::debug;

type NodeRef = Arc<Node>;

/// Shard counts for DashMaps to balance concurrency vs allocation overhead.
/// Default DashMap uses num_cpus * 4 shards (e.g., 256 on 64-core machines).
///
/// Root node uses higher shard count since ALL requests pass through it.
/// Other nodes use lower count as traffic diverges through the tree.
///
/// This reduces memory by ~90% vs default while maintaining good concurrency.
const ROOT_SHARD_COUNT: usize = 32;
const NODE_SHARD_COUNT: usize = 8;

/// Holders of a node above which crediting looks each candidate up instead of scanning.
const FEW_HOLDERS: usize = 8;

/// Create a children DashMap for non-root nodes
#[inline]
fn new_children_map() -> DashMap<char, NodeRef, CharHasherBuilder> {
    DashMap::with_hasher_and_shard_amount(CharHasherBuilder::default(), NODE_SHARD_COUNT)
}

/// Create a tenant access time DashMap for non-root nodes
#[inline]
fn new_tenant_map() -> DashMap<TenantId, u64> {
    DashMap::with_shard_amount(NODE_SHARD_COUNT)
}

/// Interned tenant ID to avoid repeated string allocations.
/// Using Arc<str> allows cheap cloning and comparison.
pub type TenantId = Arc<str>;

/// Result of a prefix match operation, including char counts to avoid recomputation.
#[derive(Debug, Clone)]
pub struct PrefixMatchResult {
    /// The tenant that owns the matched prefix (zero-copy)
    pub tenant: TenantId,
    /// Position of `tenant` among the candidates the match was asked about
    pub candidate: Option<usize>,
    /// Number of characters matched
    pub matched_char_count: usize,
    /// Total number of characters in the input text
    pub input_char_count: usize,
}

impl PrefixMatchResult {
    /// The match of what follows the text's first `front_char_count` characters: a
    /// front that says whose blocks the text's are (a salt's digest) and is no part of
    /// the prompt. A match that ends within the front is of nothing.
    pub fn past_front(mut self, front_char_count: usize) -> Self {
        self.matched_char_count = self.matched_char_count.saturating_sub(front_char_count);
        self.input_char_count = self.input_char_count.saturating_sub(front_char_count);
        self
    }
}

/// Tenants a match may credit, by position.
pub trait Candidates {
    fn count(&self) -> usize;
    fn name(&self, index: usize) -> &str;
    fn position(&self, tenant: &str) -> Option<usize> {
        (0..self.count()).find(|&index| self.name(index) == tenant)
    }
}

impl Candidates for [&str] {
    fn count(&self) -> usize {
        self.len()
    }
    fn name(&self, index: usize) -> &str {
        self[index]
    }
}

/// A fast identity hasher for single-character keys (used in children DashMap).
/// Since chars have good distribution already, we use identity hashing with mixing.
#[derive(Default)]
struct CharHasher(u64);

impl Hasher for CharHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        // Fast path for 4-byte (char) writes - avoid loop
        if bytes.len() == 4 {
            let val = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            // Mix with golden ratio for better distribution
            self.0 = (val as u64).wrapping_mul(0x9E3779B97F4A7C15);
            return;
        }
        // Fallback for other sizes (shouldn't happen for char keys)
        for &byte in bytes {
            self.0 = self.0.wrapping_mul(0x100000001b3).wrapping_add(byte as u64);
        }
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        // Chars are u32 - use golden ratio multiplication for distribution
        self.0 = (i as u64).wrapping_mul(0x9E3779B97F4A7C15);
    }
}

type CharHasherBuilder = BuildHasherDefault<CharHasher>;

/// Advance a string slice by N characters, returning the remaining slice.
/// Returns empty string if n >= char count.
/// Optimized: uses direct byte slicing for ASCII, falls back to char_indices for UTF-8.
#[inline]
fn advance_by_chars(s: &str, n: usize) -> &str {
    if n == 0 {
        return s;
    }
    if n >= s.len() {
        return "";
    }
    // Fast path: if first N bytes are all ASCII, we can slice directly
    let bytes = s.as_bytes();
    if bytes[..n].is_ascii() {
        // Safe: we verified all bytes in [0..n] are ASCII (valid UTF-8 boundary)
        return &s[n..];
    }
    // Slow path: UTF-8 requires char-by-char traversal
    s.char_indices()
        .nth(n)
        .map(|(idx, _)| &s[idx..])
        .unwrap_or("")
}

/// Get the first N characters of a string as a new String.
/// More efficient than chars().take(n).collect() for known bounds.
#[cfg(test)]
#[inline]
fn take_chars(s: &str, n: usize) -> String {
    if n == 0 {
        return String::new();
    }
    s.char_indices()
        .nth(n)
        .map(|(idx, _)| s[..idx].to_string())
        .unwrap_or_else(|| s.to_string())
}

/// Node text with cached character count to avoid repeated O(n) chars().count() calls.
#[derive(Debug)]
struct NodeText {
    /// The actual text stored in this node
    text: String,
    /// Cached character count (UTF-8 chars, not bytes)
    char_count: usize,
}

impl NodeText {
    #[inline]
    fn new(text: String) -> Self {
        let char_count = text.chars().count();
        Self { text, char_count }
    }

    #[inline]
    fn empty() -> Self {
        Self {
            text: String::new(),
            char_count: 0,
        }
    }

    #[inline]
    fn char_count(&self) -> usize {
        self.char_count
    }

    #[inline]
    fn as_str(&self) -> &str {
        &self.text
    }

    #[inline]
    fn first_char(&self) -> Option<char> {
        self.text.chars().next()
    }

    /// Split the text at a character boundary, returning the prefix and suffix.
    /// This is more efficient than slice_by_chars as it computes both at once.
    #[inline]
    fn split_at_char(&self, char_idx: usize) -> (NodeText, NodeText) {
        if char_idx == 0 {
            return (NodeText::empty(), self.clone_text());
        }
        if char_idx >= self.char_count {
            return (self.clone_text(), NodeText::empty());
        }

        // Find byte index for the character boundary
        let byte_idx = self
            .text
            .char_indices()
            .nth(char_idx)
            .map(|(i, _)| i)
            .unwrap_or(self.text.len());

        let prefix = NodeText {
            text: self.text[..byte_idx].to_string(),
            char_count: char_idx,
        };
        let suffix = NodeText {
            text: self.text[byte_idx..].to_string(),
            char_count: self.char_count - char_idx,
        };
        (prefix, suffix)
    }

    #[inline]
    fn clone_text(&self) -> NodeText {
        NodeText {
            text: self.text.clone(),
            char_count: self.char_count,
        }
    }
}

impl Clone for NodeText {
    fn clone(&self) -> Self {
        self.clone_text()
    }
}

/// Global epoch counter for LRU ordering.
/// Uses a simple incrementing counter instead of wall clock time.
///
/// Benefits:
/// - No syscall overhead (vs SystemTime::now())
/// - Smaller memory footprint (u64 vs u128)
/// - Perfectly monotonic (no clock skew issues)
///
/// For LRU eviction, relative ordering is all that matters.
static EPOCH_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Get the next epoch value for LRU timestamp ordering.
/// Uses fetch_add for lock-free, monotonically increasing values.
/// Relaxed ordering is sufficient since we only need eventual consistency
/// for approximate LRU behavior.
#[inline]
fn get_epoch() -> u64 {
    EPOCH_COUNTER.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug)]
struct Node {
    /// Children nodes indexed by first character.
    /// Using custom hasher optimized for char keys.
    children: DashMap<char, NodeRef, CharHasherBuilder>,
    /// Node text with cached character count
    text: RwLock<NodeText>,
    /// Per-tenant last access epoch for LRU ordering. Using TenantId (Arc<str>) for cheap cloning.
    tenant_last_access_time: DashMap<TenantId, u64>,
    /// Parent pointer for upward traversal during timestamp updates
    parent: RwLock<Option<NodeRef>>,
    /// The holder with the newest timestamp above 0, so a match need not scan holders
    newest: parking_lot::RwLock<Option<TenantId>>,
}

impl Node {
    /// Records `tenant`'s access at `epoch`, newer than every holder's, while it holds the
    /// node: a tenant evicted or removed since it was read is not put back.
    fn stamp(&self, tenant: &TenantId, epoch: u64) {
        if let Some(mut accessed) = self.tenant_last_access_time.get_mut(tenant.as_ref()) {
            *accessed = epoch;
            // `forget` reads the holders while holding `newest`: release the holder first.
            drop(accessed);
            *self.newest.write() = Some(Arc::clone(tenant));
        }
    }

    /// Whether nothing is left of the node: no tenant holds it and it has no child.
    fn is_empty(&self) -> bool {
        self.children.is_empty() && self.tenant_last_access_time.is_empty()
    }

    /// Removes `tenant`, finding the newest holder again if it was that one.
    fn forget(&self, tenant: &str) {
        self.tenant_last_access_time.remove(tenant);
        let mut newest = self.newest.write();
        if newest.as_deref() == Some(tenant) {
            *newest = self
                .tenant_last_access_time
                .iter()
                .filter(|entry| *entry.value() > 0)
                .max_by_key(|entry| *entry.value())
                .map(|entry| Arc::clone(entry.key()));
        }
    }
}

/// The newest of the candidates offered so far, the first one on a tie.
#[derive(Default)]
struct Newest(Option<(u64, usize, TenantId)>);

impl Newest {
    fn offer(&mut self, accessed: u64, index: usize, tenant: &TenantId) {
        let newer = self.0.as_ref().is_none_or(|(newest, first, _)| {
            accessed > *newest || (accessed == *newest && index < *first)
        });
        if newer {
            self.0 = Some((accessed, index, Arc::clone(tenant)));
        }
    }
}

#[derive(Debug)]
pub struct Tree {
    root: NodeRef,
    /// Per-tenant character count for size tracking. Using TenantId for consistency.
    pub tenant_char_count: DashMap<TenantId, usize>,
}

// For the heap

struct EvictionEntry {
    timestamp: u64,
    tenant: TenantId,
    node: NodeRef,
}

impl Eq for EvictionEntry {}

#[allow(clippy::non_canonical_partial_ord_impl)]
impl PartialOrd for EvictionEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.timestamp.cmp(&other.timestamp))
    }
}

impl Ord for EvictionEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.timestamp.cmp(&other.timestamp)
    }
}

impl PartialEq for EvictionEntry {
    fn eq(&self, other: &Self) -> bool {
        self.timestamp == other.timestamp
    }
}

// For char operations
// Note that in rust, `.len()` or slice is operated on the "byte" level. It causes issues for UTF-8 characters because one character might use multiple bytes.
// https://en.wikipedia.org/wiki/UTF-8

/// Count matching prefix characters between two strings.
/// Returns the number of characters that match from the start.
/// Optimized: uses fast byte comparison for ASCII, falls back to char iteration for UTF-8.
#[inline]
fn shared_prefix_count(a: &str, b: &str) -> usize {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();

    // Find common byte prefix length using iterator (potentially SIMD-optimized)
    let common_byte_len = a_bytes
        .iter()
        .zip(b_bytes)
        .position(|(&a_byte, &b_byte)| a_byte != b_byte)
        .unwrap_or_else(|| a_bytes.len().min(b_bytes.len()));

    // If the common byte prefix is all ASCII, byte count == char count
    // Otherwise, fall back to char-by-char comparison for UTF-8 safety
    if a_bytes[..common_byte_len].is_ascii() {
        common_byte_len
    } else {
        shared_prefix_count_chars(a, b)
    }
}

/// Fallback char-by-char comparison for strings with non-ASCII characters.
#[inline]
fn shared_prefix_count_chars(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(a_char, b_char)| a_char == b_char)
        .count()
}

/// Intern a tenant string into an Arc<str> for efficient storage and comparison.
#[inline]
fn intern_tenant(tenant: &str) -> TenantId {
    Arc::from(tenant)
}

#[cfg(test)]
thread_local! {
    /// Run by this thread's detach of a node each time it is about to lock a parent's
    /// children, holding nothing (tests).
    static BEFORE_A_DETACH_LOCKS_CHILDREN: std::cell::RefCell<Option<Box<dyn Fn()>>> =
        const { std::cell::RefCell::new(None) };
}

impl Default for Tree {
    fn default() -> Self {
        Self::new()
    }
}

impl Tree {
    /*
    Thread-safe multi tenant radix tree

    1. Storing data for multiple tenants (the overlap of multiple radix tree)
    2. Node-level lock to enable concurrent access on nodes
    3. Leaf LRU eviction based on tenant access time

    Optimizations:
    - Cached character counts in NodeText to avoid O(n) chars().count() calls
    - Interned tenant IDs (Arc<str>) for cheap cloning and comparison
    - Batched timestamp updates to reduce syscalls
    - Custom hasher for char keys in children DashMap
    */

    pub fn new() -> Self {
        Tree {
            // Root uses higher shard count since ALL requests pass through it
            root: Arc::new(Node {
                children: DashMap::with_hasher_and_shard_amount(
                    CharHasherBuilder::default(),
                    ROOT_SHARD_COUNT,
                ),
                text: RwLock::new(NodeText::empty()),
                tenant_last_access_time: DashMap::with_shard_amount(ROOT_SHARD_COUNT),
                parent: RwLock::new(None),
                newest: parking_lot::RwLock::new(None),
            }),
            tenant_char_count: DashMap::with_shard_amount(ROOT_SHARD_COUNT),
        }
    }

    pub fn insert(&self, text: &str, tenant: &str) {
        // Insert text into tree with given tenant
        // Use slice-based traversal to avoid Vec<char> allocation

        // Intern the tenant ID once for reuse
        let tenant_id = intern_tenant(tenant);

        // Ensure tenant exists at root (don't update timestamp - root is never evicted)
        self.root
            .tenant_last_access_time
            .entry(Arc::clone(&tenant_id))
            .or_insert(0);

        self.tenant_char_count
            .entry(Arc::clone(&tenant_id))
            .or_insert(0);

        // Track remaining text as a slice - no allocation needed
        let mut remaining = text;
        let mut prev = Arc::clone(&self.root);

        // Result type to carry state out of the match block
        // This allows the entry guard to be dropped before we update prev
        enum InsertStep {
            Done,
            Continue {
                next_prev: NodeRef,
                advance_chars: usize,
            },
        }

        while !remaining.is_empty() {
            let first_char = remaining.chars().next().unwrap();

            // Use entry API for atomic check-and-insert semantics (required for thread safety)
            let step = match prev.children.entry(first_char) {
                Entry::Vacant(entry) => {
                    // No match - create new node with remaining text (this is the leaf)
                    // Compute remaining char count lazily - only here when creating leaf
                    let remaining_char_count = remaining.chars().count();
                    let epoch = get_epoch();

                    let new_node = Arc::new(Node {
                        children: new_children_map(),
                        text: RwLock::new(NodeText::new(remaining.to_string())),
                        tenant_last_access_time: new_tenant_map(),
                        parent: RwLock::new(Some(Arc::clone(&prev))),
                        newest: parking_lot::RwLock::new(Some(Arc::clone(&tenant_id))),
                    });

                    // Attach tenant to the new leaf node with timestamp
                    self.tenant_char_count
                        .entry(Arc::clone(&tenant_id))
                        .and_modify(|count| *count += remaining_char_count)
                        .or_insert(remaining_char_count);
                    new_node
                        .tenant_last_access_time
                        .insert(Arc::clone(&tenant_id), epoch);

                    entry.insert(new_node);
                    InsertStep::Done
                }

                Entry::Occupied(mut entry) => {
                    let matched_node = entry.get().clone();

                    let matched_node_text = matched_node.text.read().unwrap();
                    let matched_node_text_count = matched_node_text.char_count();
                    let matched_node_text_str = matched_node_text.as_str();

                    // Use slice-based comparison - no allocation
                    let shared_count = shared_prefix_count(remaining, matched_node_text_str);

                    if shared_count < matched_node_text_count {
                        // Split the matched node
                        let (matched_text, contracted_text) =
                            matched_node_text.split_at_char(shared_count);
                        let matched_text_count = shared_count;

                        // Drop read lock before creating new node
                        drop(matched_node_text);

                        let new_node = Arc::new(Node {
                            text: RwLock::new(matched_text),
                            children: new_children_map(),
                            parent: RwLock::new(Some(Arc::clone(&prev))),
                            tenant_last_access_time: matched_node.tenant_last_access_time.clone(),
                            newest: parking_lot::RwLock::new(matched_node.newest.read().clone()),
                        });

                        let first_new_char = contracted_text.first_char().unwrap();
                        new_node
                            .children
                            .insert(first_new_char, Arc::clone(&matched_node));

                        entry.insert(Arc::clone(&new_node));

                        // Written under `prev`'s children, which `entry` holds: whoever waits
                        // for a node's children must not hold the text of one of them
                        // (`detach_emptied`). The parent is written before the text is
                        // released, so that a reader of both under the text (`place_of`) sees
                        // the node where it was or where it is, never its new text below its
                        // old parent.
                        let mut text = matched_node.text.write().unwrap();
                        *text = contracted_text;
                        *matched_node.parent.write().unwrap() = Some(Arc::clone(&new_node));
                        drop(text);

                        // Attach tenant to the new split node (intermediate - no timestamp update)
                        // The cloned DashMap already has the tenant; just ensure char count is correct
                        if !new_node
                            .tenant_last_access_time
                            .contains_key(tenant_id.as_ref())
                        {
                            self.tenant_char_count
                                .entry(Arc::clone(&tenant_id))
                                .and_modify(|count| *count += matched_text_count)
                                .or_insert(matched_text_count);
                            new_node
                                .tenant_last_access_time
                                .insert(Arc::clone(&tenant_id), 0);
                        }

                        InsertStep::Continue {
                            next_prev: new_node,
                            advance_chars: shared_count,
                        }
                    } else {
                        // Full match - move to next node (intermediate - no timestamp update)
                        drop(matched_node_text);

                        // Ensure tenant exists at this intermediate node
                        if !matched_node
                            .tenant_last_access_time
                            .contains_key(tenant_id.as_ref())
                        {
                            self.tenant_char_count
                                .entry(Arc::clone(&tenant_id))
                                .and_modify(|count| *count += matched_node_text_count)
                                .or_insert(matched_node_text_count);
                            matched_node
                                .tenant_last_access_time
                                .insert(Arc::clone(&tenant_id), 0);
                        }

                        InsertStep::Continue {
                            next_prev: matched_node,
                            advance_chars: shared_count,
                        }
                    }
                }
            };

            // Entry guard is now dropped - safe to update prev
            match step {
                InsertStep::Done => return, // New leaf created with timestamp, we're done
                InsertStep::Continue {
                    next_prev,
                    advance_chars,
                } => {
                    prev = next_prev;
                    remaining = advance_by_chars(remaining, advance_chars);
                }
            }
        }

        // Loop exited normally (remaining empty) - prev is the leaf node
        // Update its timestamp for LRU ordering
        prev.stamp(&tenant_id, get_epoch());
    }

    /// The deepest node on `text`'s path through nodes `holds` accepts, and the characters
    /// matched up to it. A partial match into a node counts.
    fn deepest_match(&self, text: &str, holds: impl Fn(&Node) -> bool) -> (NodeRef, usize) {
        let mut remaining = text;
        let mut matched_chars = 0;
        let mut curr = Arc::clone(&self.root);
        while let Some(first_char) = remaining.chars().next() {
            let Some(child) = curr.children.get(&first_char).map(|e| e.value().clone()) else {
                break;
            };
            if !holds(&child) {
                break;
            }
            // Use slice-based comparison - no allocation
            let child_text = child.text.read().unwrap();
            let child_chars = child_text.char_count();
            let shared = shared_prefix_count(remaining, child_text.as_str());
            drop(child_text);
            matched_chars += shared;
            curr = child;
            if shared < child_chars {
                break;
            }
            remaining = advance_by_chars(remaining, shared);
        }
        (curr, matched_chars)
    }

    /// The candidate holding `node` with the newest recorded timestamp, the first one on a
    /// tie, and its position among `tenants`.
    fn credit<C: Candidates + ?Sized>(node: &Node, tenants: &C) -> Option<(usize, TenantId)> {
        let holders = &node.tenant_last_access_time;
        let newest = node.newest.read().clone();
        let credited = match newest {
            // Usually the newest holder is a candidate, and no holder needs a look.
            Some(newest) if holders.contains_key(newest.as_ref()) => tenants
                .position(&newest)
                .map(|index| (index, newest))
                .or_else(|| Self::newest_candidate(node, tenants)),
            Some(_) => Self::newest_candidate(node, tenants),
            // No holder has a timestamp, so they all tie.
            None => (0..tenants.count()).find_map(|index| {
                let entry = holders.get(tenants.name(index))?;
                Some((index, Arc::clone(entry.key())))
            }),
        }?;
        // Refresh 1 in 8 matches to reduce DashMap contention; LRU eviction only needs
        // approximate timestamps.
        let epoch = get_epoch();
        if epoch & 0x7 == 0 {
            node.stamp(&credited.1, epoch);
        }
        Some(credited)
    }

    /// [`Self::credit`] when the newest holder is not a candidate: scans a node few
    /// tenants hold, and looks each candidate up past [`FEW_HOLDERS`].
    fn newest_candidate<C: Candidates + ?Sized>(
        node: &Node,
        tenants: &C,
    ) -> Option<(usize, TenantId)> {
        let holders = &node.tenant_last_access_time;
        let mut newest = Newest::default();
        let mut scanned = 0;
        for entry in holders.iter() {
            scanned += 1;
            if scanned > FEW_HOLDERS {
                break;
            }
            if let Some(index) = tenants.position(entry.key()) {
                newest.offer(*entry.value(), index, entry.key());
            }
        }
        if scanned > FEW_HOLDERS {
            newest = Newest::default();
            for index in 0..tenants.count() {
                if let Some(entry) = holders.get(tenants.name(index)) {
                    newest.offer(*entry.value(), index, entry.key());
                }
            }
        }
        newest.0.map(|(_, index, tenant)| (index, tenant))
    }

    /// The longest prefix of `text` any of `tenants` holds, credited to the one with the
    /// newest recorded timestamp at the deepest matched node, the first in `tenants` on a
    /// tie ("empty" if none holds the root). `insert` records a timestamp only where a text
    /// ends or a node is created, so on a shared node this is usually its creator.
    pub fn prefix_match_among(&self, text: &str, tenants: &[&str]) -> PrefixMatchResult {
        self.prefix_match_in(text, tenants)
    }

    /// [`Self::prefix_match_among`] for any [`Candidates`].
    pub fn prefix_match_in<C: Candidates + ?Sized>(
        &self,
        text: &str,
        tenants: &C,
    ) -> PrefixMatchResult {
        // Walk freely first: a tenant of the deepest node holds the whole path, and one of
        // them is usually a candidate. Walk only through candidates' nodes when none is.
        let (mut node, mut matched_chars) = self.deepest_match(text, |_| true);
        let mut credited = Self::credit(&node, tenants);
        if credited.is_none() {
            (node, matched_chars) = self.deepest_match(text, |node| {
                (0..tenants.count()).any(|index| {
                    node.tenant_last_access_time
                        .contains_key(tenants.name(index))
                })
            });
            credited = Self::credit(&node, tenants);
        }
        let (candidate, tenant) = credited.unzip();
        PrefixMatchResult {
            tenant: tenant.unwrap_or_else(|| Arc::from("empty")),
            candidate,
            matched_char_count: matched_chars,
            input_char_count: text.chars().count(),
        }
    }

    /// Return the list of tenants for which this node is a leaf.
    /// A tenant is a leaf at this node if no children have that tenant.
    fn leaf_of(node: &NodeRef) -> Vec<TenantId> {
        let mut candidates: HashMap<TenantId, bool> = node
            .tenant_last_access_time
            .iter()
            .map(|entry| (Arc::clone(entry.key()), true))
            .collect();

        for child in node.children.iter() {
            for tenant in child.value().tenant_last_access_time.iter() {
                // Mark as non-leaf if any child has this tenant
                candidates.insert(Arc::clone(tenant.key()), false);
            }
        }

        candidates
            .into_iter()
            .filter(|(_, is_leaf)| *is_leaf)
            .map(|(tenant, _)| tenant)
            .collect()
    }

    /// Where `node` hangs: its parent and the character it is under there. `None` for the
    /// root.
    ///
    /// Both are read under the node's text, and the text is released before this returns.
    /// A split writes the two under the text as well, so the pair is of one moment.
    fn place_of(node: &NodeRef) -> Option<(NodeRef, char)> {
        let text = node.text.read().unwrap();
        let parent = node.parent.read().unwrap().clone()?;
        Some((parent, text.first_char()?))
    }

    /// Takes `node`, which no tenant holds any more and which has no child, out of its
    /// parent's children, and with it every node above that this leaves in the same state.
    fn detach_emptied(node: &NodeRef) {
        Self::detach_emptied_from(node, Self::place_of(node));
    }

    /// [`Self::detach_emptied`] for a node last seen at `place`.
    ///
    /// The place is read, and the node's text released, before the parent's children are
    /// locked. `insert` locks a node's children and, under that lock, writes the text of
    /// the child it splits: a text held while waiting for the parent's children deadlocks
    /// with it.
    ///
    /// Only the entry that is still this node, and still empty, is removed: an `insert`
    /// in between may have given the node a tenant, or split it. A split moves the node
    /// below a new one, so the entry at the place read is then another node, and the
    /// node is looked for again where it is now. A split holds the lock `remove_if`
    /// takes, the old parent's children under the node's old first character, until the
    /// node's parent is written: once `remove_if` has returned without the node, its
    /// parent read again tells whether it was split. Each split shortens the node's
    /// text, so this ends.
    ///
    /// A parent that lost its last tenant while it still had this child is empty once
    /// the child is out, and nothing would look at it again: it has no tenant an
    /// eviction could find it by. It is taken out the same way, and so on upwards, up to
    /// the first node a tenant holds or that has another child, or the root. Whoever
    /// takes the last tenant or the last child off a node looks at it after that, so one
    /// of them sees it empty.
    fn detach_emptied_from(node: &NodeRef, mut place: Option<(NodeRef, char)>) {
        let mut node = Arc::clone(node);
        while let Some((parent, first_char)) = place {
            #[cfg(test)]
            BEFORE_A_DETACH_LOCKS_CHILDREN.with(|hook| {
                if let Some(hook) = hook.borrow().as_ref() {
                    hook();
                }
            });
            let removed = parent.children.remove_if(&first_char, |_, child| {
                Arc::ptr_eq(child, &node) && child.is_empty()
            });
            if removed.is_none() {
                place = Self::place_of(&node).filter(|(now, _)| !Arc::ptr_eq(now, &parent));
            } else if parent.is_empty() {
                // Checked again under its own parent's children by `remove_if`.
                place = Self::place_of(&parent);
                node = parent;
            } else {
                return;
            }
        }
    }

    pub fn evict_tenant_by_size(&self, max_size: usize) {
        // Calculate used size and collect leaves
        let mut stack = vec![Arc::clone(&self.root)];
        let mut pq = BinaryHeap::new();

        while let Some(curr) = stack.pop() {
            for child in curr.children.iter() {
                stack.push(Arc::clone(child.value()));
            }

            // Add leaves to priority queue
            for tenant in Tree::leaf_of(&curr) {
                if let Some(timestamp) = curr.tenant_last_access_time.get(tenant.as_ref()) {
                    pq.push(Reverse(EvictionEntry {
                        timestamp: *timestamp,
                        tenant: Arc::clone(&tenant),
                        node: Arc::clone(&curr),
                    }));
                }
            }
        }

        debug!("Before eviction - Used size per tenant:");
        for entry in self.tenant_char_count.iter() {
            debug!("Tenant: {}, Size: {}", entry.key(), entry.value());
        }

        // Process eviction
        while let Some(Reverse(entry)) = pq.pop() {
            let EvictionEntry { tenant, node, .. } = entry;

            if let Some(used_size) = self.tenant_char_count.get(tenant.as_ref()) {
                if *used_size <= max_size {
                    continue;
                }
            }

            // Verify this node is still a leaf for this tenant (may have changed)
            // A node is a leaf for a tenant if no children have that tenant
            let is_still_leaf = node.tenant_last_access_time.contains_key(tenant.as_ref())
                && !node.children.iter().any(|child| {
                    child
                        .value()
                        .tenant_last_access_time
                        .contains_key(tenant.as_ref())
                });
            if !is_still_leaf {
                continue;
            }

            // Decrement when removing tenant from node
            let node_len = node.text.read().unwrap().char_count();
            self.tenant_char_count
                .entry(Arc::clone(&tenant))
                .and_modify(|count| {
                    *count = count.saturating_sub(node_len);
                });

            // Remove tenant from node
            node.forget(tenant.as_ref());

            // Get parent reference outside of the borrow scope
            let parent_opt = node.parent.read().unwrap().clone();

            // Remove empty nodes
            if node.is_empty() {
                Self::detach_emptied(&node);
            }

            // If parent has this tenant and no other children have it,
            // parent becomes a new leaf - add to priority queue
            if let Some(ref parent) = parent_opt {
                if parent.tenant_last_access_time.contains_key(tenant.as_ref()) {
                    let has_child_with_tenant = parent.children.iter().any(|child| {
                        child
                            .value()
                            .tenant_last_access_time
                            .contains_key(tenant.as_ref())
                    });

                    if !has_child_with_tenant {
                        // Add parent to priority queue as new leaf
                        if let Some(timestamp) = parent.tenant_last_access_time.get(tenant.as_ref())
                        {
                            pq.push(Reverse(EvictionEntry {
                                timestamp: *timestamp,
                                tenant: Arc::clone(&tenant),
                                node: Arc::clone(parent),
                            }));
                        }
                    }
                }
            }
        }

        debug!("After eviction - Used size per tenant:");
        for entry in self.tenant_char_count.iter() {
            debug!("Tenant: {}, Size: {}", entry.key(), entry.value());
        }
    }

    pub fn remove_tenant(&self, tenant: &str) {
        // Intern tenant ID once for efficient lookups
        let tenant_id = intern_tenant(tenant);

        // 1. Find all the leaves for the tenant
        // A leaf is a node that has this tenant but no children have it
        let mut stack = vec![Arc::clone(&self.root)];
        let mut queue = VecDeque::new();

        while let Some(curr) = stack.pop() {
            for child in curr.children.iter() {
                stack.push(Arc::clone(child.value()));
            }

            // Check if this node is a leaf for the tenant
            if curr
                .tenant_last_access_time
                .contains_key(tenant_id.as_ref())
            {
                let has_child_with_tenant = curr.children.iter().any(|child| {
                    child
                        .value()
                        .tenant_last_access_time
                        .contains_key(tenant_id.as_ref())
                });
                if !has_child_with_tenant {
                    queue.push_back(Arc::clone(&curr));
                }
            }
        }

        // 2. Start from the leaves and traverse up to the root, removing the tenant from each node
        while let Some(curr) = queue.pop_front() {
            // Remove tenant from node
            curr.forget(tenant_id.as_ref());

            // Get parent reference outside of the borrow scope
            let parent_opt = curr.parent.read().unwrap().clone();

            // Remove empty nodes
            if curr.is_empty() {
                Self::detach_emptied(&curr);
            }

            // If parent has this tenant and no other children have it,
            // parent becomes a new leaf - add to queue
            if let Some(ref parent) = parent_opt {
                if parent
                    .tenant_last_access_time
                    .contains_key(tenant_id.as_ref())
                {
                    let has_child_with_tenant = parent.children.iter().any(|child| {
                        child
                            .value()
                            .tenant_last_access_time
                            .contains_key(tenant_id.as_ref())
                    });

                    if !has_child_with_tenant {
                        queue.push_back(Arc::clone(parent));
                    }
                }
            }
        }

        // 3. Remove the tenant from the tenant_char_count map
        self.tenant_char_count.remove(tenant_id.as_ref());
    }

    #[allow(dead_code)]
    pub fn get_tenant_char_count(&self) -> HashMap<String, usize> {
        self.tenant_char_count
            .iter()
            .map(|entry| (entry.key().to_string(), *entry.value()))
            .collect()
    }

    #[allow(dead_code)]
    pub fn get_used_size_per_tenant(&self) -> HashMap<String, usize> {
        // perform a DFS to traverse all nodes and calculate the total size used by each tenant

        let mut used_size_per_tenant: HashMap<String, usize> = HashMap::new();
        let mut stack = vec![Arc::clone(&self.root)];

        while let Some(curr) = stack.pop() {
            // Use cached char count instead of chars().count()
            let text_count = curr.text.read().unwrap().char_count();

            for tenant in curr.tenant_last_access_time.iter() {
                let size = used_size_per_tenant
                    .entry(tenant.key().to_string())
                    .or_insert(0);
                *size += text_count;
            }

            for child in curr.children.iter() {
                stack.push(Arc::clone(child.value()));
            }
        }

        used_size_per_tenant
    }

    #[allow(dead_code)]
    fn node_to_string(node: &NodeRef, prefix: &str, is_last: bool) -> String {
        let mut result = String::new();

        // Add prefix and branch character
        result.push_str(prefix);
        result.push_str(if is_last { "└── " } else { "├── " });

        // Add node text
        let node_text = node.text.read().unwrap();
        result.push_str(&format!("'{}' [", node_text.as_str()));

        // Add tenant information with epoch values
        let mut tenant_info = Vec::new();
        for entry in node.tenant_last_access_time.iter() {
            let tenant_id = entry.key();
            let epoch = entry.value();
            tenant_info.push(format!("{} | epoch:{}", tenant_id, epoch));
        }

        result.push_str(&tenant_info.join(", "));
        result.push_str("]\n");

        // Process children
        let children: Vec<_> = node.children.iter().collect();
        let child_count = children.len();

        for (i, entry) in children.iter().enumerate() {
            let is_last_child = i == child_count - 1;
            let new_prefix = format!("{}{}", prefix, if is_last { "    " } else { "│   " });

            result.push_str(&Tree::node_to_string(
                entry.value(),
                &new_prefix,
                is_last_child,
            ));
        }

        result
    }

    #[allow(dead_code)]
    pub fn pretty_print(&self) {
        if self.root.children.is_empty() {
            return;
        }

        let mut result = String::new();
        let children: Vec<_> = self.root.children.iter().collect();
        let child_count = children.len();

        for (i, entry) in children.iter().enumerate() {
            let is_last = i == child_count - 1;
            result.push_str(&Tree::node_to_string(entry.value(), "", is_last));
        }

        println!("{result}");
    }
}

#[cfg(test)]
impl Tree {
    /// [`Self::prefix_match_among`] over every tenant.
    pub fn prefix_match_with_counts(&self, text: &str) -> PrefixMatchResult {
        let (node, matched_chars) = self.deepest_match(text, |_| true);
        let tenants: Vec<TenantId> = node
            .tenant_last_access_time
            .iter()
            .map(|entry| Arc::clone(entry.key()))
            .collect();
        let names: Vec<&str> = tenants.iter().map(AsRef::as_ref).collect();
        let (candidate, tenant) = Self::credit(&node, names.as_slice()).unzip();
        PrefixMatchResult {
            tenant: tenant.unwrap_or_else(|| Arc::from("empty")),
            candidate,
            matched_char_count: matched_chars,
            input_char_count: text.chars().count(),
        }
    }

    pub fn prefix_match(&self, text: &str) -> (String, String) {
        let result = self.prefix_match_with_counts(text);
        let matched_text = take_chars(text, result.matched_char_count);
        (matched_text, result.tenant.to_string())
    }

    /// The prefix of `text` that `tenant` holds, refreshing its timestamp there.
    pub fn prefix_match_tenant(&self, text: &str, tenant: &str) -> String {
        let holds = |node: &Node| node.tenant_last_access_time.contains_key(tenant);
        let (node, matched_chars) = self.deepest_match(text, holds);
        if holds(&node) {
            node.stamp(&intern_tenant(tenant), get_epoch());
        }
        take_chars(text, matched_chars)
    }
}

//  Unit tests
#[cfg(test)]
mod tests {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    use rand::{
        distr::{Alphanumeric, SampleString},
        rng as thread_rng, Rng,
    };

    use super::*;

    /// Helper to convert tenant_char_count to HashMap<String, usize> for comparison
    fn get_maintained_counts(tree: &Tree) -> HashMap<String, usize> {
        tree.tenant_char_count
            .iter()
            .map(|entry| (entry.key().to_string(), *entry.value()))
            .collect()
    }

    #[test]
    fn test_tenant_char_count() {
        let tree = Tree::new();

        tree.insert("apple", "tenant1");
        tree.insert("apricot", "tenant1");
        tree.insert("banana", "tenant1");
        tree.insert("amplify", "tenant2");
        tree.insert("application", "tenant2");

        let computed_sizes = tree.get_used_size_per_tenant();
        let maintained_counts = get_maintained_counts(&tree);

        println!("Phase 1 - Maintained vs Computed counts:");
        println!(
            "Maintained: {:?}\nComputed: {:?}",
            maintained_counts, computed_sizes
        );
        assert_eq!(
            maintained_counts, computed_sizes,
            "Phase 1: Initial insertions"
        );

        tree.insert("apartment", "tenant1");
        tree.insert("appetite", "tenant2");
        tree.insert("ball", "tenant1");
        tree.insert("box", "tenant2");

        let computed_sizes = tree.get_used_size_per_tenant();
        let maintained_counts = get_maintained_counts(&tree);

        println!("Phase 2 - Maintained vs Computed counts:");
        println!(
            "Maintained: {:?}\nComputed: {:?}",
            maintained_counts, computed_sizes
        );
        assert_eq!(
            maintained_counts, computed_sizes,
            "Phase 2: Additional insertions"
        );

        tree.insert("zebra", "tenant1");
        tree.insert("zebra", "tenant2");
        tree.insert("zero", "tenant1");
        tree.insert("zero", "tenant2");

        let computed_sizes = tree.get_used_size_per_tenant();
        let maintained_counts = get_maintained_counts(&tree);

        println!("Phase 3 - Maintained vs Computed counts:");
        println!(
            "Maintained: {:?}\nComputed: {:?}",
            maintained_counts, computed_sizes
        );
        assert_eq!(
            maintained_counts, computed_sizes,
            "Phase 3: Overlapping insertions"
        );

        tree.evict_tenant_by_size(10);

        let computed_sizes = tree.get_used_size_per_tenant();
        let maintained_counts = get_maintained_counts(&tree);

        println!("Phase 4 - Maintained vs Computed counts:");
        println!(
            "Maintained: {:?}\nComputed: {:?}",
            maintained_counts, computed_sizes
        );
        assert_eq!(maintained_counts, computed_sizes, "Phase 4: After eviction");
    }

    fn random_string(len: usize) -> String {
        Alphanumeric.sample_string(&mut thread_rng(), len)
    }

    /// A match counts from after the text's front: one that goes past it is of what
    /// follows, one that ends within it of nothing.
    #[test]
    fn test_a_match_counts_from_after_the_texts_front() {
        let tree = Tree::new();
        tree.insert("AAAAhello world", "tenant1");
        let matched = |text: &str| tree.prefix_match_among(text, &["tenant1"]);
        let whole = matched("AAAAhello there");
        assert_eq!((whole.matched_char_count, whole.input_char_count), (10, 15));
        let past = whole.past_front(4);
        assert_eq!((past.matched_char_count, past.input_char_count), (6, 11));
        let other = matched("AABBhello world").past_front(4);
        assert_eq!((other.matched_char_count, other.input_char_count), (0, 11));
        // A text no longer than its front has nothing after it.
        let bare = matched("AAAA").past_front(4);
        assert_eq!((bare.matched_char_count, bare.input_char_count), (0, 0));
        let short = matched("AA").past_front(4);
        assert_eq!((short.matched_char_count, short.input_char_count), (0, 0));
    }

    #[test]
    fn test_cold_start() {
        let tree = Tree::new();

        let (matched_text, tenant) = tree.prefix_match("hello");

        assert_eq!(matched_text, "");
        assert_eq!(tenant, "empty");
    }

    #[test]
    fn test_match_on_a_tenantless_node_records_no_tenant() {
        let tree = Tree::new();

        // A match refreshes a timestamp once in eight epochs, and the epoch is
        // process-wide: enough matches to cross several refreshes.
        for _ in 0..256 {
            let (_, tenant) = tree.prefix_match("key1");
            assert_eq!(tenant, "empty");
        }

        assert_eq!(
            tree.get_used_size_per_tenant(),
            HashMap::new(),
            "the placeholder tenant was recorded on the root"
        );
    }

    #[test]
    fn test_prefix_match_among_ignores_other_tenants() {
        // Twice, so "a"'s timestamp is above 0 should it have taken the first epoch.
        let tree = Tree::new();
        tree.insert("hello world", "a");
        tree.insert("hello world", "a");
        tree.insert("hello there", "b");
        let matched = |text: &str, tenants: &[&str]| {
            let result = tree.prefix_match_among(text, tenants);
            (result.matched_char_count, result.tenant.to_string())
        };

        // The shared node was created by "a", yet "b" is credited what it holds.
        assert_eq!(
            tree.prefix_match_with_counts("hello you").tenant.as_ref(),
            "a"
        );
        assert_eq!(matched("hello you", &["b"]), (6, "b".into()));
        assert_eq!(matched("hello world", &["b"]), (6, "b".into()));
        assert_eq!(matched("hello world", &["a", "b"]), (11, "a".into()));
        assert_eq!(matched("hello world", &["c"]), (0, "empty".into()));
    }

    #[test]
    fn test_prefix_match_among_credits_the_newest_timestamp_then_the_first() {
        // Passing through a node records no timestamp, so its creator is credited. The
        // second insert keeps "a"'s timestamp above 0 should it have taken the first epoch.
        let tree = Tree::new();
        tree.insert("hello world", "a");
        tree.insert("hello world", "a");
        for _ in 0..3 {
            tree.insert("hello there", "b");
        }
        let credited = tree.prefix_match_among("hello you", &["b", "a"]);
        assert_eq!(credited.tenant.as_ref(), "a");

        // Both are at 0 on the root: the first candidate.
        let tree = Tree::new();
        tree.insert("abc", "a");
        tree.insert("xyz", "b");
        assert_eq!(
            tree.prefix_match_among("q", &["b", "a"]).tenant.as_ref(),
            "b"
        );
    }

    #[test]
    fn test_prefix_match_among_credits_the_newest_of_many_holders() {
        let tree = Tree::new();
        let tenants: Vec<String> = (0..10).map(|i| format!("t{i}")).collect();
        for tenant in &tenants {
            tree.insert("shared", tenant);
        }
        tree.insert("shared", "t7");
        let all: Vec<&str> = tenants.iter().map(String::as_str).collect();
        let credited = tree.prefix_match_among("shared", &all);
        assert_eq!(
            (credited.tenant.as_ref(), credited.candidate),
            ("t7", Some(7))
        );

        // Without the newest holder, each candidate is looked up past FEW_HOLDERS.
        let others: Vec<&str> = all.iter().copied().filter(|&t| t != "t7").collect();
        assert_eq!(
            tree.prefix_match_among("shared", &others).tenant.as_ref(),
            "t9"
        );

        // Removing the newest holder finds the next one.
        tree.remove_tenant("t7");
        assert_eq!(
            tree.prefix_match_among("shared", &all).tenant.as_ref(),
            "t9"
        );
    }

    #[test]
    fn test_exact_match_seq() {
        let tree = Tree::new();
        tree.insert("hello", "tenant1");
        tree.pretty_print();
        tree.insert("apple", "tenant2");
        tree.pretty_print();
        tree.insert("banana", "tenant3");
        tree.pretty_print();

        let (matched_text, tenant) = tree.prefix_match("hello");
        assert_eq!(matched_text, "hello");
        assert_eq!(tenant, "tenant1");

        let (matched_text, tenant) = tree.prefix_match("apple");
        assert_eq!(matched_text, "apple");
        assert_eq!(tenant, "tenant2");

        let (matched_text, tenant) = tree.prefix_match("banana");
        assert_eq!(matched_text, "banana");
        assert_eq!(tenant, "tenant3");
    }

    #[test]
    fn test_exact_match_concurrent() {
        let tree = Arc::new(Tree::new());

        // spawn 3 threads for insert
        let tree_clone = Arc::clone(&tree);

        let texts = ["hello", "apple", "banana"];
        let tenants = ["tenant1", "tenant2", "tenant3"];

        let mut handles = vec![];

        for i in 0..3 {
            let tree_clone = Arc::clone(&tree_clone);
            let text = texts[i];
            let tenant = tenants[i];

            let handle = thread::spawn(move || {
                tree_clone.insert(text, tenant);
            });

            handles.push(handle);
        }

        // wait
        for handle in handles {
            handle.join().unwrap();
        }

        // spawn 3 threads for match
        let mut handles = vec![];

        let tree_clone = Arc::clone(&tree);

        for i in 0..3 {
            let tree_clone = Arc::clone(&tree_clone);
            let text = texts[i];
            let tenant = tenants[i];

            let handle = thread::spawn(move || {
                let (matched_text, matched_tenant) = tree_clone.prefix_match(text);
                assert_eq!(matched_text, text);
                assert_eq!(matched_tenant, tenant);
            });

            handles.push(handle);
        }

        // wait
        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn test_partial_match_concurrent() {
        let tree = Arc::new(Tree::new());

        // spawn 3 threads for insert
        let tree_clone = Arc::clone(&tree);

        static TEXTS: [&str; 3] = ["apple", "apabc", "acbdeds"];

        let mut handles = vec![];

        for text in TEXTS.iter() {
            let tree_clone = Arc::clone(&tree_clone);
            let tenant = "tenant0";

            let handle = thread::spawn(move || {
                tree_clone.insert(text, tenant);
            });

            handles.push(handle);
        }

        // wait
        for handle in handles {
            handle.join().unwrap();
        }

        // spawn 3 threads for match
        let mut handles = vec![];

        let tree_clone = Arc::clone(&tree);

        for text in TEXTS.iter() {
            let tree_clone = Arc::clone(&tree_clone);
            let tenant = "tenant0";

            let handle = thread::spawn(move || {
                let (matched_text, matched_tenant) = tree_clone.prefix_match(text);
                assert_eq!(matched_text, *text);
                assert_eq!(matched_tenant, tenant);
            });

            handles.push(handle);
        }

        // wait
        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn test_group_prefix_insert_match_concurrent() {
        static PREFIXES: [&str; 4] = [
            "Clock strikes midnight, I'm still wide awake",
            "Got dreams bigger than these city lights",
            "Time waits for no one, gotta make my move",
            "Started from the bottom, that's no metaphor",
        ];
        let suffixes = [
            "Got too much to prove, ain't got time to lose",
            "History in the making, yeah, you can't erase this",
        ];
        let tree = Arc::new(Tree::new());

        let mut handles = vec![];

        for (i, prefix) in PREFIXES.iter().enumerate() {
            for suffix in suffixes.iter() {
                let tree_clone = Arc::clone(&tree);
                let text = format!("{} {}", prefix, suffix);
                let tenant = format!("tenant{}", i);

                let handle = thread::spawn(move || {
                    tree_clone.insert(&text, &tenant);
                });

                handles.push(handle);
            }
        }

        // wait
        for handle in handles {
            handle.join().unwrap();
        }

        tree.pretty_print();

        // check matching using multi threads
        let mut handles = vec![];

        for (i, prefix) in PREFIXES.iter().enumerate() {
            let tree_clone = Arc::clone(&tree);

            let handle = thread::spawn(move || {
                let (matched_text, matched_tenant) = tree_clone.prefix_match(prefix);
                let tenant = format!("tenant{}", i);
                assert_eq!(matched_text, *prefix);
                assert_eq!(matched_tenant, tenant);
            });

            handles.push(handle);
        }

        // wait
        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn test_mixed_concurrent_insert_match() {
        // ensure it does not deadlock instead of doing correctness check

        static PREFIXES: [&str; 4] = [
            "Clock strikes midnight, I'm still wide awake",
            "Got dreams bigger than these city lights",
            "Time waits for no one, gotta make my move",
            "Started from the bottom, that's no metaphor",
        ];
        let suffixes = [
            "Got too much to prove, ain't got time to lose",
            "History in the making, yeah, you can't erase this",
        ];
        let tree = Arc::new(Tree::new());

        let mut handles = vec![];

        for (i, prefix) in PREFIXES.iter().enumerate() {
            for suffix in suffixes.iter() {
                let tree_clone = Arc::clone(&tree);
                let text = format!("{} {}", prefix, suffix);
                let tenant = format!("tenant{}", i);

                let handle = thread::spawn(move || {
                    tree_clone.insert(&text, &tenant);
                });

                handles.push(handle);
            }
        }

        // check matching using multi threads
        for prefix in PREFIXES.iter() {
            let tree_clone = Arc::clone(&tree);

            let handle = thread::spawn(move || {
                let (_matched_text, _matched_tenant) = tree_clone.prefix_match(prefix);
            });

            handles.push(handle);
        }

        // wait
        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn test_utf8_split_seq() {
        // The string should be indexed and split by a utf-8 value basis instead of byte basis
        // use .chars() to get the iterator of the utf-8 value
        let tree = Arc::new(Tree::new());

        static TEST_PAIRS: [(&str, &str); 3] = [
            ("你好嗎", "tenant1"),
            ("你好喔", "tenant2"),
            ("你心情好嗎", "tenant3"),
        ];

        // Insert sequentially
        for (text, tenant) in TEST_PAIRS.iter() {
            tree.insert(text, tenant);
        }

        tree.pretty_print();

        for (text, tenant) in TEST_PAIRS.iter() {
            let (matched_text, matched_tenant) = tree.prefix_match(text);
            assert_eq!(matched_text, *text);
            assert_eq!(matched_tenant, *tenant);
        }
    }

    #[test]
    fn test_utf8_split_concurrent() {
        let tree = Arc::new(Tree::new());

        static TEST_PAIRS: [(&str, &str); 3] = [
            ("你好嗎", "tenant1"),
            ("你好喔", "tenant2"),
            ("你心情好嗎", "tenant3"),
        ];

        // Create multiple threads for insertion
        let mut handles = vec![];

        for (text, tenant) in TEST_PAIRS.iter() {
            let tree_clone = Arc::clone(&tree);

            let handle = thread::spawn(move || {
                tree_clone.insert(text, tenant);
            });

            handles.push(handle);
        }

        // Wait for all insertions to complete
        for handle in handles {
            handle.join().unwrap();
        }

        tree.pretty_print();

        // Create multiple threads for matching
        let mut handles = vec![];

        for (text, tenant) in TEST_PAIRS.iter() {
            let tree_clone = Arc::clone(&tree);

            let handle = thread::spawn(move || {
                let (matched_text, matched_tenant) = tree_clone.prefix_match(text);
                assert_eq!(matched_text, *text);
                assert_eq!(matched_tenant, *tenant);
            });

            handles.push(handle);
        }

        // Wait for all matches to complete
        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn test_simple_eviction() {
        let tree = Tree::new();
        let max_size = 5;

        // Insert strings for both tenants
        tree.insert("hello", "tenant1"); // size 5

        tree.insert("hello", "tenant2"); // size 5
        thread::sleep(Duration::from_millis(10));
        tree.insert("world", "tenant2"); // size 5, total for tenant2 = 10

        tree.pretty_print();

        let sizes_before = tree.get_used_size_per_tenant();
        assert_eq!(sizes_before.get("tenant1").unwrap(), &5); // "hello" = 5
        assert_eq!(sizes_before.get("tenant2").unwrap(), &10); // "hello" + "world" = 10

        // Evict - should remove "hello" from tenant2 as it's the oldest
        tree.evict_tenant_by_size(max_size);

        tree.pretty_print();

        let sizes_after = tree.get_used_size_per_tenant();
        assert_eq!(sizes_after.get("tenant1").unwrap(), &5); // Should be unchanged
        assert_eq!(sizes_after.get("tenant2").unwrap(), &5); // Only "world" remains

        let (matched, tenant) = tree.prefix_match("world");
        assert_eq!(matched, "world");
        assert_eq!(tenant, "tenant2");
    }

    #[test]
    fn test_advanced_eviction() {
        let tree = Tree::new();

        // Set limits for each tenant
        let max_size: usize = 100;

        // Define prefixes
        let prefixes = ["aqwefcisdf", "iajsdfkmade", "kjnzxcvewqe", "iejksduqasd"];

        // Insert strings with shared prefixes
        for _i in 0..100 {
            for (j, prefix) in prefixes.iter().enumerate() {
                let random_suffix = random_string(10);
                let text = format!("{}{}", prefix, random_suffix);
                let tenant = format!("tenant{}", j + 1);
                tree.insert(&text, &tenant);
            }
        }

        // Perform eviction
        tree.evict_tenant_by_size(max_size);

        // Check sizes after eviction
        let sizes_after = tree.get_used_size_per_tenant();
        for (tenant, &size) in sizes_after.iter() {
            assert!(
                size <= max_size,
                "Tenant {} exceeds size limit. Current size: {}, Limit: {}",
                tenant,
                size,
                max_size
            );
        }
    }

    #[test]
    fn test_concurrent_operations_with_eviction() {
        // Ensure eviction works fine with concurrent insert and match operations for a given period

        let tree = Arc::new(Tree::new());
        let mut handles = vec![];
        let test_duration = Duration::from_secs(10);
        let start_time = Instant::now();
        let max_size = 100; // Single max size for all tenants

        // Spawn eviction thread
        {
            let tree = Arc::clone(&tree);
            let handle = thread::spawn(move || {
                while start_time.elapsed() < test_duration {
                    // Run eviction
                    tree.evict_tenant_by_size(max_size);

                    // Sleep for 5 seconds
                    thread::sleep(Duration::from_secs(5));
                }
            });
            handles.push(handle);
        }

        // Spawn 4 worker threads
        for thread_id in 0..4 {
            let tree = Arc::clone(&tree);
            let handle = thread::spawn(move || {
                let mut rng = rand::rng();
                let tenant = format!("tenant{}", thread_id + 1);
                let prefix = format!("prefix{}", thread_id);

                while start_time.elapsed() < test_duration {
                    // Random decision: match or insert (70% match, 30% insert)
                    if rng.random_bool(0.7) {
                        // Perform match operation
                        let random_len = rng.random_range(3..10);
                        let search_str = format!("{}{}", prefix, random_string(random_len));
                        let (_matched, _) = tree.prefix_match(&search_str);
                    } else {
                        // Perform insert operation
                        let random_len = rng.random_range(5..15);
                        let insert_str = format!("{}{}", prefix, random_string(random_len));
                        tree.insert(&insert_str, &tenant);
                        // println!("Thread {} inserted: {}", thread_id, insert_str);
                    }

                    // Small random sleep to vary timing
                    thread::sleep(Duration::from_millis(rng.random_range(10..100)));
                }
            });
            handles.push(handle);
        }

        // Wait for all threads to complete
        for handle in handles {
            handle.join().unwrap();
        }

        // final eviction
        tree.evict_tenant_by_size(max_size);

        // Final size check
        let final_sizes = tree.get_used_size_per_tenant();
        println!("Final sizes after test completion: {:?}", final_sizes);

        for (_, &size) in final_sizes.iter() {
            assert!(
                size <= max_size,
                "Tenant exceeds size limit. Final size: {}, Limit: {}",
                size,
                max_size
            );
        }
    }

    #[test]
    fn test_leaf_of() {
        let tree = Tree::new();

        // Helper to convert leaves to strings for easier assertion
        let leaves_as_strings =
            |leaves: &[TenantId]| -> Vec<String> { leaves.iter().map(|t| t.to_string()).collect() };

        // Single node
        tree.insert("hello", "tenant1");
        let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
        assert_eq!(leaves_as_strings(&leaves), vec!["tenant1"]);

        // Node with multiple tenants
        tree.insert("hello", "tenant2");
        let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
        let leaves_str = leaves_as_strings(&leaves);
        assert_eq!(leaves_str.len(), 2);
        assert!(leaves_str.contains(&"tenant1".to_string()));
        assert!(leaves_str.contains(&"tenant2".to_string()));

        // Non-leaf node
        tree.insert("hi", "tenant1");
        let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
        assert!(leaves.is_empty());
    }

    #[test]
    fn test_get_used_size_per_tenant() {
        let tree = Tree::new();

        // Single tenant
        tree.insert("hello", "tenant1");
        tree.insert("world", "tenant1");
        let sizes = tree.get_used_size_per_tenant();

        tree.pretty_print();
        println!("{:?}", sizes);
        assert_eq!(sizes.get("tenant1").unwrap(), &10); // "hello" + "world"

        // Multiple tenants sharing nodes
        tree.insert("hello", "tenant2");
        tree.insert("help", "tenant2");
        let sizes = tree.get_used_size_per_tenant();

        tree.pretty_print();
        println!("{:?}", sizes);
        assert_eq!(sizes.get("tenant1").unwrap(), &10);
        assert_eq!(sizes.get("tenant2").unwrap(), &6); // "hello" + "p"

        // UTF-8 characters
        tree.insert("你好", "tenant3");
        let sizes = tree.get_used_size_per_tenant();
        tree.pretty_print();
        println!("{:?}", sizes);
        assert_eq!(sizes.get("tenant3").unwrap(), &2); // 2 Chinese characters

        tree.pretty_print();
    }

    #[test]
    fn test_prefix_match_tenant() {
        let tree = Tree::new();

        // Insert overlapping prefixes for different tenants
        tree.insert("hello", "tenant1"); // tenant1: hello
        tree.insert("hello", "tenant2"); // tenant2: hello
        tree.insert("hello world", "tenant2"); // tenant2: hello -> world
        tree.insert("help", "tenant1"); // tenant1: hel -> p
        tree.insert("helicopter", "tenant2"); // tenant2: hel -> icopter

        assert_eq!(tree.prefix_match_tenant("hello", "tenant1"), "hello"); // Full match for tenant1
        assert_eq!(tree.prefix_match_tenant("help", "tenant1"), "help"); // Exclusive to tenant1
        assert_eq!(tree.prefix_match_tenant("hel", "tenant1"), "hel"); // Shared prefix
        assert_eq!(tree.prefix_match_tenant("hello world", "tenant1"), "hello"); // Should stop at tenant1's boundary
        assert_eq!(tree.prefix_match_tenant("helicopter", "tenant1"), "hel"); // Should stop at tenant1's boundary

        assert_eq!(tree.prefix_match_tenant("hello", "tenant2"), "hello"); // Full match for tenant2
        assert_eq!(
            tree.prefix_match_tenant("hello world", "tenant2"),
            "hello world"
        ); // Exclusive to tenant2
        assert_eq!(
            tree.prefix_match_tenant("helicopter", "tenant2"),
            "helicopter"
        ); // Exclusive to tenant2
        assert_eq!(tree.prefix_match_tenant("hel", "tenant2"), "hel"); // Shared prefix
        assert_eq!(tree.prefix_match_tenant("help", "tenant2"), "hel"); // Should stop at tenant2's boundary

        assert_eq!(tree.prefix_match_tenant("hello", "tenant3"), ""); // Non-existent tenant
        assert_eq!(tree.prefix_match_tenant("help", "tenant3"), ""); // Non-existent tenant
    }

    #[test]
    fn test_simple_tenant_eviction() {
        let tree = Tree::new();

        // Insert data for multiple tenants
        tree.insert("hello", "tenant1");
        tree.insert("world", "tenant1");
        tree.insert("hello", "tenant2");
        tree.insert("help", "tenant2");

        let initial_sizes = tree.get_used_size_per_tenant();
        assert_eq!(initial_sizes.get("tenant1").unwrap(), &10); // "hello" + "world"
        assert_eq!(initial_sizes.get("tenant2").unwrap(), &6); // "hello" + "p"

        // Evict tenant1
        tree.remove_tenant("tenant1");

        let final_sizes = tree.get_used_size_per_tenant();
        assert!(
            !final_sizes.contains_key("tenant1"),
            "tenant1 should be completely removed"
        );
        assert_eq!(
            final_sizes.get("tenant2").unwrap(),
            &6,
            "tenant2 should be unaffected"
        );

        assert_eq!(tree.prefix_match_tenant("hello", "tenant1"), "");
        assert_eq!(tree.prefix_match_tenant("world", "tenant1"), "");

        assert_eq!(tree.prefix_match_tenant("hello", "tenant2"), "hello");
        assert_eq!(tree.prefix_match_tenant("help", "tenant2"), "help");
    }

    #[test]
    fn test_complex_tenant_eviction() {
        let tree = Tree::new();

        // Create a more complex tree structure with shared prefixes
        tree.insert("apple", "tenant1");
        tree.insert("application", "tenant1");
        tree.insert("apple", "tenant2");
        tree.insert("appetite", "tenant2");
        tree.insert("banana", "tenant1");
        tree.insert("banana", "tenant2");
        tree.insert("ball", "tenant2");

        let initial_sizes = tree.get_used_size_per_tenant();
        println!("Initial sizes: {:?}", initial_sizes);
        tree.pretty_print();

        // Evict tenant1
        tree.remove_tenant("tenant1");

        let final_sizes = tree.get_used_size_per_tenant();
        println!("Final sizes: {:?}", final_sizes);
        tree.pretty_print();

        assert!(
            !final_sizes.contains_key("tenant1"),
            "tenant1 should be completely removed"
        );

        assert_eq!(tree.prefix_match_tenant("apple", "tenant1"), "");
        assert_eq!(tree.prefix_match_tenant("application", "tenant1"), "");
        assert_eq!(tree.prefix_match_tenant("banana", "tenant1"), "");

        assert_eq!(tree.prefix_match_tenant("apple", "tenant2"), "apple");
        assert_eq!(tree.prefix_match_tenant("appetite", "tenant2"), "appetite");
        assert_eq!(tree.prefix_match_tenant("banana", "tenant2"), "banana");
        assert_eq!(tree.prefix_match_tenant("ball", "tenant2"), "ball");

        let tenant2_size = final_sizes.get("tenant2").unwrap();
        assert_eq!(tenant2_size, &(5 + 5 + 6 + 2)); // "apple" + "etite" + "banana" + "ll"
    }

    // ==================== Edge Case Tests ====================

    #[test]
    fn test_empty_string_input() {
        let tree = Tree::new();

        // Insert empty string, twice so its timestamp is above 0 even from the first epoch
        tree.insert("", "tenant1");
        tree.insert("", "tenant1");

        // Match empty string
        let (matched, tenant) = tree.prefix_match("");
        assert_eq!(matched, "");
        assert_eq!(tenant, "tenant1");

        // Insert non-empty, then match empty
        tree.insert("hello", "tenant2");
        let (matched, tenant) = tree.prefix_match("");
        assert_eq!(matched, "");
        assert_eq!(tenant, "tenant1");
    }

    #[test]
    fn test_single_character_operations() {
        let tree = Tree::new();

        // Insert single characters
        tree.insert("a", "tenant1");
        tree.insert("b", "tenant2");
        tree.insert("c", "tenant1");

        let (matched, tenant) = tree.prefix_match("a");
        assert_eq!(matched, "a");
        assert_eq!(tenant, "tenant1");

        let (matched, tenant) = tree.prefix_match("b");
        assert_eq!(matched, "b");
        assert_eq!(tenant, "tenant2");

        // Match with longer string starting with single char
        let (matched, tenant) = tree.prefix_match("abc");
        assert_eq!(matched, "a");
        assert_eq!(tenant, "tenant1");
    }

    #[test]
    fn test_prefix_is_subset_of_existing() {
        let tree = Tree::new();

        // Insert longer string first
        tree.insert("application", "tenant1");

        // Now insert prefix of existing
        tree.insert("app", "tenant2");

        // Match the prefix - both tenants own "app" node
        let (matched, tenant) = tree.prefix_match("app");
        assert_eq!(matched, "app");
        assert!(tenant == "tenant1" || tenant == "tenant2");

        // Match longer string
        let (matched, tenant) = tree.prefix_match("application");
        assert_eq!(matched, "application");
        assert_eq!(tenant, "tenant1");

        // Match "apple" - matches "app" + "l" from the child node = "appl"
        // Then 'e' doesn't match 'i' in the remaining suffix, so stops at 4 chars
        let (matched, _tenant) = tree.prefix_match("apple");
        assert_eq!(matched, "appl");
    }

    #[test]
    fn test_existing_is_prefix_of_new() {
        let tree = Tree::new();

        // Insert shorter string first
        tree.insert("app", "tenant1");

        // Now insert longer string with same prefix
        tree.insert("application", "tenant2");

        let (matched, tenant) = tree.prefix_match("app");
        assert_eq!(matched, "app");
        assert!(tenant == "tenant1" || tenant == "tenant2");

        let (matched, tenant) = tree.prefix_match("application");
        assert_eq!(matched, "application");
        assert_eq!(tenant, "tenant2");

        // "applesauce" matches "app" + "l" from the child node = "appl"
        // Then 'e' in "esauce" doesn't match 'i' in the suffix, so matching stops
        let (matched, _tenant) = tree.prefix_match("applesauce");
        assert_eq!(matched, "appl");
    }

    // ==================== prefix_match_with_counts Tests ====================

    #[test]
    fn test_prefix_match_with_counts_accuracy() {
        let tree = Tree::new();

        tree.insert("hello world", "tenant1");

        // Exact match
        let result = tree.prefix_match_with_counts("hello world");
        assert_eq!(result.matched_char_count, 11);
        assert_eq!(result.input_char_count, 11);
        assert_eq!(&*result.tenant, "tenant1");

        // Partial match
        let result = tree.prefix_match_with_counts("hello");
        assert_eq!(result.matched_char_count, 5);
        assert_eq!(result.input_char_count, 5);

        // Extended match
        let result = tree.prefix_match_with_counts("hello world and more");
        assert_eq!(result.matched_char_count, 11);
        assert_eq!(result.input_char_count, 20);

        // No match
        let result = tree.prefix_match_with_counts("goodbye");
        assert_eq!(result.matched_char_count, 0);
        assert_eq!(result.input_char_count, 7);
    }

    #[test]
    fn test_prefix_match_with_counts_utf8() {
        let tree = Tree::new();

        // UTF-8 string: 5 characters, more bytes
        tree.insert("你好世界呀", "tenant1");

        let result = tree.prefix_match_with_counts("你好世界呀");
        assert_eq!(result.matched_char_count, 5);
        assert_eq!(result.input_char_count, 5);

        let result = tree.prefix_match_with_counts("你好");
        assert_eq!(result.matched_char_count, 2);
        assert_eq!(result.input_char_count, 2);

        // Mixed ASCII and UTF-8
        tree.insert("hello你好", "tenant2");
        let result = tree.prefix_match_with_counts("hello你好世界");
        assert_eq!(result.matched_char_count, 7); // "hello你好" = 7 chars
        assert_eq!(result.input_char_count, 9); // "hello你好世界" = 9 chars
    }

    // ==================== Node Splitting Edge Cases ====================

    #[test]
    fn test_split_at_first_character() {
        let tree = Tree::new();

        // Insert "abc"
        tree.insert("abc", "tenant1");

        // Insert "aXX" - should split at first char
        tree.insert("aXX", "tenant2");

        let (matched, tenant) = tree.prefix_match("abc");
        assert_eq!(matched, "abc");
        assert_eq!(tenant, "tenant1");

        let (matched, tenant) = tree.prefix_match("aXX");
        assert_eq!(matched, "aXX");
        assert_eq!(tenant, "tenant2");

        let (matched, _) = tree.prefix_match("a");
        assert_eq!(matched, "a");
    }

    #[test]
    fn test_split_at_last_character() {
        let tree = Tree::new();

        // Insert "abcd"
        tree.insert("abcd", "tenant1");

        // Insert "abcX" - should split at last char of shared prefix
        tree.insert("abcX", "tenant2");

        let (matched, tenant) = tree.prefix_match("abcd");
        assert_eq!(matched, "abcd");
        assert_eq!(tenant, "tenant1");

        let (matched, tenant) = tree.prefix_match("abcX");
        assert_eq!(matched, "abcX");
        assert_eq!(tenant, "tenant2");

        let (matched, _) = tree.prefix_match("abc");
        assert_eq!(matched, "abc");
    }

    #[test]
    fn test_multiple_splits_same_path() {
        let tree = Tree::new();

        // Create a chain of splits
        tree.insert("abcdefgh", "tenant1");
        tree.insert("abcdef", "tenant2");
        tree.insert("abcd", "tenant3");
        tree.insert("ab", "tenant4");

        // Verify all paths work
        assert_eq!(tree.prefix_match("abcdefgh").0, "abcdefgh");
        assert_eq!(tree.prefix_match("abcdef").0, "abcdef");
        assert_eq!(tree.prefix_match("abcd").0, "abcd");
        assert_eq!(tree.prefix_match("ab").0, "ab");
        assert_eq!(tree.prefix_match("a").0, "a");
    }

    // ==================== High Contention Stress Tests ====================

    #[test]
    fn test_high_contention_same_prefix() {
        let tree = Arc::new(Tree::new());
        let num_threads = 16;
        let ops_per_thread = 100;
        let mut handles = vec![];

        // All threads operate on strings with same prefix
        for thread_id in 0..num_threads {
            let tree = Arc::clone(&tree);
            let handle = thread::spawn(move || {
                let tenant = format!("tenant{}", thread_id);
                for i in 0..ops_per_thread {
                    let text = format!("shared_prefix_{}", i);
                    tree.insert(&text, &tenant);

                    // Immediately try to match
                    let (matched, _) = tree.prefix_match(&text);
                    assert!(
                        matched.starts_with("shared_prefix_"),
                        "Match should start with shared_prefix_"
                    );
                }
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().expect("Thread panicked");
        }

        // Verify tree is still consistent
        let sizes = tree.get_used_size_per_tenant();
        assert!(!sizes.is_empty(), "Tree should have entries");
    }

    #[test]
    fn test_rapid_insert_remove_cycles() {
        let tree = Arc::new(Tree::new());
        let num_cycles = 50;

        for cycle in 0..num_cycles {
            let tenant = format!("tenant{}", cycle % 5);

            // Insert several entries
            for i in 0..10 {
                let text = format!("cycle{}entry{}", cycle, i);
                tree.insert(&text, &tenant);
            }

            // Remove the tenant
            tree.remove_tenant(&tenant);

            // Verify tenant is gone
            let sizes = tree.get_used_size_per_tenant();
            assert!(
                !sizes.contains_key(&tenant),
                "Tenant {} should be removed after cycle {}",
                tenant,
                cycle
            );
        }
    }

    // ==================== ASCII/UTF-8 Consistency Tests ====================

    #[test]
    fn test_ascii_utf8_consistency() {
        let tree = Tree::new();

        // Insert ASCII
        tree.insert("hello", "tenant1");

        // Insert UTF-8 with same logical prefix (none)
        tree.insert("你好", "tenant2");

        // Insert mixed
        tree.insert("hello你好", "tenant3");

        // All should be retrievable
        assert_eq!(tree.prefix_match("hello").0, "hello");
        assert_eq!(tree.prefix_match("你好").0, "你好");
        assert_eq!(tree.prefix_match("hello你好").0, "hello你好");

        // Counts should be correct
        let result = tree.prefix_match_with_counts("hello");
        assert_eq!(result.matched_char_count, 5);
        assert_eq!(result.input_char_count, 5);

        let result = tree.prefix_match_with_counts("你好");
        assert_eq!(result.matched_char_count, 2);
        assert_eq!(result.input_char_count, 2);

        let result = tree.prefix_match_with_counts("hello你好");
        assert_eq!(result.matched_char_count, 7);
        assert_eq!(result.input_char_count, 7);
    }

    #[test]
    fn test_emoji_handling() {
        let tree = Tree::new();

        // Emoji are multi-byte UTF-8. Twice, so the timestamp is above 0 even from the
        // first epoch.
        tree.insert("hello 👋", "tenant1");
        tree.insert("hello 👋", "tenant1");
        tree.insert("hello 👋🌍", "tenant2");

        let (matched, tenant) = tree.prefix_match("hello 👋");
        assert_eq!(matched, "hello 👋");
        assert_eq!(tenant, "tenant1");

        let (matched, tenant) = tree.prefix_match("hello 👋🌍");
        assert_eq!(matched, "hello 👋🌍");
        assert_eq!(tenant, "tenant2");

        // Verify char count (not byte count)
        let result = tree.prefix_match_with_counts("hello 👋");
        assert_eq!(result.matched_char_count, 7);
        assert_eq!(result.input_char_count, 7); // h-e-l-l-o-space-emoji
    }

    // ==================== Eviction Edge Cases ====================

    #[test]
    fn test_eviction_empty_tree() {
        let tree = Tree::new();

        // Should not panic on empty tree
        tree.evict_tenant_by_size(100);

        let sizes = tree.get_used_size_per_tenant();
        assert!(sizes.is_empty());
    }

    #[test]
    fn test_eviction_zero_max_size() {
        let tree = Tree::new();

        tree.insert("hello", "tenant1");
        tree.insert("world", "tenant1");

        // Evict with max_size = 0 should remove everything
        tree.evict_tenant_by_size(0);

        let sizes = tree.get_used_size_per_tenant();
        assert!(
            sizes.is_empty() || sizes.values().all(|&v| v == 0),
            "All tenants should be evicted or have zero size"
        );
    }

    #[test]
    fn test_eviction_single_tenant_all_entries() {
        let tree = Tree::new();

        // Insert many entries for single tenant
        for i in 0..100 {
            let text = format!("entry{:03}", i);
            tree.insert(&text, "tenant1");
        }

        let initial_size = *tree.get_used_size_per_tenant().get("tenant1").unwrap();
        assert!(initial_size > 50, "Should have significant size");

        // Evict to small size
        tree.evict_tenant_by_size(50);

        let final_size = *tree.get_used_size_per_tenant().get("tenant1").unwrap_or(&0);
        assert!(
            final_size <= 50,
            "Size {} should be <= 50 after eviction",
            final_size
        );
    }

    // ==================== Shared Path Tests ====================

    #[test]
    fn test_match_after_another_tenant_inserts_the_same_path() {
        let tree = Tree::new();

        // Insert for tenant1
        tree.insert("hello", "tenant1");

        // First match should return tenant1
        let (_, tenant) = tree.prefix_match("hello");
        assert_eq!(tenant, "tenant1");

        // Insert for tenant2 on same path
        tree.insert("hello", "tenant2");

        // Match again
        let (matched, _) = tree.prefix_match("hello");
        assert_eq!(matched, "hello");
    }

    #[test]
    fn test_match_after_a_tenant_is_removed() {
        let tree = Tree::new();

        tree.insert("hello", "tenant1");
        tree.insert("hello", "tenant2");

        // Remove tenant1
        tree.remove_tenant("tenant1");

        // Should still work with tenant2
        let (matched, tenant) = tree.prefix_match("hello");
        assert_eq!(matched, "hello");
        assert_eq!(tenant, "tenant2");
    }

    // ==================== Consistency Verification Tests ====================

    #[test]
    fn test_char_count_consistency_after_operations() {
        let tree = Tree::new();

        // Helper to verify consistency
        let verify_consistency = |tree: &Tree| {
            let maintained = get_maintained_counts(tree);
            let computed = tree.get_used_size_per_tenant();
            assert_eq!(
                maintained, computed,
                "Maintained counts should match computed counts"
            );
        };

        // Insert phase
        for i in 0..50 {
            tree.insert(&format!("prefix{}", i), "tenant1");
            tree.insert(&format!("other{}", i), "tenant2");
        }
        verify_consistency(&tree);

        // Overlapping inserts
        for i in 0..25 {
            tree.insert(&format!("prefix{}", i), "tenant2");
        }
        verify_consistency(&tree);

        // Eviction
        tree.evict_tenant_by_size(100);
        verify_consistency(&tree);

        // Tenant removal
        tree.remove_tenant("tenant1");
        verify_consistency(&tree);
    }

    #[test]
    fn test_tree_structure_integrity_after_stress() {
        let tree = Arc::new(Tree::new());
        let num_threads = 8;
        let mut handles = vec![];

        for thread_id in 0..num_threads {
            let tree = Arc::clone(&tree);
            let handle = thread::spawn(move || {
                let mut rng = rand::rng();
                let tenant = format!("tenant{}", thread_id);

                for _ in 0..200 {
                    let op: u8 = rng.random_range(0..10);
                    let key = format!("key{}", rng.random_range(0..50));

                    match op {
                        0..=6 => {
                            // Insert (70%)
                            tree.insert(&key, &tenant);
                        }
                        7..=8 => {
                            // Match (20%)
                            let _ = tree.prefix_match(&key);
                        }
                        _ => {
                            // Match with counts (10%)
                            let _ = tree.prefix_match_with_counts(&key);
                        }
                    }
                }
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().expect("Thread panicked during stress test");
        }

        // Verify tree is still functional
        let sizes = tree.get_used_size_per_tenant();
        for (tenant, size) in sizes.iter() {
            assert!(*size > 0, "Tenant {} should have positive size", tenant);
        }

        // Verify char count consistency
        let maintained = get_maintained_counts(&tree);
        let computed = tree.get_used_size_per_tenant();
        assert_eq!(
            maintained, computed,
            "Counts should be consistent after stress test"
        );
    }

    // ==================== Boundary Condition Tests ====================

    #[test]
    fn test_very_long_strings() {
        let tree = Tree::new();

        // Create a very long string (10KB)
        let long_string: String = (0..10000)
            .map(|i| ((i % 26) as u8 + b'a') as char)
            .collect();

        tree.insert(&long_string, "tenant1");

        let (matched, tenant) = tree.prefix_match(&long_string);
        assert_eq!(matched.len(), long_string.len());
        assert_eq!(tenant, "tenant1");

        // Partial match of long string
        let partial = &long_string[..5000];
        let (matched, _) = tree.prefix_match(partial);
        assert_eq!(matched, partial);
    }

    #[test]
    fn test_many_tenants_same_path() {
        let tree = Tree::new();

        // 100 tenants all insert same string
        for i in 0..100 {
            tree.insert("shared_path", &format!("tenant{}", i));
        }

        // Match should return one of them
        let (matched, _) = tree.prefix_match("shared_path");
        assert_eq!(matched, "shared_path");

        // Verify all tenants are tracked
        let sizes = tree.get_used_size_per_tenant();
        assert_eq!(sizes.len(), 100, "Should have 100 tenants");
    }

    /// Has this thread's detach of a node run `hook` each time it is about to lock a
    /// parent's children.
    fn on_this_threads_detach(hook: impl Fn() + 'static) {
        BEFORE_A_DETACH_LOCKS_CHILDREN.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs `empty`, which takes the last tenant off the only node ("hello") and so
    /// detaches it, while the test holds the root's children; says whether the node's
    /// text could be written while `empty` waited for them.
    ///
    /// The test's hold is a read of the root's children: `empty` walks them freely and
    /// stops where it removes the node. `insert` holds them there while it splits a node,
    /// and writes that node's text.
    fn text_writable_while_detaching(empty: impl FnOnce(&Tree) + Send + 'static) -> bool {
        let tree = Arc::new(Tree::new());
        tree.insert("hello", "tenant1");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());

        let held = tree.root.children.get(&'h').unwrap();
        let (at_children, reached) = std::sync::mpsc::channel();
        let emptier = thread::spawn({
            let tree = Arc::clone(&tree);
            move || {
                on_this_threads_detach(move || {
                    let _ = at_children.send(());
                });
                empty(&tree)
            }
        });
        // `empty` says when it has read where the node is and goes for the root's
        // children, which it cannot have while the test holds them.
        let reached = reached.recv_timeout(Duration::from_secs(30)).is_ok();
        let writable = node.text.try_write().is_ok();

        drop(held);
        emptier.join().unwrap();
        assert!(
            tree.root.children.is_empty(),
            "the emptied node is still in the tree"
        );
        assert!(
            reached,
            "the node's detach never went for the root's children"
        );
        writable
    }

    #[test]
    fn test_eviction_holds_no_text_while_it_waits_for_the_parents_children() {
        assert!(
            text_writable_while_detaching(|tree| tree.evict_tenant_by_size(0)),
            "the eviction held the node's text: an insert that splits the node deadlocks with it"
        );
    }

    #[test]
    fn test_tenant_removal_holds_no_text_while_it_waits_for_the_parents_children() {
        assert!(
            text_writable_while_detaching(|tree| tree.remove_tenant("tenant1")),
            "the removal held the node's text: an insert that splits the node deadlocks with it"
        );
    }

    #[test]
    fn test_detaching_a_split_node_leaves_the_other_children_of_its_old_parent() {
        let tree = Tree::new();
        tree.insert("hello", "tenant1");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        // An eviction reads where the node is, under 'h' of the root ...
        let place = Tree::place_of(&node);
        // ... and an insert splits the node before the eviction takes it out: it is now
        // "lo" under "hel", and 'l' names another child of the root.
        tree.insert("help", "tenant2");
        tree.insert("lamp", "tenant3");
        node.forget("tenant1");

        Tree::detach_emptied_from(&node, place);

        assert_eq!(tree.prefix_match_tenant("lamp", "tenant3"), "lamp");
        assert_eq!(tree.prefix_match_tenant("help", "tenant2"), "help");
        // The node is taken out where the split put it: left there without a tenant, it
        // would keep "hel", and so the root's child, in the tree for good.
        let hel = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        assert!(
            hel.children.get(&'l').is_none(),
            "the split node is still below the node the split made"
        );
        assert_eq!(hel.children.len(), 1);
        tree.evict_tenant_by_size(0);
        assert!(
            tree.root.children.is_empty(),
            "a node no tenant holds is left in the tree"
        );
    }

    #[test]
    fn test_detaching_leaves_an_empty_node_that_took_the_nodes_place() {
        let tree = Tree::new();
        tree.insert("hello", "tenant1");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        // An eviction reads where the node is, under 'h' of the root, and another removal
        // takes the node out first.
        let place = Tree::place_of(&node);
        node.forget("tenant1");
        Tree::detach_emptied(&node);
        // The root's child under 'h' is then a new node, which is empty too, as a node a
        // third removal has emptied and is about to take out itself: only its identity
        // tells it from the node the eviction came for.
        tree.insert("hxyz", "tenant2");
        let other = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        other.forget("tenant2");

        Tree::detach_emptied_from(&node, place);

        assert!(
            tree.root
                .children
                .get(&'h')
                .is_some_and(|entry| Arc::ptr_eq(entry.value(), &other)),
            "a node that took the detached node's place was removed"
        );
    }

    #[test]
    fn test_detaching_leaves_a_node_an_insert_took_again() {
        let tree = Tree::new();
        tree.insert("hello", "tenant1");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        let place = Tree::place_of(&node);
        // An eviction empties the node, and an insert takes it again before it is out.
        node.forget("tenant1");
        tree.insert("hello", "tenant2");

        Tree::detach_emptied_from(&node, place);

        assert_eq!(tree.prefix_match_tenant("hello", "tenant2"), "hello");
    }

    #[test]
    fn test_detaching_takes_out_a_parent_that_lost_its_last_tenant_meanwhile() {
        let tree = Tree::new();
        tree.insert("hello", "tenant1");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        // An eviction takes the last tenant off the node and reads where it is ...
        node.forget("tenant1");
        let place = Tree::place_of(&node);
        // ... an insert splits the node, now "lo" under "hel", which only tenant2 holds ...
        tree.insert("help", "tenant2");
        // ... and tenant2 is removed before the eviction takes the node out: "hel" has no
        // tenant left, and stays for the child it still has.
        tree.remove_tenant("tenant2");
        assert_eq!(tree.root.children.len(), 1);

        Tree::detach_emptied_from(&node, place);

        // No tenant holds "hel", so no later eviction would find it.
        assert!(
            tree.root.children.is_empty(),
            "the parent the detach left empty is still in the tree"
        );
    }

    #[test]
    fn test_detaching_takes_out_every_node_above_that_it_leaves_empty() {
        let tree = Tree::new();
        tree.insert("a", "tenant1");
        tree.insert("ab", "tenant1");
        tree.insert("abc", "tenant1");
        tree.insert("x", "tenant2");
        let a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        let b = Arc::clone(a.children.get(&'b').unwrap().value());
        let c = Arc::clone(b.children.get(&'c').unwrap().value());
        // "a" and "b" lost their tenant while each still had its child.
        for node in [&a, &b, &c] {
            node.forget("tenant1");
        }

        Tree::detach_emptied(&c);

        assert!(tree.root.children.get(&'a').is_none(), "\"a\" is left");
        // The root is where this stops: other children stay.
        assert_eq!(tree.prefix_match_tenant("x", "tenant2"), "x");
    }

    #[test]
    fn test_detaching_leaves_a_parent_a_tenant_holds() {
        let tree = Tree::new();
        tree.insert("hel", "tenant2");
        tree.insert("hello", "tenant1");
        let hel = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        let node = Arc::clone(hel.children.get(&'l').unwrap().value());
        node.forget("tenant1");
        hel.forget("tenant1");

        Tree::detach_emptied(&node);

        // "hel" has no child left, but tenant2 holds it.
        assert!(hel.children.is_empty());
        assert_eq!(tree.prefix_match_tenant("hel", "tenant2"), "hel");
    }

    #[test]
    fn test_detaching_follows_a_parent_that_is_split_before_it_is_taken_out() {
        let tree = Arc::new(Tree::new());
        tree.insert("hel", "tenant1");
        tree.insert("hello", "tenant1");
        let hel = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        let node = Arc::clone(hel.children.get(&'l').unwrap().value());
        node.forget("tenant1");
        hel.forget("tenant1");

        // The detach goes for a parent's children twice: for those of "hel", to take the
        // node out, and for the root's, to take out "hel". Before the second, an insert
        // splits "hel" into "he", which tenant2 holds, and "l".
        let calls = std::cell::Cell::new(0);
        on_this_threads_detach({
            let tree = Arc::clone(&tree);
            move || {
                calls.set(calls.get() + 1);
                if calls.get() == 2 {
                    tree.insert("he", "tenant2");
                }
            }
        });
        Tree::detach_emptied(&node);
        on_this_threads_detach(|| ());

        let he = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        assert_eq!(he.text.read().unwrap().as_str(), "he");
        assert!(
            he.children.is_empty(),
            "the split parent is still below the node the split made"
        );
        assert_eq!(tree.prefix_match_tenant("he", "tenant2"), "he");
    }

    #[test]
    fn test_a_split_node_is_never_seen_with_its_new_text_below_its_old_parent() {
        let tree = Arc::new(Tree::new());
        tree.insert("hello", "tenant1");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());

        // The node's parent is held, as the root: a split of the node stops where it
        // writes the parent. It must hold the node's text there, or the text it has
        // written, "lo", is read below the root.
        let parent = node.parent.read().unwrap();
        let splitter = thread::spawn({
            let tree = Arc::clone(&tree);
            move || tree.insert("help", "tenant2")
        });

        // Until the split takes the text it reads as "hello"; from then on it must not
        // be readable. A text that was only busy for a moment is read on a later try.
        let text_of = || {
            node.text
                .try_read()
                .ok()
                .map(|text| text.as_str().to_string())
        };
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut seen = text_of();
        while seen.as_deref() == Some("hello") && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
            seen = text_of();
        }
        let started = seen.as_deref() != Some("hello");
        let deadline = Instant::now() + Duration::from_millis(300);
        while seen.is_none() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
            seen = text_of();
        }

        drop(parent);
        splitter.join().unwrap();
        assert!(started, "the split never reached the node's text");
        assert_eq!(
            seen, None,
            "the node's new text was read while its parent was still the root"
        );
        let (parent, first_char) = Tree::place_of(&node).unwrap();
        assert!(!Arc::ptr_eq(&parent, &tree.root));
        assert_eq!(first_char, 'l');
    }

    #[test]
    fn test_inserts_that_split_evicted_nodes_do_not_deadlock() {
        // Each round leaves one node, "aaaaaaaa" of tenant1; the eviction empties and
        // detaches it while an insert of a shorter common prefix splits it.
        let (done, finished) = std::sync::mpsc::channel();
        thread::spawn(move || {
            for _ in 0..2000 {
                let tree = Arc::new(Tree::new());
                tree.insert("aaaaaaaa", "tenant1");
                let evictor = thread::spawn({
                    let tree = Arc::clone(&tree);
                    move || tree.evict_tenant_by_size(0)
                });
                let inserter = thread::spawn({
                    let tree = Arc::clone(&tree);
                    move || tree.insert("aaaab", "tenant2")
                });
                evictor.join().unwrap();
                inserter.join().unwrap();
            }
            done.send(()).unwrap();
        });
        assert!(
            finished.recv_timeout(Duration::from_secs(120)).is_ok(),
            "an eviction and an insert wait for each other"
        );
    }

    #[test]
    fn test_special_characters() {
        let tree = Tree::new();

        // Various special characters
        let test_cases = vec![
            ("hello\nworld", "tenant1"),      // newline
            ("hello\tworld", "tenant2"),      // tab
            ("hello\0world", "tenant3"),      // null byte
            ("hello\u{A0}world", "tenant4"),  // non-breaking space
            ("path/to/file", "tenant5"),      // slashes
            ("query?param=value", "tenant6"), // URL-like
        ];

        for (text, tenant) in &test_cases {
            tree.insert(text, tenant);
        }

        for (text, tenant) in &test_cases {
            let (matched, matched_tenant) = tree.prefix_match(text);
            assert_eq!(matched, *text, "Failed for: {:?}", text);
            assert_eq!(matched_tenant, *tenant);
        }
    }
}
