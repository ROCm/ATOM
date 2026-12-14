# Cross-node PD recapture

Use one HTTP AToMesh instance with `ATOMESH_PD_RECAPTURE=1`, dedicated
producer and consumer servers, and a private control plane. Restrict both
control paths to the controller. The transaction UUID prevents conflicting
owners; it is not authentication. Send all inference through this router.
Direct traffic, multiple independent routers, Envoy ext-proc, PP and shared
process disaggregation are outside this protocol. Do not change membership,
restart workers, or start an independent cache rewrite during a transaction.

## Protocol

1. POST `/recapture/ingress` on the router with
   `{"transaction":"1ca43715-0973-4505-985d-3136c8bfcc96","hold":true}`.
   Repeat with the same owner until `active` reaches zero. New inference
   receives 503. Existing requests count through response body drop,
   including streaming and cancellation. Health and metrics stay available.
2. POST `/recapture` on **every** worker API, including untargeted roles:

   ```json
   {"timeout":300,"capture_timeout":1800,"pd":{"role":"prefill","transaction":"1ca43715-0973-4505-985d-3136c8bfcc96","action":"hold"}}
   ```

   Use `decode` for a KV consumer. Admission closes after the scheduler,
   deferred pages, tier pins and Mooncake handoffs settle. A waiting leg must
   finish: its received pages cannot be discarded and recomputed safely.
3. For targeted endpoints, use the same body with action `capture`.
   This reuses the ordinary DP-synchronized capture and its rank votes.
   The worker refuses before graph teardown if Mooncake still owns pages,
   including late writes after failures. The runner invokes the optional
   model hook `on_pd_recapture(transaction)` after dropping graphs and before recording;
   eager workers invoke the same hook without recording. A controller can
   request another capture under the hold to roll back. Require positive
   acknowledgement from every participating rank before publishing a decision.
4. After a successful global decision, staged extensions use `commit` to
   retire their rollback snapshots via `on_recapture_commit(transaction)`.
   Pure graph refreshes and restored snapshots need no commit. Use `release`
   on all held engines before reopening ingress with `hold:false`.

The hold spans HTTP requests. It excludes weight stops, memory release and
updates through the existing drain lock. Neither capture nor compensation
loads a checkpoint, closes the daemon session, changes connector registration
or recreates the KV pool. Target and draft parameter addresses are checked
on a daemon hit. A mapping change, failed recovery, lost acknowledgement or
wedged collective requires keeping ingress closed. There is no automatic
expiry: reconcile the decision and restart affected servers if necessary
before reopening. The protocol provides atomic visibility to routed requests,
not crash-atomic storage across machines.

## Integration base

PR heads, in dependency order:

- #3960 eb8514d1fa5840041c0399651f078bae35847d4a, merged as 431fe35f02e97e867214f3f2375c4c43c64245c0
- #3961 8b3adae4c9f3c677acfc543e1d11d420e4f35fd9
- #4000 37f03fdb2caf37463a9f05a94df78d1208e42a59
- #4080 4935e727fdbdb22fc4b83c990a152d9878956bab
- #4463 6eabbe7512ac2b924582da13ed51987f7eed4f60

Integration 3de4d7ed082bd3834472bad690780ec8c7f32ab6 retains post-layout DP sizing
and coordinator-only weight notices. Use AITER with both #9196
(a3deb8d60979021a79431c0d464c296f32061c79, reusable capture stream) and
#9134 (8dcf841eb1261763a8ffbada1be85affd5990242, custom all-reduce copy-in).
The latter head alone does not contain the former stream change. Set
`AITER_CUSTOM_AR_RECAPTURE=1` on all ranks before communicator creation.
The optional legacy `release_graph_buffers` symbol is not required for copy-in.
