window.BENCHMARK_DATA = {
  "lastUpdate": 1796151073777,
  "repoUrl": "https://github.com/ROCm/ATOM",
  "entries": {
    "Benchmark": [
      {
        "commit": {
          "author": {
            "email": "wanzhenchn@gmail.com",
            "name": "wanzhenchn",
            "username": "wanzhenchn"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "18b17f4043ca381da8d1c8ec1beb409b44353b2a",
          "message": "ci(mesh): add Atomesh accuracy and benchmark workflows (#1159)\n\n* ci(mesh): add Atomesh accuracy and benchmark workflows\n\n- Validate standalone-mode accuracy via Atomesh entrypoints.\n- Mocker benchmark to PD routing scenarios with topology and consumer concurrency matrix.\n\n* [ci][mesh] add Atomesh mocker benchmark dashboard\n\n- Add a custom dashboard for Atomesh mocker benchmark results.\n- Show throughput, latency, detailed performance data, commit links, and CI run links.\n- Align the benchmark matrix with 1P1D, 2P1D, and 3P1D topologies across consumer concurrency levels.\n\n* [ci] Skip unrelated ATOM, vLLM, and SGLang CI for mesh-only PRs.\n\n* [ci][mesh] Enable mocker dashboard publishing workflow to run on zwan/feat-mesh-ci pushes.\n\n* Polish Atomesh mocker dashboard legends\n\n* [ci][mesh] fix atomesh standalone accuracy data source\n\n* Revert 'Enable mocker dashboard publishing workflow to run on zwan/feat-mesh-ci pushes.'\n\n* [ci][mesh] add logo and display theme for mesh mocker benchmark dashboard\n\n* [ci][mesh] Polish Atomesh dashboard and accuracy data flow",
          "timestamp": "2026-06-15T15:50:22+08:00",
          "tree_id": "6f4740956be82e7177ea5f44dd264b4cbcb4729f",
          "url": "https://github.com/ROCm/ATOM/commit/18b17f4043ca381da8d1c8ec1beb409b44353b2a"
        },
        "date": 1781511608187,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27531858784 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606141623 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7483,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27531858784 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606141623 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7491 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Hyukjoon Lee",
            "username": "hyukjlee",
            "email": "hyukjlee@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "368cd515d71a329031fc9f4d6f0f72065fe20717",
          "message": "Kimi k2.6 with claude code /v1/messages API support and  prompt caching enabled  (#1184)\n\n* feat(server): add Anthropic Messages API endpoint (/v1/messages)\n\nEnables Claude Code and other Anthropic-compatible tools to use ATOM\nas a backend. Translates between Anthropic Messages format and ATOM's\ninternal OpenAI format.\n\nSupports:\n- Non-streaming and streaming responses\n- System messages, multi-turn conversations\n- Thinking/reasoning content separation (via ReasoningFilter)\n- Anthropic SSE event format (message_start, content_block_delta, etc.)\n- Tool definitions translation (Anthropic → OpenAI format)\n\nUsage with Claude Code:\n  ANTHROPIC_BASE_URL=http://localhost:8000 \\\n  ANTHROPIC_AUTH_TOKEN=dummy \\\n  ANTHROPIC_MODEL=MiniMax-M2.7 \\\n  claude\n\n* fix(anthropic): fix streaming handler, reasoning filter, and Claude Code compat\n\n- Fix ToolCallStreamParser integration: consume (event_type, data) tuples\n  from process()/flush() instead of calling nonexistent get_content()/\n  get_tool_calls() methods\n- Fix cleanup_streaming_request() call with missing request_id argument\n- Fix _build_sampling_params() missing ignore_eos, None top_k/top_p\n- Init ReasoningFilter in state 1 when chat template ends with <think>,\n  so thinking models like K2.6 have reasoning properly hidden\n- Increase ReasoningFilter buffer threshold from 7 to 100 chars to avoid\n  prematurely emitting thinking as visible content\n- Add prompt truncation when input exceeds max_model_len\n- Add cache_creation_input_tokens and cache_read_input_tokens to usage\n\n* fix(anthropic): pass tool definitions to model via chat template\n\nClaude Code sends tool schemas (WebSearch, Bash, etc.) in every request,\nbut the /v1/messages handler was hardcoding tools=None. The model never\nsaw tool definitions and couldn't generate proper tool_use calls.\n\nNow converts and forwards request.tools via anthropic_to_openai_tools(),\nenabling the model to use WebSearch, WebFetch, and other Claude Code tools.\n\n* fix(anthropic): suppress thinking blocks, add signature support\n\n- Skip streaming thinking blocks entirely to avoid Claude Code's\n  signature verification rejection. Thinking still happens server-side\n  but only the final answer is sent to the client.\n- Add signature field to thinking content blocks and signature_delta\n  SSE events for compatibility with Claude Code 2.1.143+.\n- Add stream_signature_delta() helper function.\n\n* fix(anthropic): strip attribution header, use model tool IDs\n\n- Strip Claude Code's x-anthropic-billing-header from system prompt\n  server-side (matches vLLM behavior) to preserve prefix caching\n- Use model-native tool call IDs (functions.name:index) instead of\n  random UUIDs, matching vLLM's kimi_k2 parser for multi-turn compat\n- Remove unused uuid import from tool_parser\n- Add tests for attribution header stripping\n\n---------\n\nCo-authored-by: carlushuang <carlus.huang@amd.com>",
          "timestamp": "2026-06-15T14:17:10Z",
          "url": "https://github.com/ROCm/ATOM/commit/368cd515d71a329031fc9f4d6f0f72065fe20717"
        },
        "date": 1781547245171,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27565040307 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9409 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9553,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27565040307 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9568 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.5,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27565040307 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9568 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7536,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27565040307 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7521 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8901,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27565040307 | Threshold: 0.88 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3601 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "103567126+valarLip@users.noreply.github.com",
            "name": "Lingpeng Jin",
            "username": "valarLip"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1b5bef7bb19bb7136b2b40a6841e56ad386f2d03",
          "message": "fix(v4): zero-init all-gather padding to stop uninitialized memory corrupting MoE (#1229)\n\n* fix(v4): zero-init all-gather padding to stop uninitialized memory corrupting MoE\n\npad_for_all_gather built the padding rows with torch.empty and never zeroed\nthem (the .zero_() was commented out), contradicting the function's own\ndocstring. Those uninitialized rows are all-gathered across DP ranks and fed\nstraight into the aiter fused-MoE expert GEMM, and the padded input_ids reach\ntid2eid[ids] for V4 hash routing. Garbage there leaks into real tokens'\noutputs.\n\nBecause the corruption is whatever happens to sit in freshly-allocated GPU\nmemory, the result is nondeterministic across machines/runs: locally it landed\nat GSM8K ~0.95, but CI on a different SKU dropped to 0.9007 (TBO+DPA conc1000,\nbelow the 0.93 threshold) and a local rerun crashed with a null-pointer GPU\nmemory access fault (garbage id -> out-of-range expert -> invalid weight ptr).\nRestoring the zero fixes all three: padding hidden is benign and padding ids\nroute to expert 0.\n\nWith the pad guaranteed zero, the _hash_topk clamp band-aid is replaced by an\nassert that input_ids length matches gating_output num_tokens, surfacing any\nreal DP-layout mismatch instead of silently masking it.\n\nAlso remove the _run_on_tbo_comm_stream side-stream helper: its only caller\n(MoE.combine_outputs TP all-reduce) now runs inline, matching the ids-gather\nwhich must stay inline to keep DP collective ordering aligned under TBO.\nRename compress_stream -> indexer_stream for accuracy.\n\nVerified: V4-Pro TBO+DPA conc1000 GSM8K 3-shot = 0.9515 (flexible) / 0.9522\n(strict), no GPU fault, drain clean.\n\n* ci: TEMP run only DeepSeek-V4-Pro TBO+DPA conc1000 (revert before merge)\n\nFlip every accuracy entry except the TBO+DPA conc1000 case to test_level\n\"off\" so any trigger (pr/push/dispatch/schedule) runs only this one job,\nto validate the pad zero-init fix in CI quickly.\n\nDO NOT MERGE this commit — drop it before merging the PR.\n\n* Fix TBO 1024c accurary issue by remove cpu yield in collective op\n\n(cherry picked from commit 9bf2d25c99e0c7ad03c61f9255d1b0d8edeebe45)\n\n* test(v4): disable pad zero-init for CI repro + print server cmd\n\n- moe.py: temporarily comment out pad_for_all_gather zero-init to reproduce\n  the uninitialized-padding behavior in CI (the CI gate already restricts the\n  run to the V4-Pro TBO+DPA conc1000 case).\n- deepseek_v4.py: restore the tid2eid[ids] clamp as a bounds guard for hash\n  routing.\n- atom_test.sh: print the full openai_server command line before launch so the\n  CI log shows the exact server args.\n\nExperiment on top of the pad zero-init fix — not for merge as-is.\n\n* ci: restore full accuracy matrix (undo temp single-case gate)\n\nReverts the test_level \"off\" gate from 3662ac00 — all accuracy cases are\nre-enabled at their original pr/main/nightly levels. The CI experiment that\nneeded only DeepSeek-V4-Pro TBO+DPA conc1000 is done.\n\n* ci: lower gpt-oss-120b accuracy threshold to 0.87\n\nBoth gpt-oss-120b entries (1-GPU and 2-GPU) drop from 0.88 to 0.87 to absorb\nrun-to-run GSM8K variance. Other models unchanged.\n\n* perf(v4): fuse _hash_topk into a single Triton kernel\n\nThe hash-routing custom_routing_function for V4's first layers ran\nsoftplus+sqrt over every routed expert (n_routed_experts ~256-384) but kept\nonly topk (~6) of them, plus separate clamp / tid2eid gather / score gather /\nrenorm / scale ops.\n\ntriton_hash_topk.py fuses all of it into one kernel (one program per token):\nid clamp, tid2eid[id] lookup, gating gather at the selected experts only,\nsqrt(softplus(.)), optional renorm and scaling. When shared experts are fused\nit writes directly into the first topk columns of the global topK buffer,\navoiding an extra copy.\n\nNumerics match the PyTorch path (max|dw| ~1e-7 fp32 / ~5e-7 bf16 across OOB\nids, bf16, renorm on/off, sliced-buffer write). V4-Pro TBO+DPA conc1000 GSM8K\n3-shot = 0.9522.\n\n* ci: print server cmd with [@] expansion to match actual invocation\n\nUse ${ARRAY[@]} instead of ${ARRAY[*]} in the debug echo so the printed\ncommand line reflects the same word-splitting/quoting as the real launch\nthat uses \"${ARRAY[@]}\" (addresses Copilot review).\n\n---------\n\nCo-authored-by: ZhangLirong-amd <Lirong.Zhang@amd.com>",
          "timestamp": "2026-06-16T23:01:23+08:00",
          "tree_id": "2726baca4aa6b8b962b93fe26548d65e29a11acd",
          "url": "https://github.com/ROCm/ATOM/commit/1b5bef7bb19bb7136b2b40a6841e56ad386f2d03"
        },
        "date": 1781624193878,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27627027719 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7491,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27627027719 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.7483 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zejunchen-zejun",
            "username": "zejunchen-zejun",
            "email": "zejun.chen@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "e79fe6f51372e0d33efc48f0fe3e39548e3fe4dc",
          "message": "[atom-vllm benchmark MTP] refine benchmark command for atom-vllm MTP case (#1216)\n\n* [atom-vllm benchmark MTP] refine benchmark command for\natom-vllm MTP case\n\nSigned-off-by: zejunchen-zejun <zejun.chen@amd.com>\n\n* add performance mode for glm4.7 mtp case and qwen3next mtp case\n\nSigned-off-by: zejunchen-zejun <zejun.chen@amd.com>\n\n* add qwen3next mtp config\n\nSigned-off-by: zejunchen-zejun <zejun.chen@amd.com>\n\n* remove perf mode because it is useless\n\nSigned-off-by: zejunchen-zejun <zejun.chen@amd.com>\n\n* fix missing allreduce for glm4.7 mtp\n\nSigned-off-by: zejunchen-zejun <zejun.chen@amd.com>\n\n* align atom-vllm acc test\n\nSigned-off-by: zejunchen-zejun <zejun.chen@amd.com>\n\n* add mtp accept ratio check\n\nSigned-off-by: zejunchen-zejun <zejun.chen@amd.com>\n\n---------\n\nSigned-off-by: zejunchen-zejun <zejun.chen@amd.com>",
          "timestamp": "2026-06-16T15:17:58Z",
          "url": "https://github.com/ROCm/ATOM/commit/e79fe6f51372e0d33efc48f0fe3e39548e3fe4dc"
        },
        "date": 1781633842958,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27636884966 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27636884966 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9484 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.37,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27636884966 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9484 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.93,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7475,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27636884966 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.7491 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8961,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27636884966 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202606151651 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3328 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "carlus.huang@amd.com",
            "name": "carlushuang",
            "username": "carlushuang"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "e66dc33f66925382fe28be22be8d6fb47d779c2c",
          "message": "glm_moe_dsa: support GLM-5.2 IndexShare (FP8) (#1260)\n\n* glm_moe_dsa: support GLM-5.2 IndexShare (FP8)\n\nGLM-5.2 (glm_moe_dsa) extends the DeepSeek-V3.2-style DSA stack with\nIndexShare: layers marked \"shared\" in `indexer_types` reuse the preceding\n\"full\" layer's indexer/topk and carry no indexer weights of their own in\nthe checkpoint.\n\n- models/deepseek_v2.py:\n  - Make `indexer_types` the authoritative source for the per-layer\n    indexer-skip decision (supersedes index_topk_pattern / index_topk_freq).\n  - Honor `index_skip_topk_offset` in the freq-based fallback (default 1\n    preserves existing DeepSeek behavior).\n  - Reuse the cached topk for the MTP layer when\n    `index_share_for_mtp_iteration` is set.\n  - Do not build indexer weights for \"shared\" layers; otherwise their\n    parameters load nothing from the checkpoint, stay at init values and\n    corrupt the indexer (the forward and the index-cache binding already\n    guard on `indexer is not None`).\n- config.py: auto-enable `use_index_cache` for glm_moe_dsa when the model\n  declares an IndexShare schedule, so serving works without passing an\n  --hf-overrides flag.\n- plugin/vllm/model_wrapper.py: re-apply the auto-enable after vLLM\n  replaces ATOM's hf_config.\n\nValidated on 8x MI355X (TP=8, FP8): native ATOM loads all weights with no\nunloaded params and generates correctly for 1k/1k and 8k/1k inputs.\n\n* docs: document GLM-5.2 (IndexShare) serving + add News entry\n\n- recipes/GLM-5.md: add a GLM-5.2 (IndexShare) section with the TP8 serve\n  command, configuration tips (bf16 KV, gpu-mem-util 0.8), and 8xMI355X\n  perf baselines for 1k/1k and 8k/1k; add a pointer from the intro.\n- README.md: add a News entry announcing GLM-5.2 FP8 support.\n\n* docs: note GLM-5.2 in README Supported Models table\n\n* style: black formatting for indexer_types skip return\n\n* style: condense GLM-5.2 code comments\n\n* refactor: move maybe_enable_glm_dsa_index_cache into deepseek_v2\n\nOwn the indexer-cache auto-enable in the model: call it once in\nDeepseekV2ForCausalLM.__init__ (covers native + vLLM plugin) instead of\nin config.get_hf_config and the vLLM wrapper.\n\n* refactor: inline index-cache enable into _should_skip_index_topk\n\nDrop maybe_enable_glm_dsa_index_cache; instead, when index_topk_freq > 1\n(IndexShare) turn on use_index_cache directly in _should_skip_index_topk.\nNo model_type gating needed.\n\n* refactor: gate index_topk_freq check under the use_index_cache branch\n\n* refactor: drop redundant 'or 1' guard on index_topk_freq\n\n* benchmark: add GLM-5.2-FP8 to dashboard (perf + accuracy)\n\nNative-engine catalog entries for the nightly dashboard:\n- models.json: TP8 FP8, kv_cache_dtype fp8, --gpu-memory-utilization 0.8\n  (DSA index cache OOMs at default 0.9), conc up to 256.\n- models_accuracy.json: gsm8k threshold 0.92 (measured 3-shot\n  flexible-extract 0.9447 on 8x MI355X).",
          "timestamp": "2026-06-17T21:35:46+08:00",
          "tree_id": "f9a0d69afe3773e3827fdc11b5f146fea9e77a27",
          "url": "https://github.com/ROCm/ATOM/commit/e66dc33f66925382fe28be22be8d6fb47d779c2c"
        },
        "date": 1781706065392,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27692965736 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606161823 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7491,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27692965736 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606161823 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.7475 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "JiaoliangYu",
            "username": "JiaoliangYu",
            "email": "Jiaoliang.Yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "0eac5ab5f828ad8ab29c1b8ba9e464257dc47313",
          "message": "benchmark: only cpu affinity (#1265)\n\nCo-authored-by: JiaoliangYu <jiaolyu@amd.com>",
          "timestamp": "2026-06-17T13:40:11Z",
          "url": "https://github.com/ROCm/ATOM/commit/0eac5ab5f828ad8ab29c1b8ba9e464257dc47313"
        },
        "date": 1781720237654,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27706397866 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606171607 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9477 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27706397866 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606171607 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.58,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27706397866 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606171607 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7559,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27706397866 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606171607 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.7551 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8802,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27706397866 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202606171607 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.276 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "d7964d50be17a3910dec1d22cf1d4f6205764cb4",
          "message": "feat: fuse V4 decode SWA cache-write into qk_norm_rope_maybe_quant (#1272)\n\n* feat: fuse V4 decode SWA cache-write into qk_norm_rope_maybe_quant\n\nThread the SWA ring scatter through the qk_norm+rope bridge so the V4\ndecode path no longer launches a standalone swa_write per layer. When\nswa_kv is provided, the post-norm/rope KV row is written into\nswa_kv[slot, pos % cache_size, :] (slot = state_slot_mapping[\nbatch_id_per_token[t]]) inside the same kernel:\n\n- flydsl path: fuses the scatter into the qk_norm launch (no extra\n  kernel, no [T, D] KV HBM round-trip), via the new swa_kv /\n  state_slot_mapping / batch_id_per_token args on flydsl_qk_norm_rope_quant.\n- Triton fallback: emits the existing swa_write as a separate launch\n  (driven by swa_cu_seqlens_q + state_slot_mapping) so both backends have\n  identical side effects.\n\ndeepseek_v4.py decode deletes its standalone swa_write call and passes\nthe SWA args through the bridge instead; prefill is unchanged (still\nwrites its in-chunk SWA tail via swa_write after sparse_attn). BF16 only.\n\nRequires the matching aiter change (ROCm/aiter#3776) for the flydsl\nfused-scatter kernel support.\n\n* ci: drop GLM-5-FP8 from benchmark matrix to stay under 256 cells\n\nThe nightly atom-benchmark grid had grown to 264 fully-expanded matrix\ncells, exceeding GitHub Actions' hard limit of 256 configurations per\njob. Remove the GLM-5-FP8 benchmark variant (superseded by GLM-5.2-FP8,\nwhich is retained) and its workflow_dispatch checkbox (keeping it in sync\nwith the catalog prefixes). Matrix now resolves to 250 cells.\n\nAccuracy validation (models_accuracy.json) and the dashboard color map\nare left unchanged — GLM-5-FP8 stays covered there.\n\n* fix: standardize V4 batch_id_per_token on int32 for fused SWA scatter\n\nThe fused decode SWA scatter loads batch_id_per_token at int32 width\n(see ROCm/aiter#3793). The producers were int64, which raised\n\"batch_id_per_token must be 1-D int64\" on the V4-Pro MTP decode path\n(server failed to start -> accuracy job timed out).\n\nMake all batch_id_per_token producers int32:\n- v4_batch_id_per_token CpuGpuBuffer (model_runner path) int64 -> int32\n- batch_id numpy sources (per-fwd + MTP draft) int64 -> int32\n- sglang / vllm plugin bridge batch_id buffers + numpy sources -> int32\n\nint32 indices are accepted by torch advanced-indexing (indexer meta) and\nby the triton kernels (tl.load is dtype-agnostic); the explicit\n.to(torch.int64) casts in csa_translate_pack / sglang remain and tolerate\nint32 input. batch_id values are bounded by batch size, far below 2^31.\n\nValidated end-to-end: DeepSeek-V4-Pro MTP3 GSM8K (3-shot) flexible\n0.9477 / strict 0.9484, above the 0.94 CI threshold; decode drained\ncleanly with no TypeError.",
          "timestamp": "2026-06-18T14:06:23Z",
          "url": "https://github.com/ROCm/ATOM/commit/d7964d50be17a3910dec1d22cf1d4f6205764cb4"
        },
        "date": 1781805044075,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9462,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27776559944 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606181332 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27776559944 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606181332 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.42,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27776559944 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606181332 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.93,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7597,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27776559944 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606181332 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7582 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8908,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27776559944 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202606181332 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3124 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "d7964d50be17a3910dec1d22cf1d4f6205764cb4",
          "message": "feat: fuse V4 decode SWA cache-write into qk_norm_rope_maybe_quant (#1272)\n\n* feat: fuse V4 decode SWA cache-write into qk_norm_rope_maybe_quant\n\nThread the SWA ring scatter through the qk_norm+rope bridge so the V4\ndecode path no longer launches a standalone swa_write per layer. When\nswa_kv is provided, the post-norm/rope KV row is written into\nswa_kv[slot, pos % cache_size, :] (slot = state_slot_mapping[\nbatch_id_per_token[t]]) inside the same kernel:\n\n- flydsl path: fuses the scatter into the qk_norm launch (no extra\n  kernel, no [T, D] KV HBM round-trip), via the new swa_kv /\n  state_slot_mapping / batch_id_per_token args on flydsl_qk_norm_rope_quant.\n- Triton fallback: emits the existing swa_write as a separate launch\n  (driven by swa_cu_seqlens_q + state_slot_mapping) so both backends have\n  identical side effects.\n\ndeepseek_v4.py decode deletes its standalone swa_write call and passes\nthe SWA args through the bridge instead; prefill is unchanged (still\nwrites its in-chunk SWA tail via swa_write after sparse_attn). BF16 only.\n\nRequires the matching aiter change (ROCm/aiter#3776) for the flydsl\nfused-scatter kernel support.\n\n* ci: drop GLM-5-FP8 from benchmark matrix to stay under 256 cells\n\nThe nightly atom-benchmark grid had grown to 264 fully-expanded matrix\ncells, exceeding GitHub Actions' hard limit of 256 configurations per\njob. Remove the GLM-5-FP8 benchmark variant (superseded by GLM-5.2-FP8,\nwhich is retained) and its workflow_dispatch checkbox (keeping it in sync\nwith the catalog prefixes). Matrix now resolves to 250 cells.\n\nAccuracy validation (models_accuracy.json) and the dashboard color map\nare left unchanged — GLM-5-FP8 stays covered there.\n\n* fix: standardize V4 batch_id_per_token on int32 for fused SWA scatter\n\nThe fused decode SWA scatter loads batch_id_per_token at int32 width\n(see ROCm/aiter#3793). The producers were int64, which raised\n\"batch_id_per_token must be 1-D int64\" on the V4-Pro MTP decode path\n(server failed to start -> accuracy job timed out).\n\nMake all batch_id_per_token producers int32:\n- v4_batch_id_per_token CpuGpuBuffer (model_runner path) int64 -> int32\n- batch_id numpy sources (per-fwd + MTP draft) int64 -> int32\n- sglang / vllm plugin bridge batch_id buffers + numpy sources -> int32\n\nint32 indices are accepted by torch advanced-indexing (indexer meta) and\nby the triton kernels (tl.load is dtype-agnostic); the explicit\n.to(torch.int64) casts in csa_translate_pack / sglang remain and tolerate\nint32 input. batch_id values are bounded by batch size, far below 2^31.\n\nValidated end-to-end: DeepSeek-V4-Pro MTP3 GSM8K (3-shot) flexible\n0.9477 / strict 0.9484, above the 0.94 CI threshold; decode drained\ncleanly with no TypeError.",
          "timestamp": "2026-06-18T14:06:23Z",
          "url": "https://github.com/ROCm/ATOM/commit/d7964d50be17a3910dec1d22cf1d4f6205764cb4"
        },
        "date": 1781890106806,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27838449670 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606191602 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27838449670 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606191602 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.3,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27838449670 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606191602 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.93,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7483,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27838449670 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606191602 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7475 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.881,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27838449670 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202606191602 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3184 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ea08015c51aeaab40bd39b89eef009df9c148dc3",
          "message": "feat: fuse indexer Q fp8 quant into rope_rotate_activation (#1298)\n\nReplace the two-step indexer Q preparation (bf16 rope_rotate_activation +\nseparate get_hip_quant(per_1x128)) with the fused fp8 path: a single\nrope_rotate_activation call that applies RoPE + Hadamard-rotate and writes\nthe fp8-quantized Q with its per-(token, head) block scale via out_scale.\n\nThe bf16 rotated Q is never read back, so quantizing it in-kernel avoids\nmaterializing the intermediate. group_size = head_dim (128) => one scale\nper (token, head). The fused kernel's fp8 quant matches\ndynamic_per_group_scaled_quant_kernel.\n\nVerified on DeepSeek-V4-Pro: GSM8K 3-shot ~0.953-0.957 and 10-shot 0.9568\n(baseline 0.9522 +/- 0.0059, no regression); conc-16 throughput\n1644 tok/s (on par with baseline).",
          "timestamp": "2026-06-20T15:17:56Z",
          "url": "https://github.com/ROCm/ATOM/commit/ea08015c51aeaab40bd39b89eef009df9c148dc3"
        },
        "date": 1781976034169,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27877388597 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606201539 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27877388597 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606201539 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.63,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27877388597 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606201539 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7513,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27877388597 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606201539 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7528 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8779,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27877388597 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202606201539 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3207 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ea08015c51aeaab40bd39b89eef009df9c148dc3",
          "message": "feat: fuse indexer Q fp8 quant into rope_rotate_activation (#1298)\n\nReplace the two-step indexer Q preparation (bf16 rope_rotate_activation +\nseparate get_hip_quant(per_1x128)) with the fused fp8 path: a single\nrope_rotate_activation call that applies RoPE + Hadamard-rotate and writes\nthe fp8-quantized Q with its per-(token, head) block scale via out_scale.\n\nThe bf16 rotated Q is never read back, so quantizing it in-kernel avoids\nmaterializing the intermediate. group_size = head_dim (128) => one scale\nper (token, head). The fused kernel's fp8 quant matches\ndynamic_per_group_scaled_quant_kernel.\n\nVerified on DeepSeek-V4-Pro: GSM8K 3-shot ~0.953-0.957 and 10-shot 0.9568\n(baseline 0.9522 +/- 0.0059, no regression); conc-16 throughput\n1644 tok/s (on par with baseline).",
          "timestamp": "2026-06-20T15:17:56Z",
          "url": "https://github.com/ROCm/ATOM/commit/ea08015c51aeaab40bd39b89eef009df9c148dc3"
        },
        "date": 1782062235151,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9439,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27910812727 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606211542 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9416 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27910812727 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606211542 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.7,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27910812727 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3: 3 speculative tokens). Local full-eval (1319 samples, 3-shot) flexible-extract = 0.9560 ± 0.0056. | Docker: rocm/atom-dev:nightly_202606211542 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7491,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27910812727 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606211542 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7491 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8886,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/27910812727 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202606211542 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.4162 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7058d7085ff2d1b3ca317d7ad1f49839e8348a0e",
          "message": "ci: native CI foundation de-inlining + unit-test gate (#1385)\n\n* ci: validate accuracy catalogs against JSON Schema in pre-checks\n\nAdd a JSON Schema for the flat accuracy catalogs (models_accuracy.json,\noot_models_accuracy.json, sglang_models_accuracy.json) plus a\nvalidate_catalog.py gate wired into the pre-checks (T0) workflow.\n\nadditionalProperties:false locks the current shape so typos / stray fields\nfail CI; a semantic rule requires each entry to declare exactly one pass-bar\nspelling (accuracy_threshold / accuracy_test_threshold). The existing\nextraArgs/extra_args and threshold-name drift is tolerated for now and will be\nnormalized separately. Documented in benchmark/README.md.\n\n* ci: extract docker login into reusable docker-auth composite action\n\nReplace the inline `echo $PASSWORD | docker login` steps in the ATOM-native\nworkflows (atom-test, atom-benchmark, atom-mmstar-ci, docker-release,\natomesh-accuracy-validation) with a shared .github/actions/docker-auth composite.\n\nCredentials are passed via env instead of being interpolated into the run\ncommand, removing the template-injection vector. The composite also supports an\nexplicit registry, image-derived registry, and a custom engine so the\nvllm/sglang call sites can reuse it in a follow-up.\n\n* ci: de-inline aiter wheel download into a shared script\n\nExtract the ~163-line aiter wheel resolve+download block (byte-identical in\natom-test and atomesh-accuracy-validation) into\n.github/scripts/download_aiter_wheel.sh; both workflows now call it\n(net -326 inline lines).\n\nLogic matches the previous inline block exactly. GITHUB_TOKEN is passed via env\ninstead of being interpolated into the run command, and the S3 / API /\nworkflow-id constants become overridable env defaults.\n\natom-mmstar-ci uses a simpler S3-only variant (no artifact fallback) and is\nleft for a follow-up.\n\n* ci: de-inline aiter wheel install into a shared script\n\nExtract the identical \"Install aiter from wheel\" block from atom-test and\natomesh-accuracy-validation into .github/scripts/install_aiter_wheel.sh.\n\nBehavior matches the previous inline block (no outer set -e, so a missing wheel\nstill hits the explicit error+ls path). CONTAINER_NAME comes from the job env;\nthe wheel dir is an overridable env default (/tmp/aiter-whl).\n\natom-mmstar-ci uses a --no-deps variant from a different dir and is left for a\nfollow-up.\n\n* ci: extract CI container startup into setup-gpu-container composite\n\nReplace the identical ~60-line \"Start CI container\" steps in atom-test and\natomesh-accuracy-validation with a shared .github/actions/setup-gpu-container\ncomposite. The three differences are inputs: network-host (atom-test sets host\nnetworking), extra-run-flags (atomesh adds USE_ATOMESH_ENTRYPOINTS/ATOM_SERVER_PORT),\nand the runner label that drives the --pull policy.\n\nThe assembled docker run command is byte-identical to the previous inline blocks\nfor both callers (verified with a stubbed docker). atom-mmstar-ci / docker-release\n/ gpu-load-test use more divergent startup blocks and are left for a follow-up.\n\n* ci: serialize gh-pages deploys with a shared concurrency group\n\nAll six workflows that push to the gh-pages branch (docs, deploy-pages,\natom-benchmark, atomesh-mocker-benchmark, atom-sglang-benchmark,\natom-vllm-benchmark) now run their deploy job under a shared concurrency group\n(gh-pages-deploy, cancel-in-progress: false).\n\nThis serializes the fetch/checkout/commit/push dance so concurrent runs can no\nlonger race on the branch and drop each other's updates. Job-level\nconcurrency is independent of the existing workflow-level groups, so redundant-run\ncancellation is unchanged.\n\n* ci: bump artifact actions off deprecated Node 20 (@v4 -> @v7/@v8)\n\nactions/upload-artifact@v4 and actions/download-artifact@v4 run on the\ndeprecated Node 20 runtime. Bump the remaining @v4 pins to the versions already\nused elsewhere in the repo (upload-artifact@v7, download-artifact@v8), which run\non Node 24.\n\nAll affected download steps fetch a single named artifact to an explicit path,\nso behavior is unchanged across the major bump; v4-v8 share the same artifact\nbackend.\n\n* test: align per-req-cache and connector-metadata tests with current behavior\n\nThe per-req-cache tests asserted a removed design where stateful requests\ndeducted 'equiv blocks' from the KV pool and were tracked in a\nper_req_cache_accounting dict. The current BlockManager sizes the state\ntensor separately and excludes it from num_kvcache_blocks, so admission only\nclaims a free slot index with no extra paged-block cost. Rewrite the seven\nstale tests to the slot-only model (can_allocate returns -1/hit-count, not\nFalse/bool) and rename two to match what they now verify.\n\nConnectorMetadata._build_req_meta parses transfer params leniently via\ndict.get, so a missing field yields None instead of raising KeyError. Update\nthe connector-metadata test accordingly.\n\n* test: make non-unit disaggregation tests skip visibly off the unit path\n\ntest_proxy gains importorskip guards for its optional msgpack/quart deps, so\nit runs where they are installed and skips with a reason otherwise instead of\nerroring at collection.\n\ntest_transfer_engine and test_kv_connector_scheduler import the\nkv_transfer_engine module that #690 split into the moriio subpackage; guard\nthem with importorskip so they skip visibly (with a reason pointing at the\nneeded path update) until the disaggregation owner refreshes them.\n\nDelete test_kimi_k25: it exec-loads the real atom/config.py at import time,\nwhich collides with conftest's atom package stub and cannot run under the\nshared unit harness.\n\n* test: remove obsolete mxfp4 swiglu source-introspection test\n\ntest_swiglu_branch_condition_no_bias_check asserted that\nMxfp4MoEMethod.process_weights_after_loading contains a literal\n'layer.activation == ActivationType.Swiglu:' branch. That function was\nrefactored to route via use_triton vs the AITER shuffle path, so the branch\nno longer exists in that form and the test had been @unittest.skip'd as\nobsolete. Drop it; the sibling test_swiglu_branch_does_not_couple_bias_and_shuffle\nstill guards against the original coupled-condition regression.\n\n* ci: add non-GPU unit test gate to pre-checks\n\nRun the native unit suite on ubuntu-latest as part of Pre Checkin, alongside\nblack/ruff/validate-catalog. .github/scripts/run_unit_tests.sh centralizes the\nscope: it runs tests/ minus tests/plugin (next-stage sglang/vllm/rtpllm work,\nwhich also installs import-time sys.modules stubs that would pollute native\ntests) and minus the GPU server integration test; P/D disaggregation tests\nself-skip via importorskip guards. The job installs CPU torch + base deps,\nemits a JUnit report, and uploads it as an artifact.\n\nLocally: 464 passed, 2 skipped, 0 failed.\n\n* test: fix unit gate failures on the non-GPU runner\n\nThe new pre-checks unit job failed on ubuntu (no aiter, no PIL) for two\nreasons, both now fixed:\n\n- test_api_server_helpers leaked stub modules. When the api_server import\n  fails (PIL absent), the except branch reset _injected_modules to [] before\n  the finally cleanup ran, so the injected stub for atom.model_engine.arg_utils\n  was never popped from sys.modules. It then shadowed the real EngineArgs for\n  test_arg_utils_spec (collected later), which failed with _StubEngineArgs /\n  missing SpeculativeConfig. Drop the reset so finally always tears the stubs\n  down, and pre-initialize _injected_modules so finally is safe if stub\n  installation itself raises. Verified by blocking PIL locally: arg_utils tests\n  pass, api_server tests skip cleanly.\n\n- test_mxfp4_moe_has_bias loads atom.config / atom.model_ops.moe, which import\n  the AITER GPU kernel library (no CPU build). Guard the module with\n  pytest.importorskip('aiter') so it skips visibly off the non-GPU gate and\n  runs in GPU CI.\n\n* ci: checkout repo in download_aiter_wheel jobs\n\nThe download_aiter_wheel jobs in atom-test and atomesh-accuracy-validation\nhave no checkout step — the original inline bash ran from the YAML directly.\nDe-inlining the logic into .github/scripts/download_aiter_wheel.sh introduced a\ndependency on the file being present on the runner, so the jobs failed with\n'No such file or directory' (exit 127). Add actions/checkout@v6 to both jobs.\n\n* ci: drop literal ${{ }} from docker-auth description\n\nGitHub evaluates ${{ }} expressions in an action's description field, and the\nsecrets context is not available to composite actions. The description quoted\nthe inline secret-interpolation form verbatim with braces, so loading the\ncomposite failed at runtime with 'Unrecognized named-value: secrets',\nshort-circuiting Docker Login in atom-test/atomesh. Reword without braces.\n\nactionlint does not evaluate description expressions, so this only surfaced on\na real runner.\n\n* ci: clone aiter with full history so its version isn't 0.0.0\n\nThe image build shallow-cloned aiter (git clone --depth 1), so its\nsetuptools_scm version fell back to 0.0.0 (no tags reachable), making the\nbaked-in aiter indistinguishable by version. Use --filter=blob:none instead:\nfull commit history + tags (so setuptools_scm computes a real version) while\ndeferring blob downloads to keep the clone fast. Submodule init is unaffected.\n\nNative workflows only (atom-test, atomesh-accuracy-validation); the sglang/vllm\nbenchmark workflows have the same shallow clone but are out of scope for now.\n\n* ci(benchmark): print the full benchmark command before running\n\nBuild the benchmark_serving invocation as a bash array and printf it right\nafter 'Running benchmark test', so the exact resolved command (model, ISL/OSL,\nconcurrency, extra args) is visible in the client log. Running the array\nguarantees the printed command matches what executes.\n\n* ci: notify Teams on nightly/release workflow failure\n\nAdd a workflow_run listener that posts a Teams message when a native scheduled\nworkflow fails (ATOM Test, ATOM Benchmark, Atomesh Accuracy Validation, Pre\nCheckin, Nightly Docker Release). Single listener instead of per-workflow steps\n— zero changes to the targets. Filtered to conclusion==failure and\nevent==schedule so only nightly/release runs notify, not PRs.\n\nPosts an Adaptive Card (built with jq; run metadata passed via env to avoid\ntemplate injection) to a Teams 'Post to a channel when a webhook request is\nreceived' Workflows webhook — classic O365 connector Incoming Webhooks were\nretired in 2026. Requires a TEAMS_WEBHOOK_URL repo secret; until it's set the\njob no-ops without failing. workflow_run fires from the default-branch copy, so\nit activates after merge.\n\n* fix(ci): unindent resolve_download_url python so the S3 fast-path works\n\nThe python3 -c body in download_aiter_wheel.sh indented its continuation lines\nto match the bash block, putting leading whitespace inside the single-quoted\nsource -> 'IndentationError: unexpected indent'. resolve_download_url is called\nunder a non-set-e context (download_from_s3_manifest), so the error was swallowed\nand the S3 manifest fast-path silently fell back to artifact enumeration every\nrun. Move the python body to column 0 (leading newline) so it parses.\n\n* ci: serialize native accuracy-dashboard gh-pages pushes\n\nThe gh-pages serialization added the gh-pages-deploy concurrency group to the\ndocs/benchmark deployers but missed two native jobs that also auto-push to\ngh-pages: atom-test 'Update accuracy dashboard' and atomesh 'Publish Atomesh\naccuracy data'. Add the same group so their auto-push can't race the serialized\ndeploys on the gh-pages branch.",
          "timestamp": "2026-06-28T16:32:45Z",
          "url": "https://github.com/ROCm/ATOM/commit/7058d7085ff2d1b3ca317d7ad1f49839e8348a0e"
        },
        "date": 1782668431704,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28328779853 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202606271512 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7475,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28328779853 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202606271512 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7475 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "04b120d3040e0dd1a6915e88a3a3c1f588e6684a",
          "message": "fix(dsv4): gate Triton batched_gemm_bf16 to gfx1250, einsum fallback elsewhere (#1433)\n\n* fix(dsv4): gate Triton batched_gemm_bf16 to gfx1250, einsum fallback elsewhere\n\nThe grouped output-LoRA BMM (PR #1270) unconditionally used the Triton\nbatched_gemm_bf16 kernel, which is only tuned/enabled on gfx1250. On other\narchs (e.g. gfx950 / MI355X) fall back to the original\ntorch.einsum(\"sgd,grd->sgr\") path.\n\n* fix: add missing get_gfx import (F821)",
          "timestamp": "2026-07-01T15:08:46Z",
          "url": "https://github.com/ROCm/ATOM/commit/04b120d3040e0dd1a6915e88a3a3c1f588e6684a"
        },
        "date": 1782927797107,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9454,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28533812486 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202607011530 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7498,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28533812486 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607011530 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7491 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zhangxinyuanliuhengyu",
            "username": "zhangxinyuanliuhengyu",
            "email": "xinyuazh@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "20c8096bb6b8fe294cdf97d6b0700ca6abb0c075",
          "message": "[fix][sgl-atom] avoid Qwen3-32B GSM8K truncation (#1489)\n\n* [fix][sgl-atom] avoid Qwen3-32B GSM8K truncation\n\n* fix accuracy catalog schema for lm-eval args\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: xinyuazh <xinyuazh@hjbgo-srdc-16.amd.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-07-07T08:15:43Z",
          "url": "https://github.com/ROCm/ATOM/commit/20c8096bb6b8fe294cdf97d6b0700ca6abb0c075"
        },
        "date": 1783413462806,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.956,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28809207480 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607061543 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.956 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.81,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28809207480 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607061543 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.956 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7559,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28809207480 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607061543 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7544 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8825,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28809207480 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202607061543 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3806 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "qichu@amd.com",
            "name": "qichu-yun",
            "username": "qichu-yun"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "760aef8ba706be8f79adb163d9b4d3be71bcd318",
          "message": "[Benchmark] Update Kimi2.7 recipe and workflow (#1478)",
          "timestamp": "2026-07-07T17:33:53+08:00",
          "tree_id": "3efc3e63eb561bac44f1cc95627ced8a2d79699f",
          "url": "https://github.com/ROCm/ATOM/commit/760aef8ba706be8f79adb163d9b4d3be71bcd318"
        },
        "date": 1783419244073,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9454,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28856306012 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202607061543 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7513,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28856306012 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607061543 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7483 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Wang, Yiting",
            "username": "yitingw1",
            "email": "yitiwang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ddb38b04ee8dbd9557fc3887b6d86041fc7d192d",
          "message": "[Fix] fix GLM5.2 n-shot100 accuracy (#1502)\n\n* [Fix] fix GLM5.2 n-shot100 accuracy\n\n* [Fix] preserve DeepSeek V3.2 neox indexer rope; clean up helper semantics\n\nThe prior fix routed the indexer rope through _is_neox_rope_style with a\ndefault of True. For configs that omit indexer_rope_interleave (DeepSeek\nV3.2), that resolved to is_neox_style=False, silently flipping V3.2's\nindexer from neox (its validated layout) to interleaved. GLM-5.x declares\nthe flag so it was unaffected, but V3.2 would regress at prompts longer\nthan index_topk (the only case that exercises the sparse indexer top-k).\n\nAlso make _is_neox_rope_style read directly:\n  - the default is now expressed in the same vocabulary as the return value\n    and the call site's assignment target: default_interleave -> default_is_neox\n    (keyword-only), so no reader has to mentally invert.\n  - the missing/null flag now early-returns default_is_neox, leaving the lone\n    `not bool(interleave)` to do exactly one thing: convert a present interleave\n    flag to is_neox_style. No `not` tangled with the default fallback.\n  - per-rope fallbacks (main=interleaved so default_is_neox=False; V3.2 indexer\n    =neox so default_is_neox=True) are passed inline with a comment on each.\n\nNet behavior: V3.2 indexer stays neox; GLM indexer stays interleaved.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zejunchen-zejun <zejun.chen@amd.com>\nCo-authored-by: Claude Opus 4.8 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-07-07T13:54:27Z",
          "url": "https://github.com/ROCm/ATOM/commit/ddb38b04ee8dbd9557fc3887b6d86041fc7d192d"
        },
        "date": 1783446348656,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28883623174 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202607071606 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7506,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28883623174 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607071606 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7475 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8802,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28883623174 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202607071606 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3442 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "yajizhan@amd.com",
            "name": "jasen",
            "username": "Jasen2201"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "c069049670db6917f80d98b2e35bd7ad47313ce0",
          "message": " Remove legacy proxy, update docs, and enhance scripts (#1447)\n\n* refactor(pd): remove legacy Python proxy and ZMQ service discovery\n\nThe old `proxy.py` routing proxy is superseded by atomesh. Remove it\nalong with the `_service_discovery_ping` heartbeat threads in both\nmooncake and moriio connectors that registered with it. The\n`proxy_ip` / `proxy_ping_port` config keys are still accepted but\nsilently ignored, so existing kv-transfer-config payloads keep working.\n\n* chore(mesh): remove obsolete benchmark scripts\n\nKeep only the 7 scripts referenced by scripts/README.md (docker_start,\nstart_prefill, start_decode, start_router, run_gsm8k, run_benchmark,\nds_fp8_1p_tp4_1d_tp8_slurm). The rest are superseded by the weekly\nbenchmark harness and per-model slurm scripts outside the repo.\n\n* feat(mesh): add RDMA NIC auto-detection and SO mapping to docker_start.sh\n\nAuto-detect bnxt/ionic/mlx5 NICs and mount the correct host ibverbs\nprovider libraries into the container. Also adds /dev/infiniband,\n--shm-size 128G, and post-start TCP backlog tuning. Verified on\nionic (mia1-p02-g42).\n\n* docs: replace legacy proxy with atomesh in all PD guides\n\nUpdate kv-transfer-config examples to drop proxy_ip/proxy_ping_port\nand add atomesh router launch steps. Affected docs:\n- recipes/pd_disaggregation_guide.md\n- recipes/DeepSeek-V4.md\n- recipes/mesh/multi-node-atom.md\n- atom/kv_transfer/disaggregation/README.md\n\n* docs(pd): replace build-from-source with docker setup in PD guide\n\nRemove the Mooncake build-from-source section (67 lines) and replace\nwith docker pull + docker_start.sh which handles RDMA NIC detection\nand SO mounting automatically.\n\n* docs: add MiniMax-M3 PD disaggregation recipe\n\nSingle-node 1P+1D setup (GPU 0-3 prefill, GPU 4-7 decode, TP=4 each)\nwith atomesh router. Covers base MXFP4, EAGLE3 variant, GSM8K accuracy\nvalidation, and serving benchmark — all via the router endpoint.\n\n* docs: add MiniMax-M3 multi-node 2P+1D DPA+TBO recipe\n\n3-node setup: 2 prefill instances (TP=4, DPA + TBO) + 1 decode instance\n(TP=4, DPA, max-num-seqs=1024). Covers atomesh router with dual\n--prefill flags, GSM8K accuracy, and high-concurrency benchmark sweep.\n\n* docs: add online_quant_config to MiniMax-M3 PD recipes\n\nAdd --online_quant_config to all PD server commands (1P1D and 2P1D).\nInclude a reference table documenting the exclude_layer differences\nbetween MXFP4/MXFP8 and TP-only/DPA modes.\n\n* docs: fix online quant config section title to be mode-agnostic\n\n* refactor(pd): remove dead proxy_ip/proxy_ping_port attributes from connectors\n\nThese config reads were kept for backward compatibility but the only\nconsumer (_service_discovery_ping) was already removed. Old configs\nthat pass proxy_ip still work — dict.get() silently discards the value.\n\n* chore: rename default image to rocm/atom-dev:latest and container to atom_mesh\n\nReplace mesh-sglang-latest with rocm/atom-dev:latest as the default\ndocker image. List vllm-latest and sglang-latest as alternatives in\ncomments. Rename default container from atom_sglang_mesh to atom_mesh.\n\n* chore(mesh): remove obsolete ds_fp8 slurm script and its README section\n\nThe SLURM one-shot automation is now handled by per-model scripts\noutside the repo. Remove the generic ds_fp8_1p_tp4_1d_tp8_slurm.sh\nand its corresponding documentation from the scripts README.\n\n* docs: extract MiniMax-M3 PD recipes into recipes/mesh/MiniMax-M3.md\n\nMove all PD disaggregation sections (1P+1D, 2P+1D DPA, EAGLE3 variants,\nonline_quant_config reference) from recipes/MiniMax-M3.md into a dedicated\nmesh recipe. The original file now has a cross-reference link.\n\nThe new doc covers all 8 benchmark configurations (FP4/FP8 × 1P1D/2P1D ×\nplain/EAGLE3), distilled from the weekly_mesh_benchmark scripts.\n\n* docs: add DeepSeek-V4-Pro PD mesh recipe\n\nDistill the 5 weekly benchmark scripts (1P1D TP, 1P1D MTP, 2P1D DPA,\n2P1D MTP DPA, 2P1D MTP3 DPA) into a single user-facing recipe at\nrecipes/mesh/DeepSeek-V4.md covering all topologies with MTP as an\nadd-on section.\n\n* docs: drop MTP-3 DPA variant from DeepSeek-V4 mesh recipe\n\n* docs: replace inline PD section in DeepSeek-V4 recipe with mesh link\n\n* docs: replace obsolete ATOM_CPU_AFFINITY with ATOM_NUMA_BIND in DeepSeek-V4 recipe\n\nATOM_CPU_AFFINITY was the old NUMA-blind linear CPU slice, replaced by\nthe topology-aware ATOM_NUMA_BIND. The old var is not read by any code.",
          "timestamp": "2026-07-08T10:10:54+08:00",
          "tree_id": "d540d0cfb2e6de6311714bd6f57dcc61b210d162",
          "url": "https://github.com/ROCm/ATOM/commit/c069049670db6917f80d98b2e35bd7ad47313ce0"
        },
        "date": 1783478172877,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28912426945 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202607071606 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9477 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7604,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/28912426945 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607071606 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7604 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "dd64a5f1ae818fd81bec48d8b087d175c68f446f",
          "message": "fix(dsv4): align TBO v4_batch_id_per_token buffer to int32 (#1526)\n\nThe ubatch (TBO) allocation of v4_batch_id_per_token was int64 while the\nnon-ubatch allocation was already int32. The staged numpy array is int32\n(np.full(..., dtype=np.int32)) and _stage() asserts arr.dtype == buffer.dtype,\nso serving with --enable-tbo hit the dtype-mismatch assertion the moment it\nstaged batch_id_per_token. Make the ubatch buffer int32 to match the array,\nthe non-ubatch buffer, and the downstream int32 consumers.\n\nint32 is correct here: batch_id is used as a PyTorch advanced index\n(cu_committed_gpu[batch_id_per_token_gpu]), which accepts int32, and the\ndownstream kernels (deepgemm_fp8_paged_mqa_logits, top_k_per_row_decode,\nflydsl SWA scatter) all want / tolerate int32.\n\nAlso fix two stale docs that contradicted the code:\n- _stage docstring said \"Auto-casts dtype\" but the body asserts dtype equality.\n- A comment claimed \"int64 batch_id is mandated by PyTorch fancy indexing\".",
          "timestamp": "2026-07-09T13:59:56Z",
          "url": "https://github.com/ROCm/ATOM/commit/dd64a5f1ae818fd81bec48d8b087d175c68f446f"
        },
        "date": 1783617762999,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9454,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29035235790 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607091539 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.7,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29035235790 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607091539 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7278,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29035235790 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607091539 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7278 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8855,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29035235790 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202607091539 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3586 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "yadaish",
            "username": "yadaish",
            "email": "yadai@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "945b3127e7bebc722ba6c6fe198fb1c1757a3ed2",
          "message": "update shuffle weight for gfx1250 (#1540)\n\n* update shufle weight for gfx1250\n\n* address review: remove redundant gfx1250 GUGU comment\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 4.8 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-07-11T12:27:54Z",
          "url": "https://github.com/ROCm/ATOM/commit/945b3127e7bebc722ba6c6fe198fb1c1757a3ed2"
        },
        "date": 1783789482716,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29159651649 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202607101554 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9416 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7619,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29159651649 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607101554 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7597 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "02db8a5a8f1e44080f8c21f15bc6af0f90ef42ec",
          "message": "ci: re-login to Docker Hub before each push in nightly release (#1567)\n\nThe nightly release logs in once at job start, then spends ~1h building\nbefore the first push. By the time a multi-GB image push finalizes, the\nDocker Hub auth token is stale and the manifest PUT fails with\n\"unauthorized: authentication required\" -- all layers upload fine, only the\nfinalize step 401s.\n\nRe-authenticate immediately before each of the three push steps (native,\nOOT, SGLang) so every push starts with a fresh token.\n\nAlso fold the duplicated push-gating booleans into a single \"Compute push\ngates\" step whose main/oot/sglang outputs every build/re-login/push/test\nstep references, so the conditions are defined once and can't drift.",
          "timestamp": "2026-07-12T16:22:25Z",
          "url": "https://github.com/ROCm/ATOM/commit/02db8a5a8f1e44080f8c21f15bc6af0f90ef42ec"
        },
        "date": 1783875114804,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9522,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29200061531 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607101554 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.54,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29200061531 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607101554 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7513,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29200061531 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607101554 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7498 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "honglie",
            "username": "yhl-amd",
            "email": "hyi@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "2fc5091948eb16d2e5cd6013eb0a8f05b781abea",
          "message": "[Frontend] Abort engine request on client disconnect (free leaked KV) (#1562)\n\n* [Frontend] Abort engine request on client disconnect (free leaked KV)\n\nNon-streaming API handlers were not cancelled when the client hung up\n(Starlette only cancels StreamingResponse, not plain handlers), so the engine\nkept generating and the sequence's KV blocks leaked until it hit max_tokens.\n\nAdd a client-disconnect abort path:\n- engine: EngineCoreMgr.abort_request broadcasts an \"abort_request\" utility\n  command; _handle_abort_request marks the seq aborted; the scheduler finishes\n  it at the next step via the normal stop path (frees KV, emits a finished\n  RequestOutput). Adds Sequence.aborted.\n- api_server: _run_nonstream_with_disconnect runs generate_async in a task and\n  polls request.is_disconnected(); on disconnect it cancels the task, whose\n  teardown aborts + pops the request. Wired into /v1/chat/completions and\n  /v1/completions (return HTTP 499 on disconnect). generate_async /\n  generate_async_multimodal / generate_async_fanout / cleanup_streaming_request\n  abort + pop on early exit to avoid leaks.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\n\n* [Frontend] Detect client disconnect via ASGI event, not polling\n\nReplace the 0.5s is_disconnected() polling loop in\n_run_nonstream_with_disconnect with vLLM-style event-driven cancellation:\nrace the generator-collector task against a task that awaits the ASGI\nhttp.disconnect event (request.receive()), FIRST_COMPLETED wins.\n\nDetection is now immediate (0ms vs up to 500ms) and costs nothing while\nthe client stays connected (no periodic wakeups). The abort path is\nunchanged: cancelling the collector still propagates into generate_async's\nfinally -> abort_request + io_processor.requests.pop, freeing leaked KV.\n\nrequest.receive() is safe here because FastAPI parses the request body\ninto a pydantic model before the handler runs, so there is no unread body\nto race against.\n\nVerified on DeepSeek-V4-Pro tp8: curl --max-time drop -> immediate\n\"Client disconnected ... aborting request\" + abort_request found=True;\nnormal non-stream and streaming requests unaffected.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* [Frontend] Extend disconnect-abort to fan-out/multimodal; narrow cancel except\n\nAddress review of the client-disconnect abort:\n\n- Factor the disconnect race into `_race_disconnect(coro, ...)` and make\n  `_run_nonstream_with_disconnect` a thin wrapper that collects the\n  async-generator. This lets the fan-out path (whose `generate_async_fanout`\n  is a coroutine returning a list, not an async generator) reuse the same\n  cancellation machinery.\n\n- Wrap the previously-unguarded non-stream branches so an abandoned request\n  is aborted instead of running to max_tokens: multimodal (chat), n>1 fan-out\n  (chat, both multimodal and text), and n>1 fan-out (completions).\n  generate_async_fanout's try/finally aborts every sibling on cancel, so a\n  disconnect frees all n sibling seqs.\n\n- Narrow the post-cancel teardown handler from `except BaseException` to\n  `except asyncio.CancelledError` (expected) + `except Exception` (logged),\n  letting KeyboardInterrupt/SystemExit propagate.\n\nVerified on DeepSeek-V4-Flash tp4: plain and n=2 fan-out non-stream drops both\nlog \"Client disconnected ... aborting\" with abort_request found=True for every\nsibling (2/2 for n=2); normal plain, n=2 fan-out, and streaming unaffected.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* style: apply black formatting to api_server.py\n\nFixes the \"Check Code Style with Black\" CI check on the disconnect-abort\nchanges (extra blank lines, single-line logger call).\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* [Frontend] Represent client-disconnect abort as SequenceStatus.ABORTED\n\nAddress review: fold the parallel `Sequence.aborted` boolean into the\nexisting `SequenceStatus` enum so a sequence's terminal intent has a\nsingle source of truth.\n\n- sequence: add SequenceStatus.ABORTED (kept distinct from FINISHED so an\n  aborted running seq still rides one cleanup pass; is_finished() stays\n  False until then); drop Sequence.aborted.\n- engine_utility: _handle_abort_request sets seq.status = ABORTED.\n- scheduler (running): finish check reads seq.status == ABORTED.\n- scheduler (waiting): intercept ABORTED seqs when popped from `waiting`,\n  BEFORE the waiting->running promotion overwrites status with RUNNING and\n  loses the abort intent. Such seqs hold no KV and need no forward pass, so\n  finish them outright via `_rejected` (mirrors the unschedulable exit).\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n---------\n\nSigned-off-by: yihonglie <hyi@amd.com>\nCo-authored-by: Claude Opus 4.8 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-07-13T12:41:04Z",
          "url": "https://github.com/ROCm/ATOM/commit/2fc5091948eb16d2e5cd6013eb0a8f05b781abea"
        },
        "date": 1783963219037,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29268178884 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607121715 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.33,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29268178884 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607121715 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.93,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7498,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29268178884 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607121715 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7498 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "0e9804c21ae050e4fc5627ff8c8d40390b63e2a5",
          "message": "review-pr skill v2: dispatch gap rule, arch-constant FP fix, P5 timing error (#1549)\n\n* review-pr skill v2: dispatch gap rule, arch-constant FP fix, P5 timing error\n\nKey changes based on 191-PR test sweep (88 aiter + 93 ATOM):\n\n- B6 (new): \"New dispatch value not handled by all paths, no warning\"\n  Highest-frequency finding (~18% of PRs). Covers: new dtype/arch/flag/\n  getattr attribute added to a multi-way dispatch where some branches silently\n  fall through to wrong behavior with no assert/warning. FP self-check\n  included (upstream assert/isinstance guard → skip).\n  Real examples: ATOM#1548 (getattr silent zero), ATOM#841 (unmerged aiter kwarg).\n\n- C3 (new): \"New GPU arch string or arch-specific constant hardcoded\"\n  Extended beyond arch strings to cover magic constants tied to specific\n  model configs (e.g., hardcoded 576 for MLA kv_lora_rank+qk_rope_head_dim).\n  FP self-check front-loaded: search unchanged lines first; if constant\n  already exists → skip (pre-existing style).\n  Real example: ATOM#860 _bind_kv_cache_to_modules() hardcoded 576.\n\n- P5 (new): \"Benchmark timing excludes one-time setup cost\"\n  Covers: shuffle_weight, first-call JIT compile excluded from timing window\n  → claimed speedup is actually a regression when setup cost is included.\n\n- Step 3 classification: wired B6/P5 into trigger lines so new\n  constexpr/routing-flag PRs and perf PRs auto-prompt the right checks.\n  New aiter API usage PRs trigger B6 (new kwarg unhandled by all branches?).\n\n- Step 8 output format: findings now require three parts (Problem + Impact +\n  Action verb). \"Author must\" / \"Reviewer should ask\" required; no verb = do\n  not include in output.\n\nCo-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>\n\n* review-pr skill: B5→parametric family, G1b, D1b, C3 exemption, HK5 envs.py\n\n- B5 restructured into a 5-row parametric table (param-discard, param-removed,\n  attr-missing, dispatch-silent, rename) — aligned with aiter's B6 family;\n  ATOM-specific attr-missing sub-type added (getattr silent-zero fallback,\n  ATOM#1548 real example)\n- G1b: blocking queue.get() without timeout in production serving code;\n  ATOM#789 call_soon_threadsafe noted as correct pattern (not G1b)\n- D1b: Python-side UnboundLocalError from conditional variable assignment\n  (ATOM#860 real example)\n- C3: add capability guard exemption — arch string in dedicated _detect_*()\n  helper is not centralized dispatch hardcoding (ATOM#749)\n- HK5: updated to \"register in atom/envs.py AND document in README\"\n  (ATOM#749 finding: ATOM_NATIVE_TRITON_ATTN not in envs.py)\n- Step 3 classification: new trigger entries for G1b and D1b\n\nCo-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>\n\n* review-pr: sync cross-file verification + CI-failure triage + verified/inferred discipline\n\nPorts the general (non-aiter-specific) v3 hardening from the aiter skill:\n- grep .cu+.cuh+.h, not just diff files, before claiming missing sync/branch\n- classify CI failures as infra/unrelated vs real (e.g. RTD docs failing on a .claude-only change is infra, ATOM#1549)\n- tag findings [verified]/[inferred]; never ship an unconfirmed root cause\n(aiter-only rules E4 downstream-CI / E5 owner-signoff intentionally NOT ported — ATOM is the downstream.)\n\n* review-pr: add global 🔴 gate — must name concrete triggering input before firing 🔴\n\nGeneralizes the per-rule FP self-check into a mandatory gate over all 🔴\nfindings, closing the gap on rules like D9 that omit one. A 🔴 with no\ndemonstrable triggering shape/scale/input must be downgraded or dropped.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\n\n* review-pr: fix P5 — #4166 was a false positive, not a real example\n\naiter#4166 preshuffles the static weight once outside the timing loop and\nhonestly reports geomean 0.69x; it never claimed 1.14x. The old example\ntaught the amortization error. Reframe P5 to fire only on costs that recur\nper call / per cold start, and keep #4166 as a counter-example.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\n\n* review-pr: Step 6 — add structural verification for AI-generated code\n\nThe description-smell table only pre-filters; AI fails structurally. Add six\naction-forcing checks that each yield a verified/inferred finding: hallucinated\n-symbol sweep, twin divergence, claim/comment↔code + number provenance, safety\ntheater, test-calibrated-to-pass, magic constant without derivation.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\n\n* review-pr: close Step-3 routing gaps + add FP self-check + staleness guard\n\n① Route D6/D7 (fake fns), D8 (contiguous), D9 (int32), D4 (invariant reversal)\n   into Step 3 — previously reachable only by scanning all of Section D.\n② Add pre-existing-search FP self-check to C1 (dtype hardcode), matching C3.\n③ Staleness guard on P2 production shapes.\n(ATOM has no tl.load-mask rule and no E4, so those aiter-side changes N/A here.)\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\n\n* review-pr: fix B5 (API-modification rule) — route it + widen public-API scope\n\nB5 (API propagation) had no Step-3 entry, and the \"aiter API change\" row pointed\nonly to B6 (new dispatch value), not B5. Route B5 via that row + a new \"API\nsignature change\" row. Fix param-removed/rename scope: a base-class or\nbridge-read signature change breaks all subclasses/bridges, not just same-file\n— widened and linked to E2 (plugin bridge sync).\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\n\n* review-pr: add FP self-check to B5 rename/param-removed (found by live test on aiter#4227)\n\nMirror of the aiter B6 fix: a rename/removal behind a same-named wrapper / alias /\nre-export is backward-compatible and must not fire. Confirm no compatibility shim\nbefore firing.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: root <root@hjbog-srdc-24.amd.com>\nCo-authored-by: Claude Sonnet 4.6 <noreply@anthropic.com>",
          "timestamp": "2026-07-15T10:13:21Z",
          "url": "https://github.com/ROCm/ATOM/commit/0e9804c21ae050e4fc5627ff8c8d40390b63e2a5"
        },
        "date": 1784140948256,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7551,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29433095078 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607151539 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7544 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.881,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29433095078 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202607151539 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3055 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Phi-C",
            "username": "Phi-C",
            "email": "chenxjhit@163.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "9bed95e4e48ac9a4eca2c0298e975298554c35a5",
          "message": "Fix: support agentic dataset benchmark under PD disaggregation mode (#1586)\n\n* Fix: support agentic dataset running under PD disaggregation mode\n\nSigned-off-by: Phi-C <chenxjhit@163.com>\n\n* add recipe\n\nSigned-off-by: Phi-C <chenxjhit@163.com>\n\n* fix pre-checkin\n\nSigned-off-by: Phi-C <chenxjhit@163.com>\n\n* add this case to nightly ci\n\nSigned-off-by: Phi-C <chenxjhit@163.com>\n\n* fix ci nightly case\n\nSigned-off-by: Phi-C <chenxjhit@163.com>\n\n* unify an interface to get kv_connector's flag\n\nSigned-off-by: Phi-C <chenxjhit@163.com>\n\n* Revert agentic PD M3 CI changes\n\n---------\n\nSigned-off-by: Phi-C <chenxjhit@163.com>",
          "timestamp": "2026-07-16T15:26:58Z",
          "url": "https://github.com/ROCm/ATOM/commit/9bed95e4e48ac9a4eca2c0298e975298554c35a5"
        },
        "date": 1784222682156,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9462,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29516182338 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202607151539 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9416 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7536,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29516182338 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607151539 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7544 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "GnSight",
            "username": "ftyghome",
            "email": "ftyg@live.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "2bc0c44bcf40a99d9ef59a23f300ec44e5e66eec",
          "message": "perf: optimize model loading speed (#1465)\n\n* perf: optimize model loading speed\n\n* chore: model load opt env var & cleanups\n\n* fix: eliminate redundant mem pin\n\n* docs: update expert parallel loading docs\n\n* style: remove unused var\n\n* ci: flip disable-mmap default to false\n\nSuggested-by: Lingpeng Jin <103567126+valarLip@users.noreply.github.com>\n\n* Revert \"ci: flip disable-mmap default to false\"\n\nThis reverts commit cb03a8058513f358380403a53fa1c2c990191367.\n\n---------\n\nCo-authored-by: Lingpeng Jin <103567126+valarLip@users.noreply.github.com>",
          "timestamp": "2026-07-17T16:35:54Z",
          "url": "https://github.com/ROCm/ATOM/commit/2bc0c44bcf40a99d9ef59a23f300ec44e5e66eec"
        },
        "date": 1784309304402,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29596527373 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607170233 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.95 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.64,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29596527373 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607170233 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.95 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7384,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29596527373 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607170233 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7339 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8886,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29596527373 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202607170233 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.4443 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "zejun.chen@amd.com",
            "name": "zejunchen-zejun",
            "username": "zejunchen-zejun"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "01081aa3405a6004226823dc0724b0398b52baaf",
          "message": "[gptoss] remove AITER_USE_FLYDSL_MOE_SORTING (#1674)\n\n[glm5.2 fp8] change the online quant command\n\nSigned-off-by: zejunchen-zejun <zejun.chen@amd.com>",
          "timestamp": "2026-07-23T13:50:19+08:00",
          "tree_id": "3d74af006c4d41e40b474b667d6b94822a0ed9ea",
          "url": "https://github.com/ROCm/ATOM/commit/01081aa3405a6004226823dc0724b0398b52baaf"
        },
        "date": 1784787308889,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29983241024 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202607221602 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7574,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/29983241024 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607221602 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7574 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "493ddb2048a996efafe0dba2745c3af2014f4597",
          "message": "[fea](req): change transformers version to 5.12.1 (#1669)\n\n* [fea](req): change transformers version to 5.12.1\n\n* [fix](qwen): fix qwen config\n\n---------\n\nCo-authored-by: perzhang <perzhang@amd.com>",
          "timestamp": "2026-07-24T12:10:36Z",
          "url": "https://github.com/ROCm/ATOM/commit/493ddb2048a996efafe0dba2745c3af2014f4597"
        },
        "date": 1784913687723,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30109791889 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607241525 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.55,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30109791889 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202607241525 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7453,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30109791889 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202607241525 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7468 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8779,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30109791889 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202607241525 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3927 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "767212315a4b6de0e951f9e4c36974e66cd47be1",
          "message": "fix(engine): offline output thread dies on the first streamed token (#1768)\n\n* fix(engine): give both core managers one shared-state initialiser\n\n`DisaggCoreManager` spawns its engines differently and so cannot run\n`CoreManager.__init__`. It hand-copied the field block instead, and the copy\ndrifted: `_flush_stream_batch_fn` was added to the copy and to the API server\nthat assigns it, but never to the base class.\n\nNothing failed loudly. The server path assigns the hook before the first\nrequest and the disagg path had it from the copy, so only the offline\nentrypoint was left with neither. There the output thread raised\n\n    AttributeError: 'CoreManager' object has no attribute '_flush_stream_batch_fn'\n\non the first streamed token and died. The engine kept producing tokens that\nnobody collected, `simple_inference` blocked forever, and the nightly Docker\nsmoke test reported it a day later as a 60-minute step timeout.\n\nExtract `_init_shared_state()` and have both constructors call it, so there is\none place to add the next such field. Only `pp_*` (read solely by this class's\nspawn loop, and `DisaggCoreManager` overrides the one method that touches it)\nand the post-spawn tail stay per-class.\n\nThe tests pin the invariant rather than the single field: whatever\n`process_outputs_socket` reads off `self` -- discovered from the source, so a\nnewly added read is covered the day it lands -- both managers must provide.\n\n* test: import the real atom modules instead of hand-written stand-ins\n\n`tests/conftest.py` replaced `atom` and `atom.config` in `sys.modules` with\nhand-built module objects, so unit tests ran against a parallel API that\nnobody updated. It rotted: the stand-in lost `CompilationLevel`, and because\nthe modules that import it are guarded by a broad try/except that skips the\nwhole file, four test modules stopped running -- on every machine, not just\nCI -- while reporting a circular import that does not exist. One of them,\n`test_dspark_swa_fp8_2buff`, has two real tests that now run again.\n\nThe stand-ins existed because `import atom.config` was expensive: Python\nimports a package before its submodule, and `atom/__init__.py` eagerly\nimported `LLMEngine`, so reading a dataclass pulled in zmq, the model runner\nand AITER. Resolve `LLMEngine` on attribute access instead (PEP 562);\n`SamplingParams` and `prepare_model_for_sglang` stay eager, as both cost only\ndataclasses, logging and typing. `import atom.config` now loads no engine\nmodule at all, and `from atom import LLMEngine` is unchanged for callers.\n\nThat leaves AITER as the only thing a plain CPU runner lacks, and the config\nchain reaches exactly two of its attributes (`QuantType` and\n`utility.dtypes.d_dtypes`). Stub that -- an external boundary, conditionally,\nnext to the existing zmq and xxhash stubs -- and drop all four internal ones;\nthe `forward_context` and `custom_register` stand-ins turned out to be\nunnecessary too.\n\n* ci: run offline inference on the PR gate\n\nBoth the simple-inference step and its golden comparison were `if: false`, so\nthe offline entrypoint was exercised only by the nightly Docker release. That\nis how a bug that killed its output thread reached main: the accuracy test\ndrives the server over HTTP, and the two do not share the path that hands\ntokens back to the caller.\n\nEnable the inference step for every model in the matrix. Completing is the\nassertion -- the output is printed but not diffed, which is what the failure\nmode calls for (the bug hung, it did not produce wrong text) and what removes\nthe need for a per-model golden file. Only one such file was ever checked in,\nwhich is why the comparison was disabled wholesale when the matrix moved to\nmodels_accuracy.json; drop that step rather than leave it dead a second time.\n\nThe step timeout is what turns the hang this guards against into a failure\ninstead of a stuck runner.\n\n* refactor(config): drop the import-time AITER dependency, and every test stub\n\n`atom/config.py` reached AITER for two things: `QuantType.No` when a\ncheckpoint carries no quantization config, and one return annotation. Because\nPython imports a package before its submodule, that put a GPU kernel build\nbehind `import atom.<anything>` -- so the unit suite replaced `atom.config`\nwith a hand-written stand-in, which then drifted from the real class and\nsilently stopped four test modules from running anywhere.\n\n`atom.quant_spec` now resolves `QuantType` and `d_dtypes` on first use instead\nof at import. The handles return the genuine AITER objects, so values compare\nand behave exactly as before; only the lookup moves. Deferring the import is\nnot enough on its own -- three places evaluated those names while the module\nbody ran, and each had to move with it:\n\n  - the `LayerQuantConfig.quant_type` default (class creation) -> default_factory\n  - `_QSCHEME_TO_QUANT_TYPE` (module level) -> a cached function\n  - `GenericParser._QTYPE_PATTERNS` (class body) -> the same\n\n`config.py` then needs neither: the one runtime use has an exact equivalent in\n`LayerQuantConfig.no_quant()`, and the annotation moves under `TYPE_CHECKING`.\n\nWith that, `tests/conftest.py` fakes nothing at all. The zmq and xxhash stubs\nwent too -- both are declared dependencies in pyproject.toml, so their\n`find_spec(...) is None` guard could never fire.\n\n`test_quant_config.py` installed its AITER stand-ins only while it exec'd the\nmodule body, which no longer covers a first-use lookup; it now binds the\nhandles before dropping them. Deliberately not left in `sys.modules`: a\nlingering fake `aiter` satisfies `pytest.importorskip(\"aiter\")` in the other\ntest modules, and whether it did would depend on collection order.\n\nSimulating the CPU gate (aiter blocked at the meta-path):\n\n    before   839 passed, 16 skipped, 0 failed\n    after    846 passed, 14 skipped, 0 failed\n\nand on a GPU host, 895/6 -> 902/2. The 2 remaining failures\n(`test_mxfp4_moe_has_bias`) are pre-existing on main.\n\n* fix(ci): keep JSON in extraArgs intact for the simple-inference step\n\n`${{ matrix.extraArgs }}` was interpolated into a double-quoted\n`bash -lc \"…\"`, so the *host* shell stripped the inner quotes before the\ncontainer ever saw them: `--hf-overrides '{\"use_index_cache\": true}'` arrived\nas `'{use_index_cache: true}'`, which argparse rejects as JSON. Four of the 13\nPR-level models carry JSON there, and more of the full matrix do via\n--eplb-config, --dspark-config and --online_quant_config.\n\nPass it through an env var and pipe the command over stdin, which is what the\naccuracy step below already does for the same reason.\n\n* style: annotate GenericParser._DTYPE_PATTERNS as ClassVar\n\nRUF012. The dict is unchanged; moving _QTYPE_PATTERNS out from under it\nbrought it into the reviewdog diff context, which is what surfaced this.\n\n* fix(v4): import QuantType from aiter, not through atom.config\n\nMoving `QuantType` under `TYPE_CHECKING` in `atom/config.py` bound nothing at\nrun time, and `deepseek_v4.py` was the one module importing it *through* the\nconfig hub rather than from `aiter` directly:\n\n    ImportError: cannot import name 'QuantType' from 'atom.config'\n\nEvery other model file already does `from aiter import QuantType`, and this\none imports four other aiter modules anyway, so it matches them now.\n\nNothing caught this. `atom/models/*` needs the AITER build, so the CPU gate\nnever imports it, and a broken re-export surfaces only when someone loads that\nmodel on a GPU host. The new test closes that: it walks the tree for\n`from atom.config import X` and checks each name against what config.py binds\nat its top level -- `TYPE_CHECKING` blocks deliberately excluded, since that\nis the distinction that broke here. Pure AST, imports nothing, so it runs on\nthe gate that cannot import the modules it protects. It fails with\n`atom/models/deepseek_v4.py:52 imports 'QuantType'` against the broken tree.\n\n* Revert \"ci: run offline inference on the PR gate\" and its quoting fix\n\nWrong shape: it bolted simple_inference onto all 13 accuracy matrix jobs\nrather than guarding the docker-build path, which is where the smoke test\nthat actually caught the bug lives. Restores atom-test.yaml to main; the\nguard lands as its own job instead.\n\n* ci: smoke-test offline inference on every PR\n\nThe offline entrypoint was exercised only by the nightly Docker release, which\nruns it once after building the image. That is how a bug that killed its\noutput thread reached main: it surfaced a day later, as a 60-minute step\ntimeout. The accuracy matrix is not a substitute -- it drives the server over\nHTTP, and the two do not share the code that hands tokens back to the caller.\n\nA standalone job now runs `simple_inference` once, on\nMeta-Llama-3-8B-Instruct. It is deliberately outside `ci-gate`, which only\nopens on an approval or a ci:* label, so this really does run per PR; the\nmodel is the same one the nightly smoke test uses and the smallest in the\nmatrix.\n\nCompleting is the assertion -- the failure mode is a hang or a crash, not\nwrong text, so there is no golden file to maintain per model, and the step\ntimeout is what turns a hang into a failure instead of a stuck runner. One\nsmall model exercises this code path as well as thirteen would, and the job\nreuses the existing setup-gpu-container action rather than rebuilding the\nrelease image, which takes up to three hours.\n\n* ci: bound the smoke inference step at 15 minutes\n\nAn 8B model loads and answers a few prompts in a couple of minutes, and the\nfailure this step exists to catch is a hang. 15 minutes leaves ample headroom\nwhile keeping a hang from burning a GPU runner for half an hour.",
          "timestamp": "2026-08-01T15:07:22Z",
          "url": "https://github.com/ROCm/ATOM/commit/767212315a4b6de0e951f9e4c36974e66cd47be1"
        },
        "date": 1785603738910,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9424,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30708073611 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608011517 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9409 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7688,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30708073611 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608011517 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7657 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8878,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30708073611 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608011517 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3017 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "gbyu-amd",
            "username": "gbyu-amd",
            "email": "Guanbao.Yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "2da53fb2abe1e415d229bfb62a7152f33cfc6b74",
          "message": "[fix] bunch of fixes to pass Kimi-K3 KVV  (#1727)\n\n* Port Kimi-K3 serving support onto main's registry parser framework\n\nRe-implement K3 OpenAI-serving support on top of main's refactored\ntool_parser registry and dialect-driven reasoning engine, replacing the\npre-refactor scaffolding.\n\nTool parsing:\n- Add KimiK3Parser (tool_parser/kimi_k3_tool_parser.py) implementing the\n  <|open|>call tool=\"...\" channel format. K3 carries per-argument\n  type=\"...\" on the wire, so it self-coerces without the request schema;\n  it buffers the whole output and parses at flush since K3 interleaves\n  think/response/tools sections.\n- Register K3 first in registry._DETECT_ORDER and sniff_stream (its\n  channel tokens are disjoint from every other format and it strips its\n  own framing from plain answers).\n\nReasoning:\n- Restore dialect-driven reasoning (reasoning.py + reasoning_dialects.py)\n  with CHANNEL_* tokens and ReasoningFilter.starts_thinking so a prompt\n  that begins mid-thought seeds the streaming filter's thinking state.\n\nProtocol / serving:\n- protocol.py: add response_format, reasoning_effort, thinking fields;\n  preserve dynamically-declared \"tools\" through to_template_dict.\n- serving_chat.py: normalize engine finish reasons (stop_<id> -> stop,\n  max_tokens -> length); honor tool_choice=\"none\" (drop tool calls) and\n  thread tool_choice / starts_thinking through streaming + non-streaming.\n- api_server.py: validate tools / tool_choice / response_format shape;\n  resolve thinking/effort (thinking > reasoning_effort precedence) and\n  forward response_format / tool_choice / thinking into the chat template.\n\n* style: apply black formatting to K3 serving changes\n\nCollapse over-conservative multi-line raise ValueError() calls in the\nchat request validation helpers to single lines (black, 88 cols).\n\n* style: satisfy ruff (pyupgrade) within PR diff context\n\nCI runs ruff via reviewdog in diff_context mode, which flags findings on\nchanged lines *and* their surrounding context. Modernize type annotations\n(UP006/UP007/UP035/UP045) in protocol.py and serving_chat.py so no ruff\nfinding lands inside the PR diff context, and suppress the intentional\nTRY004 on validator ValueErrors in api_server.py (ValueError is required\nso the handler maps to HTTP 400, not 500).\n\n* refactor: move K3 chat request validation/thinking out of api_server\n\napi_server.py is the ASGI wiring layer, not a home for chat-specific\nutilities. Move validate_chat_request / resolve_thinking (and their\nprivate helpers _validate_one_tool / _validate_tool_list and the\ntool-name/effort/tool-choice constants) into serving_chat.py, which\nalready owns the chat request/response helpers and imports both protocol\nand reasoning. api_server now imports the two public entry points and\ndrops its now-unused `re` import. Behavior is unchanged.\n\n* refactor: relocate constants out of serving_chat request-validation\n\nserving_chat.py is the generic chat handler and should not hardcode\nmodel-specific or spec-level constants:\n\n- _K3_TEMPLATE_EFFORTS (model-specific) becomes a per-dialect\n  ReasoningDialect.template_efforts field in reasoning_dialects.py, and\n  reasoning.py derives VALID_TEMPLATE_EFFORTS as the union across loaded\n  dialects (mirroring the existing marker-table derivation). This keeps\n  all model-specific knowledge in the dialect registry, matching the\n  module's \"add a model = add one entry\" design.\n- TOOL_CHOICE_VALUES and TOOL_NAME_RE (generic OpenAI spec, not\n  model-specific) move to protocol.py alongside the other request-spec\n  constants.\n\nserving_chat now imports these; its `re` import is dropped. Behavior\nunchanged.",
          "timestamp": "2026-08-03T16:54:13Z",
          "url": "https://github.com/ROCm/ATOM/commit/2da53fb2abe1e415d229bfb62a7152f33cfc6b74"
        },
        "date": 1785781654277,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30834224935 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608021516 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.55,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30834224935 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608021516 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7566,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30834224935 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608021516 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7551 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "junyyang-amd",
            "username": "junyyang-amd",
            "email": "junyyang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "a7b1f5702afbb70e155e767a4ae59d509d1b28c7",
          "message": "[atomesh-benchmark] Remove pre-checkout cleanup (#1787)\n\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-08-04T09:03:50Z",
          "url": "https://github.com/ROCm/ATOM/commit/a7b1f5702afbb70e155e767a4ae59d509d1b28c7"
        },
        "date": 1785863107423,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9462,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30930338478 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608041536 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9477 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.63,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30930338478 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608041536 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9477 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7566,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30930338478 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608041536 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7582 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8787,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/30930338478 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608041536 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.2889 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Zhiwei",
            "username": "ZhiweiYan-96",
            "email": "yanzhw5@mail3.sysu.edu.cn"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7e4ab0ce65fe48cba5ffe5bcf0cc1b8e2a4c31e4",
          "message": "[ATOM SGL][workflow] Add acceptance rate check (#1778)",
          "timestamp": "2026-08-05T09:42:11Z",
          "url": "https://github.com/ROCm/ATOM/commit/7e4ab0ce65fe48cba5ffe5bcf0cc1b8e2a4c31e4"
        },
        "date": 1785954952470,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7528,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31026179859 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608051535 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7521 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8817,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31026179859 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608051535 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3556 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "jasen",
            "username": "Jasen2201",
            "email": "yajizhan@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "514ed7c8e5505ce72207f6f1c2a7eaaa0d36b460",
          "message": "feat(openai): accept Anthropic-style chat tools (#1810)\n\n* feat(openai): accept Anthropic-style chat tools\n\nNormalize Anthropic tool schemas at the OpenAI-compatible endpoint while preserving existing validation behavior.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(ci): format chat test imports\n\nRemove the extra import-block spacing that triggers Ruff I001.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-08-07T15:38:06Z",
          "url": "https://github.com/ROCm/ATOM/commit/514ed7c8e5505ce72207f6f1c2a7eaaa0d36b460"
        },
        "date": 1786121582225,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9431,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31197153518 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608071513 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9401 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31197153518 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608071513 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.64,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31197153518 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608071513 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7528,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31197153518 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608071513 | GPU: AMD Instinct MI350X | VRAM: 252GB | ROCm: unknown | strict-match: 0.7536 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "jasen",
            "username": "Jasen2201",
            "email": "yajizhan@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "514ed7c8e5505ce72207f6f1c2a7eaaa0d36b460",
          "message": "feat(openai): accept Anthropic-style chat tools (#1810)\n\n* feat(openai): accept Anthropic-style chat tools\n\nNormalize Anthropic tool schemas at the OpenAI-compatible endpoint while preserving existing validation behavior.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(ci): format chat test imports\n\nRemove the extra import-block spacing that triggers Ruff I001.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-08-07T15:38:06Z",
          "url": "https://github.com/ROCm/ATOM/commit/514ed7c8e5505ce72207f6f1c2a7eaaa0d36b460"
        },
        "date": 1786207333271,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31266294132 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608071513 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31266294132 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608071513 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.73,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31266294132 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608071513 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.74,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31266294132 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608071513 | GPU: AMD Instinct MI350X | VRAM: 252GB | ROCm: unknown | strict-match: 0.7415 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "jasen",
            "username": "Jasen2201",
            "email": "yajizhan@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "514ed7c8e5505ce72207f6f1c2a7eaaa0d36b460",
          "message": "feat(openai): accept Anthropic-style chat tools (#1810)\n\n* feat(openai): accept Anthropic-style chat tools\n\nNormalize Anthropic tool schemas at the OpenAI-compatible endpoint while preserving existing validation behavior.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(ci): format chat test imports\n\nRemove the extra import-block spacing that triggers Ruff I001.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-08-07T15:38:06Z",
          "url": "https://github.com/ROCm/ATOM/commit/514ed7c8e5505ce72207f6f1c2a7eaaa0d36b460"
        },
        "date": 1786294143516,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31323129825 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608091507 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31323129825 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608091507 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.95 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.79,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31323129825 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608091507 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.95 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7491,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31323129825 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608091507 | GPU: AMD Instinct MI350X | VRAM: 252GB | ROCm: unknown | strict-match: 0.7483 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "yuechao.guo@amd.com",
            "name": "Morpheus Guo",
            "username": "Yuechguo"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2b61f9871e225730131e96ae0c4e21ef34653381",
          "message": "feat(dp_sticky) : add new dp_sticky policy for dp-aware routing. (#1699)\n\n* Add the dp_sticky policy to route requests with the same X-Session-ID to a\nconsistent healthy worker. New or reassigned sessions select the lowest-load\nworker, while requests without a session ID use the same load-balancing\nfallback.\n\n* feat(dp_sticky): reassign idle sessions to the lowest-load worker\n\n* feat(mesh): support dp_sticky CLI routing policy\n\n* fix(dp_sticky): preserve DP rank affinity and track worker load\n\n* fix(dp_sticky): avoid concurrent session reassignment races\n\n* update default session-id idle times\n\n* balance new sticky sessions\n\n---------\n\nCo-authored-by: yuechguo <yuechguo@amd.com>\nCo-authored-by: wanzhenchn <wanzhenchn@gmail.com>",
          "timestamp": "2026-08-10T16:50:56+08:00",
          "tree_id": "7459edde1029253ec1f4a77e3ba0d992df10c9f0",
          "url": "https://github.com/ROCm/ATOM/commit/2b61f9871e225730131e96ae0c4e21ef34653381"
        },
        "date": 1786353140107,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31371899680 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608091507 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9409 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.746,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31371899680 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608091507 | GPU: AMD Instinct MI350X | VRAM: 288GB | ROCm: unknown | strict-match: 0.7453 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "030b2ce9c058a441bd3ac45968a21e0c397d61ac",
          "message": "[fix](torch): fix torch errors for torch2.13 (#1846)\n\n* [fix](torch): fix torch errors for torch2.13\n\n* [fix](torch): add missing compatibility helpers and tests\n\nInclude the GPU architecture helper and regression coverage omitted from the initial Torch 2.13 fix, and satisfy Ruff import grouping.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* [fix](torch): satisfy Ruff import style\n\nUse Ruff's preferred direct torch.fx import so the Torch 2.13 compatibility change passes pre-check review.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-08-10T14:13:52Z",
          "url": "https://github.com/ROCm/ATOM/commit/030b2ce9c058a441bd3ac45968a21e0c397d61ac"
        },
        "date": 1786381516907,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31408481514 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608101525 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31408481514 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608101525 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.61,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31408481514 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608101525 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7566,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31408481514 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608101525 | GPU: AMD Instinct MI350X | VRAM: 288GB | ROCm: unknown | strict-match: 0.7559 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "la",
            "username": "junhaha666",
            "email": "junchen2@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "6a756fdb53e8fa77fcbc455c5418fd9bc9c6d4c8",
          "message": "[feat](qwen):Support qwen3.5x model (#1738)\n\n* support qwen3.x\n\n* fix ATOM_USE_UNIFIED_ATTN=1 need prepare_block_tables on prefill\n\n* style: fix ruff findings in qwen3_5 / qwen3_next\n\n- I001: sort the qwen3_next import block (ruff's own suggested order).\n- RUF100: drop the unused `# noqa: F401` on the model_ops.linear import;\n  every name in that block is actually used in the file.\n- RUF012: hoist the mutable class-attribute literals of\n  Qwen3_5ForConditionalGenerationTextOnly to module-level constants and\n  reference them, matching the existing _QWEN3_5_PACKED_MODULES_MAPPING\n  pattern. ClassVar would need a typing import, which drags the file's\n  unsorted import block into reviewdog's diff_context and trips I001.\n  weights_mapping, quant_exclude_name_mapping and skip_weight_prefixes are\n  all done together because diff_context spans them.\n\nNone of these attributes are mutated in place anywhere in atom/, so sharing\none module-level object is behaviour-preserving.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* update readme\n\n* fix\n\n---------\n\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-08-13T15:51:26Z",
          "url": "https://github.com/ROCm/ATOM/commit/6a756fdb53e8fa77fcbc455c5418fd9bc9c6d4c8"
        },
        "date": 1786641016495,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31720300787 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608131526 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9522,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31720300787 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608131526 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.98,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31720300787 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608131526 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7475,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31720300787 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608131526 | GPU: AMD Instinct MI350X | VRAM: 252GB | ROCm: unknown | strict-match: 0.743 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8855,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31720300787 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608131526 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: unknown | strict-match: 0.3897 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ba9ae20278965d06fe07fb0e50bd9b3c5a92ebbf",
          "message": "perf(benchmark): batch the tokenizer calls that build the random dataset (#1907)\n\nGenerating the dataset runs before a single request is sent, so it is dead\ntime on every benchmark, and it grows with --num-prompts. At the c=8192 shape\n(24576 prompts, input_len 1024) it was roughly two minutes of a single Python\nthread. Measured on DeepSeek-V4-Flash's tokenizer, 2000 prompts at input_len\n1024 took 9.74s, split:\n\n  retry loop (encode + re-decode)   6.05s   62.2%\n  the final encode                  2.71s   27.9%\n  first decode                      0.50s    5.2%\n  building the token ids            0.46s    4.8%\n\nThree changes, no behavioural difference in the dataset -- same length\ndistribution, same avg_token_mismatch of 0.00.\n\nThe tokenizer calls are now issued a batch at a time. A fast tokenizer\nparallelises a batch internally, and one call per prompt forfeits that plus a\nPython/Rust crossing each time. The round trip becomes: batch_decode\neverything, batch encode, keep only the prompts whose length did not converge,\nrepeat. This is the whole win -- 9.74s to 1.85s, 5.25x.\n\nThe final encode is deleted. When the retry loop broke it broke *because*\nencode(prompt) had already come back at the target length one line earlier, so\nre-encoding the same string could only produce the same number again. It is\nstill paid when a prompt never converged, or when a chat template rewrites the\nprompt afterwards, because in both of those cases the length really is unknown.\n\nBuilding the token ids uses numpy rather than a per-token Python comprehension\nwith a modulo. This is the smallest of the three: 4.8%, or 25M interpreter-level\noperations at the c=8192 shape.\n\nSeparately, the dataset now draws from its own np.random.default_rng(seed)\ninstead of the global numpy RNG. Sharing the global one makes the prompts a\nfunction of whatever else drew from it first, so re-running the same command\nneed not produce the same dataset -- which is not a property a benchmark should\nlack. The seed comes from the existing --seed. vLLM's RandomDataset isolates\nits generator for the same reason and says so in a comment.\n\nTwo notes for review. The typing modernisation across the file (List/Tuple/Dict\n-> builtins, AsyncGenerator/Callable -> collections.abc) is a formatter sweep,\nnot a deliberate change; the timezone fix on the result-file stamp is ruff\nDTZ005 on a line the sweep pulled into diff context, and astimezone() keeps the\nstamp in local time exactly as before.\n\nTests use a synthetic tokenizer so nothing is downloaded. It is deliberately\nnot injective -- decode joins ids with spaces, encode splits on them -- so the\nround-trip correction is actually exercised rather than skipped, including the\ncase where it never converges and the reported length has to be the real one\nrather than the target it missed.",
          "timestamp": "2026-08-15T15:42:39Z",
          "url": "https://github.com/ROCm/ATOM/commit/ba9ae20278965d06fe07fb0e50bd9b3c5a92ebbf"
        },
        "date": 1786813271222,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31894611888 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608151459 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9424 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7521,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31894611888 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608151459 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7491 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8855,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31894611888 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608151459 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.2813 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "17e3e0771b11b2ed74d313f571327b481aa03efb",
          "message": "perf(frontend+server): stop the event loop stalling between request waves (#1912)\n\n* fix(benchmark): report requests that failed instead of hiding them\n\nEvery metric the run prints is computed over the requests that succeeded, so\na run that lost some of them reported the survivors' throughput as if nothing\nhad gone wrong -- at concurrency 8192 that silently hid thousands of dropped\nrequests behind a healthy-looking number.\n\nCount the failures by the last line of their traceback, which is the part\nthat identifies them, and print the total with a breakdown of the top\nreasons. Nothing else about the output changes, so the existing consumers of\nthis stdout keep working.\n\n* feat(server): expose uvicorn's keep-alive window and access log\n\nBoth were hardcoded to uvicorn's defaults and both matter at high\nconcurrency, so make them settable without changing what they default to.\n\n--timeout-keep-alive: a pooling client keeps an idle connection far longer\nthan the server does (aiohttp defaults to 15s against uvicorn's 5s), and only\nfinds out the server closed it by reading EOF from a request it already sent.\nRaising the server past the caller's idle window avoids that; requests here\nrun for minutes, so 5s is short.\n\n--disable-uvicorn-access-log: the access log copies a LogRecord and writes to\nthe same stdout the engine logs to, on the event loop, and says less than the\nengine's own per-request line.\n\n* perf(frontend): give each stream's detokenizer to the callback that feeds it\n\nDropping a request's detokenizer state meant finding it first, and the state\nlived in a dict shared by the engine's output threads and the event loop.\nFinding it was a scan of every live stream -- O(live) per cleanup, so draining\nN concurrent streams cost O(N^2): 894 ms at N=8192, four times that per\ndoubling. Keeping it findable by index instead is worse than it looks: a\nfan-out has several streams under one request id, so the index is a\nrequest-to-keys map that two threads maintain without a lock, and teardown has\nto remember to clear it or leak a detokenizer whose token list is unbounded.\n\nThere is no need to find it. The engine callback that produces a stream's\nchunks is already per-stream -- stream_callback for n=1, make_callback(i) for\neach fan-out sibling -- so let the closure hold the detokenizer and send it\nalong with the chunk. The dispatcher keeps no per-stream state at all, the\nper-chunk lookup is gone from the flush path, and the lifetime takes care of\nitself: when the engine drops a finished stream's callback the detokenizer\ngoes with it.\n\nTeardown splits the same way. cleanup_streaming_request took a seq id and a\nrequest id together, and a fan-out ran the whole thing once per sibling --\nincluding the two per-request pops, n-1 of them no-ops. cleanup_stream(seq_id)\nand cleanup_request(request_id) each take only what they need, and the\nfan-out finally reads as what the comment there always said it did: clean up\nevery sibling, then the request.\n\nAt concurrency 8192, 16384/16384 requests complete with no server-side\ntraceback, and GPU busy / idle / worst wave-boundary gap all land inside the\nrange of the pre-change runs.\n\n* perf(server): drop per-request admission logging to debug\n\nThese two lines run once per request, on the event loop, and logging takes a\nlock the engine's output threads are contending for on the same handler. A\nloop-stall watchdog at concurrency 8192 caught 26 stalls of 0.4s or more over\none run; 9 of them were sitting on the single-sequence line, up to 3.3 s each.\nA stall that long is not a latency blip -- the server accepts no new request\nfor its duration, so the engine drains its queue and the GPUs sit idle waiting\nfor work that is stuck behind a log write.\n\nMoving both to debug removed that whole class: stalls dropped to 18 and the\nworst to 1.45 s, with none of them landing in logging any more. What is left\nis h11/starlette protocol work and waking the SSE generators, which is\nstructural.\n\nuvicorn's own access log costs the same way (13 of the same 26 stalls) but is\nleft alone here -- it already has --disable-uvicorn-access-log, and turning it\noff by default is a visible change to server behaviour.",
          "timestamp": "2026-08-16T15:25:19Z",
          "url": "https://github.com/ROCm/ATOM/commit/17e3e0771b11b2ed74d313f571327b481aa03efb"
        },
        "date": 1786900067180,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31957679972 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608161502 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7528,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/31957679972 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608161502 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7506 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7229049cb9591c9463e5982cf692bc3cfa99543a",
          "message": "perf(v4): a smaller PAGE checkpoint image, a 60x cheaper copy, and no reserve floor (#1943)\n\n* perf(v4): hold only the part of a slot a resumer reads in a checkpoint\n\nA PAGE-backed checkpoint copied the whole Active Slot. Most of it is dead\nat the boundary the checkpoint sits on. DeepSeek-V4's HCA compressor pools\n`ratio` tokens with no overlap, so the first pool at or after a boundary P\ncovers `[P, P + 128)` — every row of it written by the very forward that\nreads it — and a checkpoint is aligned to `hash_block_size`, a multiple of\n128. Its two fields are 51% of a slot and a resumer never reads a byte of\nthem. The sliding windows sharing the slot are a sliding window and stay\nwhole; the padding between the two halves belongs to neither.\n\n`StateField.in_checkpoint` lets a field say it is not carried,\n`checkpoint_ranges_for` turns the declaration into byte ranges, and the\nDSV4 builder composes those with the window rows.\n`PagedStateCheckpointSpec.image_bytes` prices the result, so on\nV4-Flash-DSpark a checkpoint costs 7 PAGE units instead of 14 and displaces\nhalf the KV history it used to.\n\nThe rule holds only while every compress ratio divides the block size a\ncheckpoint is aligned to. `_assert_ratios_divide_block` refuses a build\nwhere it does not, because that failure is silent — a resumer reading stale\nKV for its first pool, which costs a little accuracy and nothing else. Two\nworkers disagreeing about the rule would read one image at two layouts, so\n`layout_id` names what is dropped and takes a new version.\n\nThe offset walk that `entry_bytes_for`, the arena's field offsets and the\nnew ranges all need is now written once, in `field_extents`; the three have\nto agree and previously each carried its own copy.\n\nGates on V4-Flash-DSpark tp2, bf16 KV, DSpark-5, interval 256. Arms were\nalternated one fresh server each: this box has a per-process spread that\nsequential arms read as a regression, twice.\n\n  units_per_checkpoint   14 -> 7, image 10,288,128 B = 48.6% of a slot\n  #1417 coherence        0/3 collapsed\n  throughput      n=3    39,000 vs 37,538 tok/s\n  acceptance      n=3    42.93% vs 41.97%, overlapping\n  GSM8K flexible  n=3    0.9510 vs 0.9530, overlapping, both inside\n                         the 0.9522 +/- 0.0059 band\n\nCopy cost is descriptor-bound, not bandwidth-bound: halving the bytes left\nthe measured 2.7 ms per op (0.87 plan + 1.85 launch, 135 spans) unchanged,\nwhich is what caps the gain at 3.9%.\n\n* fix(kv-cache): stop a checkpoint store from taking the pool's last units\n\nA PAGE-backed store called `ensure_free_units(units_per_checkpoint)` and\ntook whatever it got. Its units are then unreclaimable until the next\n`complete_inflight` publishes the record: `ensure_free_units` only evicts\nREADY ones, and an in-flight store is COPYING. A burst of requests crossing\na rung together therefore drains the free list, and the raise lands not on\nthe checkpoint — which is best-effort and would have been happy to be\ndropped — but on whichever live request calls `_fresh_block` next, where it\nis an AssertionError with no path back.\n\nA store now has to leave `reserve_units` behind and returns None when it\ncannot, which routes it into `checkpoints_dropped`, the same answer the\npool already gives when nothing can be evicted. The floor is one batch's\nworth of new blocks — a chunk of prefill plus at most one append per\nrunning sequence — because one batch is exactly how long a store's units\nstay unreclaimable. On V4-Flash-DSpark that derives to 320 of 103,809\nunits, 0.31% of the pool, and it is logged at startup: the number comes\nfrom the batch shape rather than a flag, so a zero would quietly mean there\nis no floor at all.\n\nNot a quota on how much checkpoints may hold in total. They can already be\nreclaimed on demand — `_ensure_page_units` evicts READY records for live KV\n— so the steady state is self-correcting and only the in-flight window\nneeded protecting.\n\nVerified on V4-Flash-DSpark tp2 bf16 DSpark-5, interval 256: the floor\nchanges nothing at this scale, `checkpoints_kept` 81 / `dropped` 0 /\n`evicted` 0 / hit 83.2%, all identical to the run without it.\n\n* perf(v4): describe a checkpoint copy in spans, not in 4 KiB tiles\n\nCopying a checkpoint cost 0.92 ms per op against 0.018 ms of kernel. The\nother 98% was describing the copy: 22 throwaway tensor views per PAGE unit\nto learn addresses, then every span expanded to 4 KiB tiles on the host and\nshipped as three Python lists through three pageable transfers — 2,632\ntiles where there were 135 spans.\n\nBoth go.\n\n`_page_unit_regions` works out `(base, num_bytes)` per region once. Blocks\nsit back to back in every pool, so a block's address is `base + id * bytes`\nand slicing the tensors to find it was buying one multiplication with a\nview. `tensor_segment`'s contiguity check comes along, asked once of the\nlayout instead of every time of a slice.\n\n`launch_copy_spans` uploads one descriptor row per span and lets the grid's\nsecond axis cut the tiles. That axis has to be as tall as the widest span,\nso where spans differ most programs find nothing to do — 94% of them here,\nwhose spans run from 8 KiB to 1.4 MB. Measured before being believed: an\nempty program is cheap enough that the trade is not close, and the kernel\nis unchanged at 0.018 ms.\n\n  per op, DSV4 narrowed image     before    after\n  region addresses                 0.260    0.030\n  plan_segmented_copy              0.061    0.061\n  launch_copy_spans                0.600    0.040\n  total                             0.92     0.13     7.1x\n\nEnd to end, arms alternated three fresh servers each: TTFT 202 -> 172 ms,\n3/3 rounds lower, ranges disjoint. Throughput +2.0% and acceptance -0.4 pp\nboth overlap and are not claimed — this workload runs OSL 64, so its total\nis prefill-bound and a decode-side instance spread of 7% sits on top.\n\nCorrectness is pinned by an oracle rather than by inspection: the addresses\nare asserted equal to what the tensor slicing produced, and the new kernel's\nbytes equal to what the tile kernel wrote. Both were checked to fail —\nswapping the layer and block strides, shortening a region, filling the\ndescriptor's destination column from its source, and dropping a byte per\nspan each turn a test red.\n\n* perf(v4): cut a checkpoint copy once, and stop carrying rows nothing reads\n\nTwo changes to the PAGE-backed checkpoint path: describing a copy no longer\ncosts per span, and an image no longer carries the entry's interleave\npadding. The first is what makes the second free.\n\nDescribing a copy cost about 0.53 us a span -- one Python loop to intersect\nthe slot's ranges with the image's PAGE regions, another to read three\nfields off each span into the descriptor. On the DeepSeek-V4 image that is\n0.107 ms an op against 0.018 ms of actually copying, and it is what decided\nwhether a finer image was affordable: every byte saved cost host time to\ndescribe.\n\nNone of it has to be paid per op. Which source segment meets which\ndestination segment, at what offset into each and for how many bytes,\nfollows from the two streams' *sizes*; addresses enter only when a copy is\nissued. Both streams are geometry -- the slot's ranges come from the\nlayout, and every image is `units_per_checkpoint` units of identical region\nsizes, which `_validate_paged_state_op` already insisted on. So the\nintersection is walked once for the life of the pool and an op becomes two\ngathers and two adds over precomputed offset arrays.\n\n`plan_segmented_copy` now takes sizes and returns a `SegmentedCopyPlan`:\nfive parallel int64 arrays, no addresses. `write_descriptor` fills a\n`(spans, 3)` block from one base per segment of each stream, which is where\nthe caller's geometry enters. A store and a restore are the same\nintersection read opposite ways, so `forward=False` reuses the plan rather\nthan cutting a second one, and every op of a batch shares one descriptor\nand one launch. `ByteSegment`, `CopySpan`, `tensor_segment` and\n`launch_copy_spans` go with it; V4's three segment builders collapse into\n`_checkpoint_slot_bases` (a `[group, segment]` matrix built once, so the\nper-op source side is a row lookup) and `_page_unit_bases` (one outer\nproduct).\n\nWith a span costing nothing to describe, the image can drop the rows the\nrow space only holds so that one index formula can serve every layer of a\ncompress class. The interleave runs by ring *position*, not by layer: rows\n`[c*run_rows, (c+1)*run_rows)` hold every layer's positions for run `c`, so\nthe rows the construction skips are reachable by no `(layer, position)`\npair at all -- nothing writes or reads them, and a checkpoint image, which\nis only ever gathered back into a slot and never read by an attention\nkernel, does not owe them. `ClassLayout.entry_row_runs` enumerates what is\nreachable; on the DSpark configuration the rest is 17.3% of the entry.\n\nThis keeps every ring position, so it needs no phase input and the range\nlist is still computed once. `layout_id` goes to v3 because an image is no\nlonger a subsequence of the slot's rows -- a v2 reader would gather every\nwindow row shifted.\n\n  image        10,288,128 -> 9,060,352 B (48.6% -> 42.8% of a slot)\n  PAGE units            7 -> 6\n  per op            0.107 -> 0.044 ms\n\nGates on DeepSeek-V4-Flash-DSpark bf16 tp2, `--num-speculative-tokens 5`,\n`--state-checkpoint-interval-tokens 256`:\n\n  - 1483 unit tests, including `entry_row_runs` checked against\n    `ring_offset_for` over the whole (layers, stride, ring_slots) product\n    and against the real Flash geometry's `ring_row`.\n  - The descriptor is asserted equal row for row to the walk it replaces,\n    on four image shapes, before any timing.\n  - #1417 coherence probe 0/27 collapsed, hits at 256 and 512 -- the\n    resumer reading window rows only the gather can have given it. A\n    control arm with packing disabled and nothing else changed: also 0/27.\n  - Acceptance rate, the probe this change would show up in first, on a\n    workload with 83% prefix hits: 42.28 packed against 42.28 unpacked\n    over four alternating instances per arm. On GSM8K with a\n    counterbalanced order: 64.460 against 64.465, and the same 0.96125\n    score.\n  - GSM8K 1319-question, three runs: 0.9484 / 0.9553 / 0.9484, inside the\n    0.9522 +/- 0.0059 band this configuration has held all along.\n\nThroughput came out 3.2% lower in the packed arm (p = 0.29, arm ranges\noverlapping, and the two position-matched pairs disagree in sign). Reading\nit as an effect would need many more samples than it is worth: there is no\nmechanism -- the image is smaller, takes fewer PAGE units, and costs\n0.044 ms an op against 0.042 -- and the metric that would see a real\nregression first shows nothing.\n\n* fix(kv-cache): test the checkpoint floor instead of evicting towards it\n\nThe floor added for live KV was handed to `ensure_free_units` as part of the\ncount it must reach. That reads like a request and behaves like a demand:\n`ensure_free_units` gives up only after it has evicted every READY\ncheckpoint it can, so whenever live KV held the rest of the pool a single\n`begin_store` emptied the entire cache and still returned `None` -- and did\nit again on the next batch, and the next. Reproduced on the real classes: a\n100-unit pool with 50 READY checkpoints and a drained free list loses all\n50 to one dropped store.\n\nThe units it freed did go to live KV, but `_fresh_block` already takes\nthose on demand, one at a time, at the moment they are actually needed.\nNothing was gained for the cost of the cache.\n\nAsk whether the floor is reachable before asking to reach it:\n`reclaimable_units` is the ceiling eviction could raise the free list to, so\na store that cannot clear the floor now refuses without evicting anything.\nRecycling is unaffected -- a store still takes the oldest checkpoint's units\nwhen the floor allows it. The victim predicate `ensure_free_units` walked\ninline becomes `_evictable`, so the two cannot come to disagree about what\nis evictable.\n\nThe rationale for the floor was also wrong, which is what made its size look\nindefensible. It said the hazard was a burst of stores holding `COPYING`\nunits that live KV cannot reclaim. That window does not exist on the normal\npath: `schedule` calls `complete_previous_state_batch` before it allocates\nanything, so an allocating `_fresh_block` always sees the previous batch's\nstores as READY.\n\nThe reachable hazard is the other unevictable state. `BlockManager.allocate`\npins a restore and then asks for fresh blocks *in the same pass*, and the\npin holds until the next `complete_previous_state_batch` -- so one pass of\nprefix hits can pin every checkpoint it resumes from and then find nothing\nleft to evict. A floor of one pass's worth of new blocks\n(`ceil(max_num_batched_tokens / block_size)` + `max_num_seqs`) is exactly\nwhat keeps that pass from ever having to evict, which makes how much of the\ncache it pinned stop mattering. It is sized against the pass, not against\nthe unevictable set. `test_the_floor_survives_a_pass_that_pins_the_whole_cache`\npins that invariant, which had no coverage at all; it fails with the floor\nset to zero.\n\nAlso: the derived-reserve log no longer fires when the coordinator ends up\ndisabled, where it reported a floor nothing would ever consult; and the\nfour address caches on the V4 builder carry the constraint that makes them\nsafe, since a reallocating pool would turn a stale one into a copy to the\nwrong address rather than a crash.\n\n* fix(kv-cache): stop the ladder cutting chunks for stores the floor refuses\n\nA demand is an instruction to cut a prefill chunk onto a rung, and that cut\ncosts the request a forward -- the same forward the interval grid exists to\namortize, and the one this guide measures at 17.5% of throughput when spent\nunconditionally. `begin_store` then drops the checkpoint whenever taking it\nwould leave the pool under the floor, so under pool pressure the ladder was\nbuying forwards for stores that were already going to be refused.\n\nThe ladder now asks the question the store will ask, through the same\nexpression: `has_room_for_store` is what `begin_store` refuses on, so the\ntwo cannot come to disagree about what is affordable. The gate goes on\n`_record_checkpoint_demand` rather than on either reader, because\n`checkpoint_cut` and `checkpointers_at` have to agree position for position\nand both read the one field -- gating the field keeps that free.\n\nWhat is deliberately NOT suppressed is the attribution.\n`num_wanted_hit_blocks`, and hence `Lost-to-checkpoint`, still say the reuse\nwas declined for want of a checkpoint, because it was; only the instruction\nto act on it is withheld. `demands_declined_no_room` joins the funnel so the\ndifference is visible, which keeps \"the ladder is quiet because there is no\ndemand\" apart from \"the ladder is quiet because the pool is tight\" -- the\nwhole reason that funnel is assembled stage by stage.\n\nThe fork path is untouched: a fork checkpoint costs the paged pool nothing,\nso `_checkpoint_has_room` is trivially true where there is no PAGE-backed\ncoordinator at all.\n\nAlso corrects the comment on `reserve_units` itself, which still described\nthe floor as protecting in-flight `COPYING` units. That window does not\nexist on the normal path -- `schedule` publishes the previous batch's stores\nbefore it allocates anything. The reachable one is a pass that pins every\ncheckpoint it resumes from, which is what the floor is sized against.\n\n`test_a_demand_the_floor_would_refuse_is_not_recorded` fails with the gate\nshort-circuited, and asserts the attribution survives it.\n\n* perf(v4): charge a checkpoint copy for its bytes, and stop reserving against it\n\nTwo halves, both of them subtraction.\n\n## The copy path\n\n`launch_copy_descriptor` opened a rectangular grid, `(spans, ceil(widest /\nTILE))`, which gives every span as many programs as the *widest* one needs. On\na DeepSeek-V4 image, whose spans run 8 KiB to 1.4 MB, that is 46,364 programs\nto do 2,631 tiles of work. One op could afford the waste; `execute_paged_state\n_copies` batches every op of a step into one launch, and a batch cannot. The\ngrid is now one program per tile that exists, from a tiling that is a pure\nfunction of the plan's geometry -- computed once when the plan is cut, resident\non the device from first use, shared by every op. That also retires `widest`,\na parameter whose only failure mode was silent: pass one too small and every\nlonger span was truncated, byte-correct on its prefix and stale on its tail.\n\nThe descriptor is then built for the whole batch in one pass instead of one\ncopy at a time. `write_descriptor` takes `(copies, segments)` base arrays and\n`_page_unit_bases` grew an image axis to match; store and restore are batched\napart because they read the same intersection in opposite directions. At these\nsizes a numpy call is nearly all call overhead -- a span table is a few hundred\nentries -- so paying it per copy was what made describing a batch a quarter of\nthe path once the kernel stopped being the bottleneck.\n\nFinally the kernel runs on four warps rather than eight. Its speed turns out to\nbe set by the width of one lane's access, `TILE / (num_warps * 64)`: three\nunrelated (TILE, warps) pairs that land on sixteen bytes measured within 0.5%\nof each other, while eight warps halves the width and costs 12%. This is\nrecorded in a comment because it reads like a knob to turn up, and turning it\nup makes it slower.\n\nAt 256 ops the path measures 1.29 ms against 15 ms, and the kernel is 88% of\nwhat is left. Every step was checked against the previous implementation as an\noracle, byte for byte, before it was timed.\n\n## The reserve\n\n`reserve_units` is deleted rather than resized. It had two stated purposes and\nneither survived being measured.\n\nThe first was to keep `_fresh_block` from raising. It cannot be reached: a\nREADY unpinned checkpoint is *already* available to live KV, since\n`has_available_units` counts it and `ensure_free_units` will spend it, so the\nsize of the cache is not the variable. What competes is the unevictable set --\n`COPYING`, or held by a restore pin -- and that set is confined to one pass.\n`schedule` publishes the previous batch's stores and releases its pins before\nit allocates anything, and this batch's stores are taken at batch construction,\nafter every allocation. The one overlap is `allocate`, which pins a restore and\nthen asks for fresh blocks in the same pass -- and its own `can_allocate`\ncounted that pin. `may_append` never overlaps at all, because the decode loop\nruns only in a pass that scheduled no prefill. Driven through the real\n`BlockManager` across a grid of pool shapes, thirty-eight gated runs never\nreached the raise while bypassing the gate reached it in fifteen of nineteen.\nUnder contention the reachable outcome is a refused admission, which the next\npass retries.\n\nThe second was to make that gate never refuse -- \"sized so the set is never\nconsulted\". It cannot do that either: the floor is a chunk's worth of blocks,\n`ceil(max_num_batched_tokens / block_size)`, while `allocate` takes a whole\nprompt's block table, up to `max_model_len` of them. A single 128K admission\nasks for more than the entire floor. No reserved quantity can promise live KV a\nblock, because live KV's demand is unbounded and legitimate, and that is now\nsaid in the code so the next reader stops looking for one.\n\nWhat the floor did do was evict. `begin_store` asked `ensure_free_units` for\n`needed + reserve`, so one accepted store spent up to fifty-five checkpoints\nbuilding a cushion for a hazard that is not there. It now asks for `needed`:\nfree units first, and at most one image's worth of eviction for the shortfall.\nTwo silent failure modes go with it -- a reserve larger than the pool would\nhave disabled checkpoints permanently behind a healthy-looking startup line,\nand the floor's prefill term used `block_size` where DCP wants\n`hash_block_size`.\n\nEviction eligibility and eviction policy are separated on the way past.\n`_is_evictable` says whether a checkpoint may be spent and is the single rule\n`has_available_units` and `ensure_free_units` share; `_next_victim` says which\none to spend first and is the only place the policy lives, least recently used\ntoday. `has_available_units` stops at the shortfall rather than totalling the\ncache, which is both the faster answer and the reason a future policy cannot\nmove the gate: the eligible set decides it, not the order it is walked in. That\nwalk is per-sequence per-pass, and a warm pool holds `num_kvcache_blocks /\nunits_per_checkpoint` checkpoints -- ten thousand of them here, previously\nsummed in full for an answer one or two settle.\n\n## Also\n\n`_assert_ratios_divide_block` is now `_assert_ratios_divide_the_alignment`,\nbecause it stopped asking about `block_size` when it started asking about\n`kv_cache_block_size * decode_context_parallel_size`. `_invalidate_pool_caches`\ngives the five address caches on the V4 builder one place to be dropped from,\nwhich whoever wires an elastic pool has to call -- a stale one is a copy to the\nwrong slot, not a crash. The vLLM bridge's HCA fields carry `in_checkpoint\n=False` like the native list, since `layout_id` is derived from the native list\nalone and cannot fence a disagreement between the two. And\n`checkpoint_bytes_for` goes, along with the duplicated flattening that had left\nit with no production caller.\n\n## Gates\n\nUnit tests 1497 (from 1443 on main); the nine mutations the new assertions\nexist to catch were each confirmed to fail them. The #1417 prefix-hit gate is\n0/6 collapsed with a hit at position 512, which the resumer never wrote and can\nonly have gathered from its image. Startup geometry is unchanged to the byte --\n`image_bytes=9060352`, `units_per_checkpoint=6`, layout v3 -- and the reserve\nline is gone. `demands_declined_no_room` and `checkpoints_dropped` are both\nzero. Six counterbalanced server instances put GSM8K, throughput, TTFT and MTP\nacceptance all in overlapping intervals, with each arm's own spread several\ntimes the difference between them.\n\n* fix(v4): ask the checkpoint demand gate about the pool its admission leaves\n\nThe gate asked whether an image fits, and then the very admission that asked\ntook its block table. A pool with room for an image but not for the request\n*and* an image answered yes, `begin_store` refused many forwards later, and\nthe prefill chunk the gate exists to withhold had already been bought -- with\n`demands_declined_no_room` at zero, so the funnel showed nothing. It now asks\n`num_new_blocks + units_per_checkpoint`, with the same `protected_hash`\n`can_allocate` passes to `_has_page_units` on the next line, so the two gates\nof one pass agree on what eviction could reclaim. It is asked afresh on every\nattempt, because a demand affordable when it was recorded is not still\naffordable once it is not; the sequence carries a marker per counter so only\nthe counting stays once per admission. It remains a sample even so, and the\ncomment says which loss it removes and which `checkpoints_dropped` still owns.\n\nThe reachability refusal moves from `begin_store` into `ensure_free_units`.\nThe bare loop gives up only after evicting everything it can, so an\nunreachable count destroyed the cache on the way to saying no -- and only\n`_fresh_block` asking for a single unit kept the other caller from needing it.\n\nStaging. `launch_copy_descriptor` now takes a descriptor already resident.\nA pageable `torch.from_numpy(x).to(dev)` issued from `build()` synchronizes\nthe current stream, so the host waits out the whole enqueued forward rather\nthan the 800 KB: measured 2.9 ms behind 4 ms of work against 0.1 ms through a\npinned `CpuGpuBuffer`, a cost the transfer's own size says nothing about. The\nkernel's tile and span counts stop being `tl.constexpr` -- specialising on\nthem keyed the compiled kernel to a pool geometry, so every image shape missed\nthe on-disk cache to save a divide the copy does not notice.\n\nNew `AttentionMetadataBuilder.warmup_per_req_cache`, called once after the\npools are installed. Everything the copy path builds lazily -- the plan, the\nslot views, the slot base table, the tiling's upload, the pinned buffer, the\nTriton JIT -- otherwise lands inside the batch of whichever request first\ncrosses a rung.\n\nGuards that could not fire, or fired on the wrong thing:\n\n- `_assert_ratios_divide_block` compared `CSA_RATIO`/`HCA_RATIO` against an\n  alignment `config.py` pins to 256 for every `DeepseekV4*`, so it could only\n  restate the config. Renamed `_assert_ratios_divide_the_alignment` and aimed\n  at `hf_config.compress_ratios`, which is what a variant is free to change.\n  A non-positive alignment gets its own refusal, since every ratio divides\n  zero and the ratio check would otherwise accuse an empty list.\n- `merge_abutting` silently merged unordered runs: `[(0,400),(256,64),\n  (320,64)]` returned `[(0,400),(256,128)]`, double-counting 128 bytes into\n  every consumer of `checkpoint_image_bytes`, its own cross-check included.\n- `write_descriptor` let numpy broadcast a short `dst_bases`, aiming every\n  copy of a batch at the first image's addresses, and accepted a flat one\n  that failed two lines later about an array the caller never passed.\n- `_page_unit_regions` keys on the addresses it was built from. Half of them\n  come from pools `_invalidate_pool_caches` does not own, so that hook could\n  never have been the invariant.\n- `checkpoint_ranges_for` no longer emits zero-length ranges, which\n  `plan_segmented_copy` refuses on the first copy -- after sizing, the\n  cross-check and startup had all passed.\n\n`has_room_for_store` and `reclaimable_units` are gone; neither had a\nproduction caller left. The first survives in the tests as\n`an_image_fits_on_its_own`, which is the contrast the new gate is read against.\n\n1522 passed / 52 skipped. Every new assertion was checked against a mutation\nrestoring the behaviour it describes.\n\n* test(v4): skip the checkpoint slot-copy module where aiter cannot load\n\nThe non-GPU CI runner collected it as an error: every class in the file reads\nunbound methods off `DeepseekV4AttentionMetadataBuilder`, and that module does\n`from aiter import dtypes` at load. One error in 1321 collected items, and the\nonly test module in the repo importing that chain without a guard.\n\nTwo things the obvious guard gets wrong, both found by rebuilding the runner's\nshape locally (an empty `aiter` namespace package shadowing the real one,\nwhich reproduces the message verbatim):\n\n`importorskip(\"aiter\")`, which is what the neighbouring V4 kernel tests use,\nis not the right question here. The failure reads \"cannot import name\n'dtypes' from 'aiter' (unknown location)\" rather than \"no module named\", so\n`aiter` is resolving as a namespace package and a guard on it can succeed and\nleave the real import to fail anyway. Asked of the module actually needed.\n\n`exc_type=ImportError` is required, not tidiness. The module *is* found, so a\nbare `importorskip` treats an ImportError out of it as the caller's mistake:\na deprecation warning on pytest 9.0, which is what this box has, and an error\nfrom 9.1, which is what CI runs -- so the unqualified form would have left CI\nred. Naming the type also keeps the skip narrow: anything that is not an\nImportError still fails.\n\nVerified both ways, because a guard that skips everywhere is not a fix: under\nthe runner's shape with 9.1 semantics the module skips where it used to error,\nand against the real aiter on this box its 26 tests still run.\n\nThose 26 assertions are now CI-skipped, as every V4-kernel-adjacent module\nalready is. Splitting the file would not recover any of them -- there is no\nclass in it that does not go through the builder.",
          "timestamp": "2026-08-18T14:13:32Z",
          "url": "https://github.com/ROCm/ATOM/commit/7229049cb9591c9463e5982cf692bc3cfa99543a"
        },
        "date": 1787073306763,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32158836903 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608181633 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9454 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32158836903 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:latest@sha256:e67fefb45f059e6d13629f7a0d0e2af3628ff254f7d1f3dc52c9a8fe6daea5ed | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.12,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32158836903 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:latest@sha256:e67fefb45f059e6d13629f7a0d0e2af3628ff254f7d1f3dc52c9a8fe6daea5ed | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7513,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32158836903 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:latest@sha256:e67fefb45f059e6d13629f7a0d0e2af3628ff254f7d1f3dc52c9a8fe6daea5ed | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.7528 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8734,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32158836903 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:latest@sha256:e67fefb45f059e6d13629f7a0d0e2af3628ff254f7d1f3dc52c9a8fe6daea5ed | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3374 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1e7659fde32eeaa0d9aa868c3e90847e5e46a51c",
          "message": "[feat](k3): support dcp on vllm-atom kimi k3 (#1951)\n\n* [feat](k3): support dcp on vllm-atom kimi k3\n\n* fix(k3): preserve non-DCP vLLM execution\n\nOnly bind and validate the aiter TP group when decode context parallelism is actually enabled.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* refactor(k3): reuse shared DCP query gather\n\nKeep the vLLM Kimi-K3 path aligned with the common DCP communication implementation introduced by #1930.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(vllm): defer DCP patch to platform registration\n\nKeep native ATOM imports independent of vLLM while still installing the ROCm DCP full-graph patch for actual vLLM plugin runs.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-08-20T14:00:36Z",
          "url": "https://github.com/ROCm/ATOM/commit/1e7659fde32eeaa0d9aa868c3e90847e5e46a51c"
        },
        "date": 1787243924213,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9454,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32390560122 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608201458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7362,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32390560122 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608201458 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7377 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.884,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32390560122 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608201458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3904 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "haoyangli0109",
            "username": "haoyangli0109",
            "email": "lihaoyang0109@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "fa5efe5cbbcdbd8502170fe6dd5fbefd47ed8b15",
          "message": "[Feature] Quantize weights online when loading weights (#1749)\n\n* support streaming onine quantization\n\nSigned-off-by: Haoyang Li <lihaoyang0109@gmail.com>\n\n* fix ep mode\n\nSigned-off-by: Haoyang Li <lihaoyang0109@gmail.com>\n\n* comment\n\nSigned-off-by: Haoyang Li <lihaoyang0109@gmail.com>\n\n* fix test\n\nSigned-off-by: Haoyang Li <lihaoyang0109@gmail.com>\n\n* for ci error\n\nSigned-off-by: Haoyang Li <lihaoyang0109@gmail.com>\n\n* fix(loader): isolate expert staging from quant streaming\n\nKeep expert batching enabled for parameters not managed by the online quant streamer, preventing excluded MoE experts from falling back to thousands of small H2D copies. Add tests covering mixed streamer and expert staging paths.\n\nSigned-off-by: Haoyang Li <lihaoyang0109@gmail.com>\n\n* fix(loader): defer child quantization until parent post-processing for kimi-k3\n\nSigned-off-by: Haoyang Li <lihaoyang0109@gmail.com>\n\n* fix compile err\n\nSigned-off-by: Haoyang Li <lihaoyang0109@gmail.com>\n\n---------\n\nSigned-off-by: Haoyang Li <lihaoyang0109@gmail.com>",
          "timestamp": "2026-08-21T10:00:44Z",
          "url": "https://github.com/ROCm/ATOM/commit/fa5efe5cbbcdbd8502170fe6dd5fbefd47ed8b15"
        },
        "date": 1787331744696,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32501597679 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608211514 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32501597679 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608211514 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.13,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32501597679 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608211514 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7483,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32501597679 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608211514 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7468 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.887,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32501597679 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608211514 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3184 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "ZhangLirong",
            "username": "ZhangLirong-amd",
            "email": "lirzhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ffdf3bb5ddf8a15a64d521a2eeb3bc7438f9ac21",
          "message": "Fix dpa spec middle chunk collective align for agentic (#1987)\n\n* Fix DP-attention deadlock on an all-middle-chunk prefill step\n\nA batch that produces no output (every seq mid-prompt in a chunked\nprefill) returns from ModelRunner.forward before postprocess, so it never\nreaches propose_draft_token_ids. propose() carries DP collectives -- the\ndrafter's DPMetadata.make all_reduce and the draft block's MoE comm --\nso under DP attention that rank silently drops out of the step while its\npeers (real decode, or the dummy decode dummy_execution hands an idle\nrank) block in that all_reduce forever. All workers spin at 99% CPU with\nthe GPUs at 0% and the log frozen after \"Scheduled prefill batch\".\n\nNeeds all three of --enable-dp-attention, a drafter (--method mtp/dspark)\nand a prompt over max-num-batched-tokens; _refresh_dp_metadata returns\nearly at data_parallel_size <= 1, which is why TP-only never hangs.\n\nRun propose for its collectives and drop the ids. A middle chunk sharing\na batch with a final-chunk seq already goes through propose, anchored by\nthe scheduler's successor token in batch.next_token_ids, so this is the\nexisting path for this case -- only the all-middle batch took the\nshortcut. Aligning by making the peers skip instead would strand a\nreal-decode rank without drafts and desync the deferred-output pipeline.\n\nVerified on DeepSeek-V4-Pro-DSpark, 8xMI355X, TP8/DP8, --level 3\n--cudagraph-mode FULL --method mtp -k 3, with and without --enable-tbo:\n19805-token (2 chunks) and 49405-token (4 chunks) prompts both deadlocked\nbefore and now answer in 2.7s / 5.5s, single-chunk prompts unaffected,\n8-way concurrent mixed lengths all complete.\n\n* Hold draft passes to a count the drafter declares, under DP attention\n\nThe all-middle-chunk fix left EAGLE running two collective-carrying draft\npasses where its DP peers run one. `precompute_context_kv` is a full draft\nmodel forward, and it fires on exactly the batch that now also runs\n`propose(align_only=True)` -- same rows, same anchors, which is why its own\ndocstring calls that case duplicate work. `dummy_execution` mirrors only\npropose, so the peers deadlock on the extra pass: one step later than the\nfirst deadlock and parked in recv_async_output_draft rather than the\ndrafter's all_reduce, but the same divergence.\n\nSkip the context pass on the aligning step, for drafters where it\nduplicates propose (`precompute_duplicates_propose`). DSpark keeps it:\n`write_context_kv` is local projections plus a Triton scatter, carries no\ncollectives, and propose only reads what it writes -- which is also why\nDSpark never hung here.\n\nThen close the class rather than the instance. Every draft site decided on\nits own whether to run, from data (`is_dummy_run`, `produces_output()`, an\nanchor of -1) rather than from what the peers would do, and that cost two\ndeadlocks in one code path. Drafters now declare\n`draft_passes_per_forward` (EAGLE mtp_k, DSpark 1), count each launch, and\nModelRunner.forward verifies the total before returning -- a local error\nnaming the rank and the counts, instead of eight workers at 99% CPU with\nthe GPUs idle and nothing in the log. The base property raises rather than\ndefaulting, so a new drafter has to state its count. Enforced only under DP\nattention, where the count is a contract at all: off lockstep an\noutput-less batch legitimately drafts nothing.\n\nDrops `_run_dummy_drafter`, an earlier unfinished pass at the same job --\nuncalled, and hardcoding mtp_k, which is wrong for DSpark's single block\npass.\n\nUnit tests cover the accounting and both deadlock shapes. Not GPU-verified\nhere; the Flash (EAGLE) agentic run that reproduced the second hang now\ncompletes.\n\n* Trim the draft-lockstep comments to what the code does not say\n\nThe prose around the pass accounting restated the mechanism the names and\nthe code already carry. Keep what a reader cannot derive: why DSpark's\ncontext pass stays, why count_draft_pass() is called before the launch,\nwhy the check is DP-only, and that the zeros passed to align_only are\nplaceholders the anchor override replaces rather than fake inputs.\n\nComments only -- no behavior change.\n\n* Drop the draft-pass accounting",
          "timestamp": "2026-08-22T13:31:44Z",
          "url": "https://github.com/ROCm/ATOM/commit/ffdf3bb5ddf8a15a64d521a2eeb3bc7438f9ac21"
        },
        "date": 1787417103045,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9538,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32583726138 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32583726138 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.12,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32583726138 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7491,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32583726138 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7445 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8832,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32583726138 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3397 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "56d5565bdf2f5ccbfd5cf2f5ed9e43ee52e050b6",
          "message": "refactor(openai): one reader per wire format, for both delivery modes (#1992)\n\n* test(openai): generate the streaming-marker properties from the registries\n\nFive places in the streaming path answer one question -- given the text so\nfar, how much can be released without splitting a marker that has to be\nintercepted -- and they answer it four different ways. Three of those are\nwrong, and none of it is visible to the tests that exist: a change can leave\nthe wire behaviour identical and still go green.\n\nThis is the oracle, not the fix. Two properties, and they are not nested:\n\n  chunk-invariance  the same text split differently must produce the same\n                    reasoning, content, tool events and finish reason\n  bounded withhold  text must not be held back longer than a marker could\n                    justify\n\nThe stall is chunk-invariant -- everything comes out at flush no matter how\nthe input was split -- so the first property cannot see it, and on main it\npasses on every shape while the stall is sitting there. The second is what\ncatches it. Both are needed; an earlier draft claimed the first subsumed the\nrest and this suite disproved it.\n\nBounded withhold is judged against the same text with its trigger characters\nneutralised, not against a fixed budget. A flat budget failed the control\ntoo, because state 0 deliberately buffers 100 characters before releasing\nanything and because holding until `</think>` is correct rather than a stall.\nIt is also scoped to shapes carrying no marker the pipeline is entitled to\nhonour.\n\nThe 22 known-broken cases are `xfail(strict=True)`, conditional on the\ngenerated text containing the character the broken rule keys on -- so MiniMax,\nwhose ns_token opens with ']' and is genuinely unaffected, is not marked as if\nit were. Strict, so that fixing the rule turns these into failures and forces\nthe markers off rather than leaving them to rot.\n\nThe corpus is generated, not written: DIALECTS x (_DETECT_ORDER + KimiParser)\nx four text shapes built from each pair's own markers, 69 cases from two\ndialects and six formats. Registering a new model family or wire format adds\ncoverage by itself. `ToolCallParser.MARKERS` is the declaration that makes\nthat possible; it is inert here, read only by the tests, and Layer 1 of the\nrefactor is what will consume it.\n\nVerified by registering a temporary seventh parser: declared, its eleven\ncases joined on their own (47 -> 58 passed); declaration forgotten, one hard\nfailure. That second arm did not work at first -- the stub subclassed\nGlmParser and inherited its markers, so a missing declaration read as present\nand the new format was covered against another format's tags. The meta-test\nasks `vars(cls)` for that reason: a registered format declares its own, even\nwhen the tuple repeats.\n\n47 passed / 22 xfailed. Full suite 2350 passed against main's 2303, with the\nsame six pre-existing failures (EPLB dispatch and dspark, both unrelated).\nruff unchanged at 1134.\n\n* fix(openai): one rule for how much of a stream is safe to release\n\nA '<' in an ordinary answer withheld everything after it until the stream\nended. `if (a < b)` was enough. Measured on the real two-stage path, a\n1082-character answer produced **zero** content frames while streaming and\narrived in one frame at EOS; the first byte now leaves at input offset 4.\n\nThe rule was \"hold once a marker's first character appears anywhere in the\nbuffer\". Right idea, wrong scope: the check ran over the whole accumulated\nbuffer instead of a bounded tail, and the buffer was never cleared while the\ncheck held. That one scoping error produced both the stall and an O(n^2)\nscan -- 515 ms of host CPU at 64 KB of answer, against 6 ms now, and the\ngrowth is 2.0x per doubling where it was up to 11x.\n\n`MarkerScanner` is the rule, and the only copy of it: release everything\nexcept the longest suffix of the buffer that is a prefix of some marker. The\n'<' test survives as its fast path, applied to a buffer that cannot exceed\nthe longest marker, which is what makes it both correct and cheaper than what\nit replaces. `assert len(self._buf) < self._longest` is the invariant -- a\nstall is not something to test for, it is something that cannot be\nrepresented.\n\nFive sites answered this question four ways. All five now go through the\nprimitive:\n\n  reasoning.py state 0        `len(buf) > 100 and \"<\" not in buf`\n  reasoning.py _drain_thinking  already correct; now delegates\n  registry.py sniff_stream    `\"<\" not in buf`, over a buffer WAIT never cleared\n  BufferedMarkerParser        `rfind` with no branch for a hit at index 0, so\n                              after one emission it never emitted again\n  kimi_tool_parser            `\"<|tool\" not in buf and len(buf) > 30`\n\n`EMIT_CONTENT` is gone. It and `WAIT` conflated \"which format is this\" with\n\"may this text be sent\", and that conflation was the stall; `WAIT` now means\nonly the first, and the scanner answers the second before it is asked.\n`HOLDBACK_CHARS` is gone too -- a hand-kept copy of the first characters of\n`START_MARKERS`, which the scanner derives.\n\nState 0 no longer honours a `</think>` it never saw opened, and no longer\nbuffers 100 characters hoping for one. Both were the same guess -- that the\ntemplate had injected the opener -- made at run time about something the\nprompt answers. Bounded first-byte latency, honouring an unopened end marker,\nand chunk-invariance are three properties of which an implementation gets\ntwo; vLLM's streaming path drops the second and buffers nothing, SGLang drops\nit and names the consequence in a test, and this drops it too. The guess also\nlet pre-`</think>` text reach the tool-call sniffer, which is how reasoning\nthat merely mentions `<tool_call>` came to be emitted as a tool call.\n\nWhat replaces it is the seed, so the seed has to be right everywhere: ten\nsites now pass `starts_thinking`, including the Anthropic `/v1/messages`\nendpoint the stall was reported against, which hand-rolled\n`prompt.rstrip().endswith(\"<think>\")` -- blind to Kimi-K3's\n`<|open|>think<|sep|>` -- and assigned `.state = 1`, bypassing\n`__post_init__`. `separate_reasoning` takes the same seed, because it did not\nand the two disagreed: a trace truncated at `max_tokens` came back as\n`content` non-streamed and `reasoning_content` streamed, so a client reading\n`delta.content` saw an empty completion.\n\nAlso here, found while doing the above:\n\n- `tool_choice=\"none\"` was ignored by the `n>1` streaming path. Four emission\n  sites, none gated, while the single-choice path gated all of its.\n- Every format declares `START_MARKERS` and nothing else. A second list\n  existed briefly and was hand-copied wrong twice -- DSML's real openers use\n  full-width pipes, and K3's detection keys on five literals where the copy\n  had four. `<arg_key>` lives next to the cascade that discriminates by it,\n  with the reason it cannot be a `START_MARKER`: `find_start` would take it\n  for the region's beginning and parse from the wrong offset.\n- `docs/serving_benchmarking_guide.md` claimed \"a token is never delivered\n  later than it otherwise would have been\". It can be, by a bounded amount,\n  and it used to be by an unbounded one. Says so now.\n\nCoverage that extends itself, so the next format or endpoint is not covered\nby someone remembering: the property corpus generates from `DIALECTS` x\n`_DETECT_ORDER` and fails if a parser declares no `START_MARKERS`; a source\nscan fails on any `ReasoningFilter(...)` or `separate_reasoning(...)` without\n`starts_thinking`; another fails on any tool event emitted without checking\n`tool_choice`. All three armed by breaking them.\n\n297 passed in tests/entrypoints, no xfails left -- the 22 the previous commit\nrecorded were this. Full suite 2434 passed against main's 2303, same six\npre-existing failures. ruff unchanged at 1134.\n\n* feat(openai): decide a model's tool-call format at startup, not from its output\n\nThe format was sniffed from the model's own text, which means deciding from a\nprefix: a discriminator may not have arrived yet, so the answer needed a\n\"cannot tell yet\" state. `--tool-call-parser` defaults to `auto`, which\nrenders the chat template with a tools payload -- the template's own\ninstructions for calling one -- and runs the same `_DETECT_ORDER` cascade\n`parse_tool_calls` already runs on a complete output. No new table and no new\nrules: `MiniMaxParser.detect` still requires its ns_token, so it does not\nclaim a Qwen prompt merely because both use `<tool_call>`.\n\nEvery model on this box, through the shipped path:\n\n  DeepSeek-V4-Pro / Flash / Flash-DSpark   dsml\n  Kimi-K3                                  kimi_k3\n  Qwen3.5-27B / 4B                         qwen\n  MiniMax-M3                               minimax\n  Qwen3-8B                                 glm\n  gpt-oss-120b, DeepSeek-R1-0528           none\n\nThe V4 models resolve through `<model>/encoding/encoding_dsv4.py`, a Python\nmessage encoder ATOM already loads at startup; `tokenizer.chat_template` is\n`None` for them, and rendering is what makes the difference. A first attempt\nat this searched that attribute for each format's literals and concluded most\nmodels here have no template -- wrong twice over, since the V4 template is not\na Jinja string and the literals that do exist are interpolated\n(`\"<{dsml_token}invoke ...>\"`).\n\nUnresolved is a real answer and it is said out loud: one line naming the model\nand stating that tool calls will be delivered as plain text. It does not fall\nback to reading the output, because that fallback is the silent failure being\nremoved -- a Hermes-style `<tool_call>{\"name\": ...}` is claimed by the GLM\nparser, which delivers the whole JSON blob as the tool's *name* and `{}` as\nits arguments, and nothing about that reaches a log. (That is pre-existing:\nthe old sniffer picks GLM for it too. It wants its own issue.) An unknown\n`--tool-call-parser` name raises rather than quietly disabling tool parsing,\nand a template that cannot render logs and resolves to nothing.\n\nGone: `sniff_stream`, `WAIT`, `all_markers`, `_SNIFF_ONLY`. With the format\nknown before the first token there is nothing to wait for, and the read-ahead\nnarrows from every format's markers to the chosen format's -- 14 to 4 on\nDeepSeek-V4. `parse_tool_calls` takes the same resolved format, so the\nstreaming and non-streaming paths cannot answer differently; ten call sites\nacross both servers pass it.\n\nResolution first went into a module of its own, to keep `registry.py` free of\nexternal imports. It needed exactly one, `apply_chat_template`, which every\nconsumer of the registry already pulls in, and the module held nothing but\nregistry business: the probe payload, the name lookup, the logging. Folded\nback next to the cascade it runs and the map it looks names up in.\n\n`test_tool_call_resolution.py` covers the override, the template, the\nunrecognised template, a template that raises, and that the probe really\ncarries a tool -- a template that only mentions tools when given some would\notherwise render its plain-chat branch and every model would resolve to\nnothing. One case is parametrised over `PARSERS_BY_NAME`, so a format that\njoins the registry without a usable command-line name fails here.\n\n298 passed in tests/entrypoints. Full suite 2435 passed against main's 2303,\nsame six pre-existing failures. ruff unchanged at 1134.\n\n* fix(openai): stop the Anthropic stream dropping a reasoning block, silently\n\nA model that answers, opens a `<think>` block and answers again lost the\nreasoning entirely on `/v1/messages`. Measured on that exact shape, 29\ncharacters went nowhere: no error, no log, no frame.\n\nAnthropic frames a response as indexed blocks of a kind — text, thinking,\ntool_use — and a change of kind is a close and an open. Those transitions were\nwritten out at each of the four places a segment could arrive (content and\ntool_call_start, in the main loop and again in the flush), each covering the\nsubset its author needed. The one nobody needed, text -> thinking, was missing:\n\n    if not started_thinking and not started_text: ... started_thinking = True\n    if started_thinking: yield delta(...)\n\nWith `started_text` set and `started_thinking` clear, neither branch fires and\nthe segment falls off the end of the loop.\n\n`AnthropicBlocks` asks for the transition instead of writing it out: `delta`\nsays which kind this text belongs to, and switching is the class's problem.\nThere is no branch left to fall off. Four copies collapse into one, and the\n`started_text`/`started_thinking`/`block_index` bookkeeping goes with them.\n\nTwo-arm check on the failing shape: booleans deliver `thinking=''`, blocks\ndeliver the whole 29 characters, and text+thinking now reconstitute the input\nminus its markers, 62 of 62. `test_anthropic_blocks.py` covers all nine\norderings of the three kinds, that a block is closed before the next opens,\nthat indices stay unique and ascending, and that a thinking block signs off\nbefore it stops — all eight of the relevant cases fail against the old rule.\n\nThe bug that this fix introduced on the way is the second half of the commit.\nA `yield from` inside an `async def` generator is a syntax error, and\n`api_server.py` did not parse. The suite reported `279 passed, 40 skipped`:\n`test_api_server_helpers.py` guards its import with `except Exception` and\nskips the module, so nineteen tests went quiet and nothing failed. A syntax\nerror in a shipped module read as green.\n\n`tests/import_guard.py` asks the question once. An `ImportError` naming a\nthird-party module is an environment that cannot run the test; anything else\n— a `SyntaxError`, a `NameError`, an `ImportError` naming one of ours — is a\nbug that has to be seen, and is re-raised. `ModuleNotFoundError` is a subclass\nof `ImportError`, so both \"no module named aiter\" and \"cannot import name\n'dtypes' from 'aiter'\" still skip; the second is what a namespace package on\nthe path produces and is how the non-GPU CI actually fails.\n\nEight modules used the same swallowing guard and all eight now use the shared\none. Armed both ways: a syntax error in `api_server.py` turns 19 silent skips\ninto one collection error, and with an empty `aiter` on the path the\ndependency-gated modules still skip.\n\nIncidental: `ruff --fix tests/` was run over the tree and its cleanups kept\nrather than reverted to preserve a count. All of it is import ordering and\ngrouping, no semantics. `tests/plugin/` is `--ignore`d by the CI runner, so\nits files were checked separately — 5 collection errors, identical to main.\n\nFull suite 2451 passed, same six pre-existing failures. ruff 1134 -> 1100.\n\n* feat(openai): make a stalled stream visible while it is stalled\n\nThe stall this line of work started from is fixed, so nothing here is\njustified by it. What justifies it is the shape of the report: ten minutes of\nsilence on a streaming request with every metric looking healthy. The next\ncause will be different and will present the same way, and there was no\ntimeout anywhere on the SSE path -- the only one in the server is uvicorn's\n`timeout_keep_alive`, which does not apply mid-response.\n\n`StreamOutputCollector.get` is the single await both the single-choice and\nfan-out streams pass through, so recording when each wait began covers both\nin one place. `atom:stream_longest_silence_seconds` reports the age of the\noldest: zero when nothing waits, non-zero and growing when a response has\nstopped delivering while its client waits. A wait that ends after more than\n30 seconds also logs a line naming the request, because by scrape time the\ngauge cannot see a stall that already recovered. Neither alone is enough.\n\nNot `asyncio.wait_for`, and the measurement is the reason. This runs once per\ntoken per stream; arming a timer costs 1.38 us against 0.07 us for a\ntimestamp and a dict entry, 20x, and the timestamp needs no background task\nto own or shut down. The gauge is read live rather than from the engine's\nmetrics snapshot: a stream starved by the engine is exactly the case where\nthat snapshot may also be late, and this question is answered by the event\nloop serving the stalled request.\n\nSeven tests: the gauge while a stream waits, that it clears on delivery, that\nthe oldest wait is the one reported, that a cancelled stream leaves nothing\nbehind -- an abandoned request pinning the gauge high forever would make the\nsignal useless from then on -- and both sides of the log, fired and quiet.\nThree mutations caught: not recording the wait, not clearing it, never\nlogging.\n\nOne of those mutations is worth writing down. Written first as\n`except BaseException: pass`, it swallowed the `CancelledError` the\ndisconnect test depends on and hung the harness rather than failing it.\nMutation arms need their own timeout; a hang is a result too.\n\nFull suite 2458 passed, same six pre-existing failures. ruff unchanged\nat 1100.\n\n* fix(openai): stop the streaming path deleting text it decided not to parse\n\nA code review of the four commits before this one found that pinning the tool\nformat at startup had introduced a silent deletion, and that the property\nsuite written to catch exactly that class was running with the tool parser\nswitched off. Both are fixed here, along with four more the same review found.\n\n**Text after a quoted marker was dropped.** With the format known up front, a\nbare start marker opens the region, and an answer explaining that \"the model\nwrites `<tool_call>` followed by the name\" opens one that never closes.\nReproduced: 82 characters in, 32 delivered, no event, no error,\n`finish_reason` still `stop` — and under GLM a fabricated tool call named\n` followed by the name. Hope that helps!`. On main the sniffer returned WAIT\nand the whole buffer came back as content.\n\nFour sites, not one: `BufferedMarkerParser.flush` discarded the region when\n`parse` found no calls; `KimiParser.flush` drained `self.buf` while the held\ntail lives in the scanner now; its state-1 dropped an empty section; and\n`KimiK3Parser.parse` truncated at its tools token whether or not a call\nfollowed. A start marker is not a promise, and all four now say so.\n\n**GLM accepted any prose as a tool name**, which is the deeper cause: its\nunterminated branch takes everything after `<tool_call>` as the name. A\nHermes-style `<tool_call>{\"name\": ...}` therefore arrived as a call named\nafter the whole JSON object — verbatim the failure the previous commit\nclaimed to have retired, now pinned for the process lifetime because the\nformat is resolved once. A tool name is an identifier, which is what the\nmodel was given; requiring that turns a misresolved format from \"fabricated\ncall, answer swallowed\" into \"delivered as text\", which does not depend on\nresolving correctly.\n\n**DeepSeek-R1 lost its reasoning entirely.** Gating the bare-`</think>` split\non `starts_thinking` was justified by \"vLLM's streaming path drops it\", and\nthat was a misreading: vLLM registers `DeepSeekR1ReasoningParser` for R1\nprecisely to override that branch. It is a property of the model family,\ndecided at startup, not a universal rule. Derived here rather than listed —\na chat template that closes a reasoning block it never opens describes that\nshape. On this box: R1 true; Qwen3-8B and Qwen3.5 false (they open their own);\nMiniMax-M3, Kimi-K3, gpt-oss, DeepSeek-V4 false.\n\nThree more from the same review:\n\n- Kimi-K2 could never resolve: `_DETECT_ORDER` omits `KimiParser` because it\n  is the terminal fallback there, so a K2 deployment parsed nothing while the\n  non-streaming path still fell through to it and returned the calls.\n- `parse_tool_calls(parser_cls=...)` ran the format's `parse` unconditionally,\n  and formats strip. A code-block answer came back without its trailing\n  newline when `stream=false` and verbatim when `stream=true`. It now returns\n  the input untouched when no call was found.\n- atomesh had no `tool_choice` at all: four emission sites ungated and\n  `tools=` never passed, so `tool_choice=\"none\"` was ignored and argument\n  coercion was off, on the entrypoint whose neighbouring lines the previous\n  commits had just edited.\n\n**The watchdog was measuring queueing.** Both SSE generators await `get()` as\nthe first statement of their loop, before admission and prefill, and at the\nconcurrency this server is benchmarked at that first wait routinely outlives\nthe threshold — a log line per backlogged request onto the event loop, and a\ngauge duplicating `atom:requests_waiting`. It now measures silence only after\na stream has delivered once, which is what a stall is.\n\nThree test defects, all of which let the above through:\n\n- `TestChunkInvariance` called `drive(text, chunks)` without its parametrized\n  parser, so all 42 cases ran with the tool parser disabled: 0 tool events\n  across the corpus where wiring it gives 96. The docstring claimed the\n  property checked tool events. Caused by a `.replace()` with no assertion —\n  black had already reflowed the line, so it matched nothing and said so\n  nowhere.\n- Wiring it back still did not catch the deletion, because deleting the same\n  bytes under every chunking is perfectly chunk-invariant. Two properties\n  added: what follows a marker in an answer that calls nothing must arrive,\n  and a partial marker held at EOS must be released. Two generated shapes to\n  reach them — every marker quoted, not just the first, and an answer ending\n  mid-marker — and the shape filter changed from a hardcoded list to a prefix\n  match, since the list is what excluded the generated shapes.\n- Both AST lints were vacuous in the ways that mattered: the tool_choice one\n  passed with every gate inverted to `== \"none\"` and matched nothing after a\n  plausible rename; the seeding one accepted a hardcoded\n  `starts_thinking=False` and rejected a correct positional call. Both now\n  check the shape of the answer, and both have a control asserting they can\n  still fail.\n\nSome states are unreachable through the facade — a parser is only built once\na complete marker has arrived, so its own pre-region path cannot be driven\nfrom there. That is why the property suite could not see the Kimi loss, and\nwhy those three cases are now direct-parser tests.\n\nEvery fix here was checked against a mutation restoring the behaviour it\nreplaces; the watchdog's `except BaseException` arm hung rather than failed,\nso the harness times each arm out.\n\nFull suite 2568 passed, same six pre-existing failures. ruff 1100 -> 1070,\nits own auto-fixes kept rather than reverted.\n\n* chore(openai): make the tool-call flag reachable, and stop docs describing the old design\n\nThe last of the review's findings, all of the kind that leaves the code\nlooking audited when it is not.\n\n`--tool-call-parser` existed only on the OpenAI server. The atomesh entrypoint\nnever registered it and `AtomStandaloneService` hardcoded `override=None`, so\nthe documented escape hatch for a misresolved format did not exist there — on\nthe entrypoint whose neighbouring lines three of these commits had just\nedited. Registered now, threaded through `StandaloneArgs`, and its help text\nlives once in `registry.py` next to the names it accepts, because two copies\nis how the flag came to exist on one server and not the other.\n\nThe flag was also documented in the `EngineArgs` table, where there is no\nsuch argument — it is a server flag, registered in `api_server.main`. Moved\nto the server-specific table.\n\n`tool_parser/__init__.py` still told the next author to register a format in\n`sniff_stream`, which no longer exists, and described formats as\n\"auto-detected\" from output. One entry in `_DETECT_ORDER` is now the whole\njob: startup resolution, the streaming read-ahead, the flag's accepted names\nand the property corpus are all derived from it, and saying so is the point\nof the paragraph.\n\n`tests/test_eplb_module_c.py` was the last guard still catching `Exception`\nand skipping. Its five siblings importing the same module were converted;\nthis one was missed, which is precisely the failure mode — a run that looks\naudited. Swept, and no swallowing guard remains: the fifteen other modules\nusing `allow_module_level=True` reach it through `importorskip` or a plain\nGPU skip, neither of which hides a broken import.\n\nLast, the one the review could not reproduce end to end, now reproduced. When\n`/v1/messages` is called without `thinking`, reasoning segments are dropped.\nThat was harmless while an unseeded filter sent most output down the content\nchannel; with seeding correct, a reasoning model stopped at `max_tokens`\nproduces nothing else, and the client got 20 pings, zero delta frames, an\nempty text block and `stop_reason=end_turn` — a wholly empty message where\nmain delivered the text. The withheld reasoning is kept and sent as text if\nit turns out to be all there was. Answering with the model's working out is\nworse than answering properly and better than answering nothing.\n\nThree tests pin the shape that decision reads: an untouched `AnthropicBlocks`\nreports `index == 0`, a delivered block advances it, and opening a block\nwithout delivering does not — the endpoint opens a trailing text block before\nit checks, so the third is the one that matters.\n\nFull suite 2571 passed, same six pre-existing failures. ruff unchanged\nat 1070.\n\n* fix(anthropic): do not separate a reasoning channel nobody asked for\n\n`/v1/messages` without `thinking` built a seeded reasoning filter anyway,\nsplit the output into two channels, and discarded the reasoning one. That was\ninvisible while an unseeded filter sent most output down the content channel.\nWith seeding correct, a reasoning model stopped at `max_tokens` produces only\nreasoning: the client got 20 pings, zero delta frames, an empty text block and\n`stop_reason: end_turn` — a wholly empty message where main delivered text.\n\nThe previous commit answered this by keeping the discarded reasoning and\nsending it as `text` when nothing else had been delivered. That was wrong in\nthe way the request is explicit about: `thinking` off means the client does\nnot want a chain of thought, and handing it one relabelled as the answer\nhonours neither the request nor the format.\n\nSo nothing separates. When `thinking` is off no filter is built, no marker is\nwatched for, and the model's output is the text — markers and all. Three\nproblems go with the premise rather than being handled: nothing is discarded,\nso there is no empty message; nothing is looked for, so nothing is held back;\nand there is no `</think>` detection, so nothing is truncated at one.\n`_ANTHROPIC_PING_FRAME` and its branch are gone.\n\nThe decision now lives in `anthropic_reasoning_split` and\n`anthropic_reasoning_filter`, called by the non-streaming and streaming paths\nrespectively. Not for tidiness: the endpoint body is an async generator inside\na route handler that no unit test reaches, and an earlier version of these\ntests re-implemented the branch in order to test it — and passed while the\nreal one did the opposite. A mutation putting `separate_reasoning` back inline\nstill passed every behavioural test after extraction, so there is also a\nsource check that each helper is called and not merely defined. Both mutations\nnow fail.\n\n`stop_reason` is separate and pre-existing: it was the constant `end_turn` on\nthe streaming path and the engine's own reason was never read, so a response\ncut off at `max_tokens` reported a normal ending. The vocabularies already\nline up — `eos`, `max_tokens`, `stop_sequence` — and are now connected;\n`aborted` has no counterpart and keeps the default, the client having already\ngone.\n\nTwo function-local imports of `ReasoningFilter` and `separate_reasoning`\nhoisted to module scope, which the helpers need and which this repo bans\nanyway.\n\nFull suite 2586 passed, same six pre-existing failures. ruff unchanged\nat 1070.\n\n* fix(openai): answer a request's `thinking` in the prompt, and eight review findings\n\nA second review of this branch found fifteen issues. Twelve reproduced when\nrun against the branch; two were wrong about the fix and one was pre-existing.\nThis is all of them, plus the sweep each implied.\n\n**The one that matters, and it undoes the previous commit's answer.**\n`dbea888e4` decided that `thinking` off means the output is delivered as text,\nmarkers and all. It is: the reasoning is then still *in* that text, and the\ntool parser is a second reader of the same bytes. Reproduced -- a model\nreasoning aloud about the syntax (\"...the syntax is `<tool_call>` then\n`<function=NAME>`...\") before making a real call produced a call to a\nnonexistent tool `NAME`, the real call gone, the answer truncated to the\ninside of its own thought.\n\nTying the tool parse to `thinking` would have fixed that and cost more than it\nsaved: `thinking` is absent on most requests, so `tool_use` would have stopped\nworking for most traffic. What both upstreams do instead is answer the field\nwhere it costs nothing -- in the prompt. SGLang's `apply_reasoning_enabled`\nwrites the chat template's own switch so the model emits no reasoning; vLLM has\nno such request field at all, runs its reasoning parser unconditionally, and\nlets `include_reasoning` suppress only the result after the split. Either way\nthe tool parser never sees a chain of thought.\n\nSo: `thinking: disabled` now sets the template switch, and everything\ndownstream is unconditional, exactly as on `/v1/chat/completions`. Three\nproblems go with the premise -- nothing is generated, so nothing is discarded\n(no empty message), nothing is relabelled (no reasoning smuggled as `text`),\nand nothing unseparated reaches the tool parser. The Anthropic path had been\ndropping the request's `thinking` on the floor when rendering the prompt; that\nis the actual root cause the last three commits were each working around.\n\nAn *absent* `thinking` leaves the model's default alone rather than switching\nreasoning off, which is what SGLang keys on too: Anthropic's default is off,\nbut reading absence as \"switch this model's reasoning off\" would silently\nchange what every existing caller gets back.\n\n**Which kwarg carries the switch is asked, not listed.** A template silently\nignores a kwarg it does not read, so a hardcoded name is a no-op that looks\nlike a feature -- and the chat path had one. `merged_kwargs[\"thinking\"]` is\nright for Kimi-K3, which is what its comment says, and a no-op for the entire\nQwen family, whose templates read `enable_thinking`; measured, `thinking=False`\nleft Qwen3.5's `<think>` prefill exactly where it was. `resolve_reasoning_toggle`\nrenders twice and compares, because \"the prompt changed\" is the evidence the\ntemplate read it. Verified on ten models: Qwen3/Qwen3.5 `enable_thinking`,\nKimi-K3 `thinking`, MiniMax-M3 `thinking_mode=\"disabled\"`, DeepSeek-V4\n`thinking_mode=\"chat\"`, and for all six that begin inside the reasoning channel\nthe pair takes the rendered prompt back out of it. gpt-oss and DeepSeek-R1 have\nno switch and are named in the startup log.\n\nCandidates are (name, value) pairs and a refusal continues the search, because\n`thinking_mode` is read by two families with disjoint vocabularies -- MiniMax\nwants \"disabled\" and DeepSeek-V4's Python encoder asserts on anything outside\n{\"chat\", \"thinking\"}. An earlier probe of mine caught that assertion in a bare\n`except Exception` and concluded V4 had no switch at all.\n\n**The seven others.**\n\n- `parse_tool_calls` still ran the detection cascade over the *output* when no\n  format had been resolved, so an answer quoting `<|tool_calls_section_begin|>`\n  lost 30 characters with `stream=false` and arrived whole with `stream=true`.\n  gpt-oss and DeepSeek-R1 both resolve to `None` on this box. The cascade is\n  deleted rather than gated: `_DETECT_ORDER` now has one consumer, the prompt,\n  which is what the docs already claimed.\n\n- A format's `parse` rewrote answers it found no call in. Every one ended in\n  `.strip()`, which the streaming path has nothing to match, so a code-block\n  answer lost its trailing newline on one path only. The rule is now stated on\n  `ToolCallParser.parse` and generated from the registry by the property suite,\n  so a format added later is bound by it without a new case. Kimi-K3 needed a\n  different fix: its channel framing *should* go, but `_strip_k3_framing` also\n  trimmed whitespace, which is position-dependent -- applied to a region when\n  streaming and to the whole answer when not, turning `writes <tok> to` into\n  `writes to` on one path and `writes  to` on the other.\n\n- GLM's tool-name check was narrower than OpenAI's own grammar and ASCII-only,\n  so `7z_extract` and any CJK name were dropped by a bare `continue`, on a\n  Chinese model family.\n\n- Kimi-K3 tested \"did a call parse\" to decide whether a tools section had\n  opened, so a call truncated at `max_tokens` parsed to nothing and its\n  half-written payload was kept and shipped as the answer. A call *prefix*\n  after the marker separates the two cases; a truncated call still has one.\n\n- `template_opens_reasoning_implicitly` read the raw `tokenizer.chat_template`,\n  which is `None` for every model shipping a Python encoder and a `dict` for\n  multi-template tokenizers, where `\"</think>\" in <dict>` silently tests the\n  keys. The review's fix -- render like the sibling probe does -- is wrong, and\n  measurably: an end marker is what a template does with a *reply*, so it never\n  reaches a fresh prompt. Qwen3.5's source carries both markers, its rendered\n  prompt only the opener, and Qwen3-8B's neither. Reading a render would answer\n  False for every model alive. `chat_template_source` reads the source and\n  handles all three shapes.\n\n- `--tool-call-parser` on atomesh shadowed the mesh router's flag of the same\n  name: registering it made `parse_known_args` swallow an argument that had\n  been passing straight through to the Rust CLI, which declares its own with\n  its own vocabulary. Both consumers get it now. The name is also validated\n  before `initialize_engine` rather than inside the service constructor, so a\n  typo no longer costs a full model load.\n\n- `stop_reason` was wired into the streaming generator only, so the same\n  response reported `max_tokens` with `stream=true` and `end_turn` with\n  `stream=false`. Not routed through `_normalize_finish_reason`, which maps\n  into OpenAI's vocabulary and shares no member with these keys; chaining them\n  would send every reason to the default. `stop_<token_id>` is its own case --\n  a stop token fired, which is Anthropic's `stop_sequence`.\n\n- `MarkerScanner` ran `frozenset.intersection(buf)`, which hashes every\n  character, where `any(c in buf ...)` is a C substring search: 2.9 us against\n  0.12 us on 900 chars, once per token per stream. The suffix sweep re-sliced\n  every marker at every length. Both fixed by a per-marker-set plan computed\n  once and cached, and `feed` is 1.2-5.3x faster with `__init__` *cheaper* than\n  before (864 ns -> 300 ns) because the sort is cached too. `reasoning`'s\n  `_hold_back_len` had taken the sweep and none of the first-character reject;\n  it delegates now.\n\n**Two corrections to the review.** `tool_choice=\"none\"` does silently delete a\ntool-call span, but `git blame` puts it in #489/#1727 -- pre-existing, and left\nfor its own change. And the atomesh flag's blast radius was overstated: the\n`--tool-call-parser deepseekv4` in `recipes/` and `.github/` are SGLang's own\nlaunch args and never reach `parse_standalone_args`.\n\nEvery fix here was checked against a mutation restoring the behaviour it\nreplaces, 17 of them, re-run after formatting because a reflow turns a\n`.replace()` into a silent no-op.\n\nFull suite 2739 passed, same six pre-existing failures (EPLB dispatch x4,\ndspark x2). Entrypoints 533 -> 602. ruff unchanged at 1070.\n\nKnown gap, not addressed: atomesh's standalone service renders chat templates\nwithout ever threading `thinking` through. That is a missing feature rather\nthan a regression -- it never had the mechanism.\n\n* perf(openai): one copy of the read-ahead loop, and one of the tool-event dispatch\n\nA read of this branch's own diff for the two things it kept telling other code\nto do: say a thing once, and measure before believing it.\n\n**Four copies removed, all of them mine or made reachable by mine.**\n\n`marker_scanner`'s module docstring says asking this question in more than one\nplace is how the answers drift apart, and then the module asked it twice --\n`held_suffix_len` for callers holding their own buffer, and a method on the\nscanner for its own. One `_suffix_len` now, called by both.\n\nThe Anthropic streaming endpoint dispatched tool-parser events to blocks in\ntwenty-two lines, written out once for `process` and once for `flush`. That is\nthe hazard `AnthropicBlocks` was extracted to remove one level up, and it was\nalso untestable where it sat: the endpoint body is an async generator inside a\nroute handler no unit test reaches. `tool_event_frames` is a plain generator\nbecause `yield from` is a syntax error inside an async one, and whether a call\nstarted is read off the events by `starts_a_tool_call` for the same reason.\n\n`KimiParser` had grown its own lazy scanner build with the marker written out\na second time instead of read from `START_MARKERS` -- the hand-kept copy this\nbranch removed everywhere else. `_scanner` moves to the base class, which is\nwhere the declaration it reads already lives.\n\n`reasoning._hold_back_len` had become a one-line pass-through that only\nrenamed `held_suffix_len`. The rename was the thing that let the two sides\ndrift; the call sites use the real name.\n\n**Faster, measured on a whole response and not on one function.**\n\nAlternating arms, three rounds each, reasoning filter into tool parser at\nfour-character tokens: 1579 -> 1383 ns/token on plain prose, 1652 -> 1537 on\nan answer ending in a tool call. Zero overlap between arms.\n\nThree changes get there. `_plan_for` is cached on the spelling as well as the\nset, because the callers that ask once per token always pass the same module\nconstant and `sorted(set(...))` was 148 ns of the 193 it took to answer.\n`_suffix_len` rejects on one substring search over the last `longest - 1`\nbytes, since nothing can be held unless the tail *starts* a marker -- and that\nreject is a bet, not a free win: 2.4x when it fires against 1.3x slower when\nit does not, stated in the docstring because a reader deciding whether to keep\nit needs both halves. And the reasoning path gets the reject at all, which it\nhad gone without while running once per token on every stream.\n\nThe method matters more than the numbers. A single-function micro-benchmark\nsaid this change was 3.2x faster; one cross-process run of the real pipeline\nsaid it was 4.6x *slower*; alternating the arms in one process showed a\nreproducible 7-12% win. The first two were both measuring the wrong thing, and\nonly the third has arms that do not overlap.\n\n**A gap in the tests, older than this branch.**\n\nEvery shape in the streaming property corpus is a *non*-call -- text that\nmerely looks like one. So nothing ever drove a real tool call through the\nstreaming facade, and pointing every parser's scanner at another format's\nmarker broke tool calls on four formats with all 606 tests still green. That\nmutation is now caught.\n\n`REAL_CALLS` holds one real call per registered format in that format's own\nsyntax, and `test_every_format_has_a_call` fails when a format joins the\nregistry without one. Written out rather than generated: a call's payload is\nthe one thing each format spells differently, so this is auto-*detecting*\nrather than auto-generating, the same shape as\n`test_every_registered_parser_declares_its_markers` next to it.\n\nConsidered and not done: the six copies of `(content.strip() if tool_calls\nelse text)`. Collapsing them into a base-class template method needs an opt-out\nflag for Kimi-K3, which legitimately rewrites a no-call answer, plus a rename\nof `parse` to `_parse` in six files -- an exception flag and six renames to\nsave six short expressions. The rule they implement is stated once on\n`ToolCallParser.parse` and enforced across the registry by the property suite,\nso the \"a new format will forget\" argument is already covered.\n\nFull suite 2762 passed, same six pre-existing failures. 19 mutations, all\ncaught, including two new ones for the dispatch and the scanner. ruff\nunchanged at 1070.\n\n* perf(openai): send what the client can act on as soon as it exists\n\nThree things, one question: when does a streaming client actually hear\nsomething. The correctness of this pipeline was settled over the previous\ncommits; none of the below changes what is delivered, only when.\n\n**Kimi-K3 was not streaming at all.** Every K3 answer opens with\n`<|open|>response<|sep|>`, which is one of the five markers it declares, and\nthe facade reads any declared marker as \"the region has opened, the rest\nbelongs to the format\". So the whole body was buffered to end of stream --\nmeasured, 324 of 324 characters in one frame. That is the common path for the\nmodel, not an edge case.\n\n`START_MARKERS` had been answering two questions. \"Which literals must not be\nsplit across a chunk boundary\" is one; \"which of them hand the stream over\" is\nthe other, and for five formats they have the same answer, which is why nobody\nnoticed. `opens_region` asks the second one separately; only K3 overrides it,\nand only for the three markers that are channel framing rather than a call.\n\n**The silence watchdog could not see the silence it was built for.**\n`StreamOutputCollector.get` is where a stream waits for the engine, but the\nreasoning read-ahead and the tool-call read-ahead sit between it and the\nsocket, and while either withholds, `get` keeps waking on every token.\nMeasured: an answer quoting a tool marker fed 126 tokens, sent the client 6\nframes, and the gauge read zero.\n\nMoved to the frame -- `_client_stream` times the gap before each yield. That\nalso retired the \"ignore the first wait\" rule, which existed because at the\ncollector the first wait is admission and prefill and would have made the\ngauge a queue-depth proxy `atom:requests_waiting` already provides; out here\nthe opening frame goes out immediately, so every gap after it is real. And it\ncovers the Anthropic endpoint, which `_logged_stream` never wrapped: the name\nwas the bug, since it wrapped what wanted logging rather than what wanted\nwatching.\n\n**The tool's name no longer waits for its arguments.** A region is buffered\nuntil it closes, so on a 20 KB file write the client learned *which* tool was\nbeing called after 5030 of 5040 tokens. Every format carries the name in its\nopener; `peek_name` is one regex each, and across all six the name now lands\nat chunk 11-21 instead of 225-248, independent of payload size.\n\nOnly for a name the request declared in `tools`. That check is what makes an\nearly name safe -- it cannot be retracted, and an answer quoting\n`<tool_call><function=NAME>` opens a region too. SGLang's cursor parsers\nannounce with no such check and will emit a call named after whatever follows\nthe tag; this branch spent a commit removing exactly that.\n\nArguments still wait for the region to close. SGLang streams those as JSON\nfragments and a truncated response then leaves the client holding an\nunterminated object. Taking only the name keeps one new failure mode instead\nof two, and it is the part a client can act on.\n\nThat one failure mode had to be defused first, and it is why\n`starts_a_tool_call` is now `completes_a_tool_call`. `finish_reason` came from\nthe *name* event, so a response cut off mid-call would have told the client it\nhad a tool to run. A call is made when its arguments exist; six consumers now\nkey on that. The change is inert until something announces early -- every\nparser emits name and arguments together otherwise -- which is what makes it\nsafe to land in the same commit.\n\n**Two of these were found by a mutation that the tests let through, and one\nguard here prevented nothing.**\n\nWiring Kimi to announce produced two `tool_call_start` events for one call.\nThe cause was single: `_drain_entries` builds that event inline rather than\nthrough `_emit_call`, because its id and index come off the wire, so the\n\"already announced?\" check never ran -- one more hand-kept copy of a thing\nthis branch keeps consolidating. It is `_start_event` now, shared.\n\nWhile diagnosing that I also added an `_announce_used` flag against a second\ndouble-announce, wrote a comment stating that failure as fact, and did not go\nback to check once the real cause was fixed. Reverting the flag: 708 tests\npass. Constructing the shape it claimed to prevent -- two calls in one Kimi\nsection, where the buffer could still show a name after one has been drained\n-- gives byte-identical output either way, because `_drain_entries` consumes\nthe entry from the buffer. The flag is gone. A guard is justified by its\nfailure being reachable, not by nothing breaking after it is added.\n\nThe property tests needed two corrections of the same kind. \"The name arrived\nat flush\" is not \"the name was not announced early\": Kimi emits a call when\nits entry closes, which is before flush, so that judged a correct parser\nwrong. \"The name and the arguments are adjacent in the event list\" is not it\neither: the payload between them produces no events, so they are adjacent on\nboth arms and every case passed. Chunk index is the only thing that can see\nthe difference.\n\nAlso here: a real tool call per registered format, generated into the\nstreaming corpus, because every shape in it was a *non*-call. Pointing every\nparser's scanner at another format's marker broke tool calls on four formats\nwith all 606 tests green.\n\nFull suite 2845 passed, same six pre-existing failures. Entrypoints 602 -> 708.\n28 mutations, all caught. ruff unchanged at 1070.\n\n* fix(openai): announce a tool's name early only when it is safe to\n\nFifteen findings from a review of this branch, verified by running each\none before fixing it. Together in one commit because the first two are\nwhat the rest are: the early-name announcement introduced in\n`0aad7beff` was under-gated, and the formats disagreed about what\n`START_MARKERS` meant.\n\nTwo of them broke ordinary answers:\n\n  - GLM's peek regex required `<arg_key>`, so a zero-argument call was\n    skipped and the *second* call's name was announced for the first.\n    The parse then disagreed with the announcement and `_start_event`\n    raised, killing the stream mid-answer. The regex now accepts both\n    call shapes.\n  - Kimi's state 1 dropped the section body and moved to a state that\n    swallowed everything after it: a 4-character-chunked answer\n    delivered 26 of 135 characters. It now keeps what it did not parse\n    and returns to state 0.\n\nTwo were quadratic or unbounded: `announce` re-ran the format's regex\nover the whole region on every chunk (3.0 -> 9.8 -> 36 -> 137 ms across\n2k/4k/8k/16k tokens -- the shape `marker_scanner` exists to retire, put\nback one layer up), now bounded to a 256-byte window with an exhaustion\nlatch, 8.2 ms at 16k; and `chat_template_source` read ATOM's own source\nrather than the model's 27852-byte encoder.\n\nThe rest, each with a test that fails without the fix:\n\n  - Prose that merely quotes `<function=NAME>` was salvaged into a\n    phantom call. The unclosed branch now requires both a declared name\n    and the format's own next structural token.\n  - Kimi-K2 announced every call at index 0 -- its index and id come off\n    the wire, so it cannot peek. It no longer announces.\n  - Anthropic emitted a `tool_use` block with no id and no name when\n    arguments arrived without a start.\n  - Kimi-K3 leaked four framing markers into content, and parsed its\n    arguments twice because `parse`'s cut and `opens_region` disagreed\n    about which marker opens a region.\n  - A zero-argument tool reported `finish_reason: stop`.\n  - The silence watchdog timed queueing again, contradicting the commit\n    that removed it. `FrameWait` now takes `armed`.\n  - `glm.detect` claimed Hermes templates; it now keys on `<arg_key>`,\n    and Qwen3-8B honestly resolves to no parser.\n  - The reasoning toggle was resolved for \"off\" and hardcoded for \"on\".\n    The table is now `(name, off_value, on_value)` and both directions\n    go through the resolved name.\n  - atomesh forwarded unknown parser names to the router and dropped\n    ATOM's own; the two vocabularies now coexist.\n  - `RUF059` at test_tool_parser.py:118 (CI-blocking).\n\nTwo of the guard tests written for earlier fixes were vacuous -- they\nasserted a source literal was absent, and the mutation that restores\nthe bug does not restore the literal. Both are now behavioural, with\nan AST check for the shape rather than the spelling.\n\n836 entrypoints tests (from 708); 2973 passed overall with the six\npre-existing GPU failures; ruff 1069, one below the baseline.\n\n* fix(openai): one rule per question, where two were being answered separately\n\nFive findings from the last review, and three problems that predate it. They\nare one commit because they are one shape: a rule written down in one place\nand then written again, differently, somewhere else.\n\n**`tool_choice: \"none\"` deleted the answer instead of suppressing the call.**\nEnforced at the twelve places an event is *sent*, across two endpoints, while\nthe parser went on consuming the region -- so a 95-character answer reached\nthe client as its first six, no event, `finish_reason: stop`. The rule moves\nto the one place the parser is chosen, which is also the correct reading: the\nrequest said this cannot be a call, so it is prose. `/v1/messages` reads the\nfield too now; it parsed `tool_choice` off the request and used it nowhere, so\na client that forbade tool calls got `tool_use` blocks anyway.\n\n**`peek_name` and `parse` disagreed about what a call looks like.** Each\nformat wrote the rule twice -- a follower set in a peek regex, a truncation\ntest in `parse` -- and four of five drifted. Qwen's peek accepted\n`</tool_call>`, which closes the *outer* wrapper and leaves the `<function=`\nblock open, so `parse` read the same bytes as prose and a name went out for a\ncall that never came: `arguments: \"\"` on the OpenAI path, which every agent\nloop hands to `json.loads`, and on `/v1/messages` a syntactically complete\n`tool_use` block a client cannot tell from a real zero-argument call. Each\nformat now keeps one tuple of what may follow the name and both callers test\nagainst it. `peek_name` takes `tools` for the same reason `parse` does:\nMiniMax names a parameter by its own tag, so `<city>` and `<br>` are the same\nshape without the schema.\n\n**The reasoning split diverged from the stream, twice.** `</think>` was\nmatched only at position 0, so a model that answers, opens a `<think>` block\nand answers again had it extracted when streamed and handed over as literal\ntags with the chain of thought in `content` when not. And both halves were\n`.strip()`ed -- which is the trailing-newline bug `ToolCallParser.parse`\nalready documents, one stage earlier. A model writes `</think>\\n\\nThe answer.`\nand `stream=true` delivers `\"\\n\\nThe answer.\"` at every real chunk size while\n`stream=false` delivered `\"The answer.\"`. Measured over 12544 (dialect, shape,\nchunking) comparisons: 50% byte-agreement on content before, 100% after. The\nfilter's own `lstrip(\"\\n\")` went with it -- it saw only what happened to be\nbuffered when the marker arrived, so there was no chunk-invariant behaviour\nthere for the other path to match.\n\n**A marker that is a prefix of another can change the handover.** Longest-first\nsettles a tie only between markers already complete in the buffer, so which of\na prefix pair fires depends on where the chunk boundary landed -- and `_plan`\nclaimed otherwise. Harmless while both halves agree about opening a region,\nwhich every pair today does; with a synthetic pair that disagrees, one text\nproduced two different answers across six chunk sizes. Guarded at the registry\nrather than fixed in the scanner: the stronger rule costs every such marker a\nwait, and no format needs it yet.\n\n**`--request-log` broke the last frame of every OpenAI stream.** `serving_chat`\ncoalesces finish + usage + `[DONE]` into one send on purpose, and the logger\nran `json.loads` over the whole send. `Extra data:` came out of the generator,\nso `[DONE]` never reached the client. Anthropic frames put `event:` on the\nline above their data and were not logged at all. Frames are split now, and a\npayload that will not parse is logged as text: this is the diagnostic path and\nmust not be why a response fails.\n\n**A buffered region cost what it was squared.** `self.buf += text` on an\n*attribute* is quadratic in CPython -- the instance dict holds a reference, so\nthe in-place path never applies and every chunk copies the whole buffer. A\n128 KB tool call at four characters a chunk: 25.3 ms of event-loop CPU, and\nper-KB cost still climbing. A list and a join, plus a bounded head so\n`announce` never needs the region materialised: 9.8 ms, and flat per KB. The\nsame loop over a *local* string is linear, which is why measuring `s += x`\nfinds nothing.\n\nEvery fix has a test that fails without it, and the mutation harness in\n`/app/logs_claude/` runs 72 arms green. Three guards written along the way\nwere vacuous and had to be rebuilt: two derived their corpus from the code\nunder test, and one keyed on \"did `parse` hand the region back unchanged\",\nwhich is unsound for Kimi-K3 -- it rewrites the content of every answer.\n\n963 entrypoints tests (from 903); 3100 passing overall with the six\npre-existing GPU failures; ruff one below baseline.\n\n* fix(openai): the two halves of a rule, told apart by when they run\n\nFifteen findings from a review of the previous commit. Six are that commit's\nown; nine predate it and sit in code it rewrote.\n\n**A follower has to have arrived.** `peek_name` and `parse` share the test for\n\"is this this format's own next token\", and it accepted a *prefix* -- so `<`,\none character into `<br>`, satisfied `<parameter=`. The same prose announced a\ntool at chunk sizes 1 and 2 and stayed silent at 5, and an announcement is\ndelivered as a dispatchable zero-argument call. The two callers want opposite\nthings and now say which: `parse` runs at end of stream, where a token cut\noff part-way is all there will ever be; `peek_name` runs mid-stream, where a\nprefix means \"not yet\". One function, one `arrived` flag, four copies gone.\n\n**GLM's peek searched past its own first call.** `parse` reads the unclosed\ncase from the first `<tool_call>` to end-of-string, so when that one carries\nno usable name it produces nothing at all, while the peek slid forward and\nannounced a later opener's name -- at every chunk size. The peek is anchored\nto the same opener. The docstring calling GLM \"the one format whose peek and\n`parse` already agreed\" was wrong.\n\n**One call arrived as two `tool_use` blocks with one id.** Carrying the open\ncall across a block close let `delta` re-open, and the first block had no\ninput -- a client iterating content blocks runs `get_weather({})` and then\n`get_weather({\"city\": \"Paris\"})`. Nothing closes a block between the name and\nthe arguments, so surviving a *batch* was all that was ever needed; the\ninterleaved shape is unreachable from any registered parser, measured over\nevery format's real call and every chunking.\n\n**atomesh discarded events it had no room for.** The drain takes `max_items`\nand the build loop `break`ed at that count, after the parser had yielded --\nso at `max_items=1` a tool call lost its arguments permanently, and once\n`has_tool_calls` moved onto the argument event it also reported\n`finish_reason: stop`. Overflow is queued now. Fixing that surfaced a second\none the tests caught: the early return skipped the final chunks, leaving a\ndrained stream with no finish reason, no usage and no `[DONE]`.\n\n**An effort is not an opt-in.** `resolve_thinking` collapsed \"the request said\nnothing\" to `True`, which was harmless while the caller wrote a key no\ntemplate read. Writing the template's real switch -- merged after the server\ndefaults and after the client's own `chat_template_kwargs` -- meant a request\ncarrying only `reasoning_effort` re-enabled reasoning over an operator's\n`--default-chat-template-kwargs '{\"enable_thinking\": false}'`.\n\n**Withheld reasoning now sends a ping.** The suppression branch was a bare\n`continue`, so the socket was silent for the whole chain of thought: on an\nR1-shaped 5019-character trace the first client-visible frame arrived after\n5016 of them.\n\nThe nine that predate it: three streaming paths hardcoded `finish_reason:\n\"stop\"` while `stream=false` reported `length` for the same generation;\n`_split_channel` was three branches where one rule belongs, and the middle one\ndiscarded everything before `<|open|>response<|sep|>` -- a single byte between\nthe two markers deleted the chain of thought from both fields -- while none of\nthe three asked whether a channel had been opened, so any model *quoting* one\nof those tokens lost text; the streaming filter knew only the explicit channel\nclose, so K3's usual answer streamed entirely as `reasoning_content` with\nempty `content`; K3 stripped four token shapes it never declared, MiniMax cut\ncontent at a token its own calls do not contain and did not declare\n`<invoke name=\"`, and Kimi's `parse` dropped the text after a section and the\nmarker an answer ended on.\n\nTwo new properties. Framing agreement is swept per format from **the module's\nown string constants**, not from `START_MARKERS` -- a corpus built from the\ndeclared list cannot contain a token the format strips but never declared,\nwhich is the drift being looked for, and the first version of this guard was\ngreen for exactly that reason. And a follower must have arrived, across chunk\nsizes.\n\nTwo more vacuous guards written and rebuilt along the way, both the same\nmistake as before: one drew its corpus from the code under test, the other\nmutated a shared constant to \"create\" a disagreement that by construction\ncannot exist.\n\n1066 entrypoints tests (from 963); 3203 passing overall with the six\npre-existing GPU failures; ruff at the previous commit's baseline; the\nmutation harness in `/app/logs_claude/` runs 86 arms green.\n\n* perf(openai): stop Kimi paying for its buffer twice on every chunk\n\nThe sweep that put the buffered formats on a list accumulator missed this\none: `KimiParser` is not a `BufferedMarkerParser` -- its token format is\nself-delimiting, so it drains per completed entry and implements `process`\nitself -- and it kept `self.buf += text`. On an attribute that is quadratic;\nit also re-scanned the whole buffer for a section end on every chunk, which\nis a second factor on top.\n\nMeasured at four characters a chunk, against Qwen's shape for the same\npayload:\n\n     payload    before     after     qwen\n       16 KB     2.9 ms    2.0 ms    1.3 ms\n       32 KB    12.4       3.8       2.5\n       64 KB    97.0       7.3       4.9\n      128 KB   427.8      15.0       9.9\n       ms/KB   0.181 -> 3.342     0.117 flat\n\n428 ms is the event loop, so it is every concurrent stream, not one.\n\nTwo changes, and the second is what removes the rescan: the region goes into\n`Region`, and it is materialised only when a chunk carries one of the two\nmarkers that can end an entry or the section -- with a tail so a marker split\nacross the boundary still counts. Until one arrives there is nothing in the\nbuffer to look at. `flush` takes whatever `process` never examined, because\nat end of stream there is nothing more coming.\n\nThe complexity property now covers both accumulators. Its first Kimi arm did\nnot catch the regression: the mutation left the lines that hand the remainder\nback, so the buffer never actually grew -- a revert that reverts nothing. The\narm that does catch it removes the laziness instead.\n\nTwo things this review looked at and left alone, with the numbers, so the\nnext person does not re-derive them:\n\n`ReasoningFilter`'s two `self.buf += text` sites read like the same bug and\nare not -- both branches drain to at most a marker's length every chunk, so\nthe concatenation is on a short string. Measured flat at 0.202 and 0.222\nms/KB from 16 KB to 128 KB. `+=` on an attribute is quadratic when the buffer\n*grows*, which is the part a grep cannot see.\n\nA fast path for plain prose in state 0 -- the common case allocates three\ntimes where once would do -- measures 0.197 -> 0.166 ms/KB, 16% of that stage\nand 8% of the pipeline. Declined: the pipeline is ~1.5 us/token against a\nfrontend whose wave-boundary CPU is measured to go elsewhere, so this is\n0.1% of it, and it buys that by adding a third place that knows what a marker\nlooks like.\n\n1068 entrypoints tests; 3205 passing overall with the six pre-existing GPU\nfailures; 87 mutation arms green.\n\n* refactor(openai): one reader per wire format, for both delivery modes\n\nThree rounds of review on this branch found fifteen defects each, and about\nforty percent of every round was introduced by the round before it. That rate\nis the finding. The cause is that a tool-call format was read twice -- a\nclassmethod `parse` over a complete output, and a `process`/`flush` state\nmachine of its own -- and both had to decide where content ends, whether an\nunclosed tag is a call, what a region that parses to nothing means, and which\nbytes are framing. Six formats, two copies, four rules: forty-eight places for\none answer, and the reviews kept finding them disagreeing.\n\nSo the second reader is gone rather than corrected. `stream=false` is\n`read_whole`, which is the streaming engine over a single chunk. The two modes\ncannot answer differently because there is nothing left to differ.\n\nA format now declares only what is particular to it -- `START_MARKERS`,\n`opens_region`, `CALL_OPENERS`/`CALL_CLOSERS`/`CALL_FILLERS`,\n`REGION_END_MARKERS`, `RECOGNISES_A_CALL_IN_PROGRESS` -- and implements one\nmethod, `parse_region(region, tools, *, at_end) -> RegionParse(calls, begins,\nconsumed)`. It holds no state; the engine does. `begins` and `consumed`\nbracket the markup, so a region is accounted for byte by byte and neither the\nsentence before a call nor the one after it can be swallowed by a format that\nforgot to return it. `ToolCallStreamParser` owns everything else: reading\nahead, releasing content, dropping framing, \"a start marker is not a promise\",\nstamping call indices, and handing back the answer that follows.\n\n`peek_name` is gone too. The early name is the first call of `parse_region`\nover the bytes so far, with `at_end=False` -- same function, same enumeration,\nthe second run seeing a superset of the first's bytes. `at_end` is the only\ndifference between the two moments and it is now the only place that\ndifference is written. Five formats had a peek regex of their own and four\ndisagreed with their own parse; the last one skipped a self-closing\n`<invoke name=\"x\"/>` its parse returned first, putting three tool calls on the\n`/v1/messages` wire for a response containing two.\n\nThe reasoning half is the same shape. `resolve_dialect` picks one dialect at\nstartup, from the chat template's source *and* its rendered probe, and\n`ReasoningChannel` carries it with `starts_open` and one accessor per delivery\nmode. It used to be decided twice per response and differently each time: the\nnon-streaming split tried every dialect in order, the streaming filter carried\nnone and closed on the union of all their end markers.\n\nWhat that fixes, each measured before and after:\n\n  text written after a tool call            deleted on both paths, five of six formats\n  a second Kimi section                     lost, and its raw tokens shown as content\n  Kimi's per-section wire index             two calls merged into one by any index-keyed client\n  MiniMax prose mentioning `<invoke`        37 characters deleted, stream=false only\n  `tool_choice: \"none\"`                     K3's channel tokens leaked to the client\n  a `<think>` model quoting a K3 token      24 characters of the answer filed as reasoning\n  a thinking block inside a tool call       `tool_use` with `input: {}`, `stop_reason: tool_use`\n  an announced name on /v1/messages         a complete zero-argument call the model never made\n  a thinking-only Anthropic reply           no text block at all\n  atomesh's queued deltas                   unreachable past the terminal chunks\n  atomesh completions                       `stop` for a response cut off at `max_tokens`\n  a template control on a Python encoder    HTTP 500 on DeepSeek-V4 and Kimi-K3\n  `_json_safe`                              every non-streaming atomesh response, HTTP 500\n  Kimi-K3's reasoning channel               whole answer as `reasoning_content`, `content` empty\n  a request that turned thinking off        an ordinary answer returned as reasoning\n  a quoted call opener before a real call   one call named after the placeholder, the real one lost\n  a call cut off at `max_tokens`            `tool_calls`, so the client ran it with half its arguments\n\nSweeping GLM's non-nesting guard to the other four also removed a pre-existing\nquadratic: a `write_file` whose content is HTML costs 1078 ms at 32 KB before\nand 1.4 ms after, in the request coroutine.\n\nOne thing came out that went in last round. `_gave_up_on_region` released a\nregion that had produced nothing after 1 KB, to stop an answer *about* tool\ncalls being withheld to end of stream. It rests on acceptance being monotone\nin how many bytes have arrived, and that is false: MiniMax gates its\nin-progress test on the first tag being in the declared schema, and DSML's\nwrapper-less and direct-JSON branches match no prefix at all -- so real calls\nover 1 KB were delivered as raw text with `finish_reason: stop` on three of\nsix formats. It was also quadratic,…",
          "timestamp": "2026-08-23T14:34:11Z",
          "url": "https://github.com/ROCm/ATOM/commit/56d5565bdf2f5ccbfd5cf2f5ed9e43ee52e050b6"
        },
        "date": 1787503137789,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32650699543 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9477 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32650699543 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.18,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32650699543 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.99,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7589,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32650699543 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7566 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8832,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32650699543 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608221457 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.348 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "honglie",
            "username": "yhl-amd",
            "email": "hyi@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "b8dcfe09535b0e02752409730a3a638e13d47f7d",
          "message": "fix(engine): include DP dummies in staging lifetime (#1993)\n\n* fix(offload): support DSV4 FP4 indexer pages\n\n* fix(engine): include DP dummies in staging lifetime",
          "timestamp": "2026-08-24T15:42:16Z",
          "url": "https://github.com/ROCm/ATOM/commit/b8dcfe09535b0e02752409730a3a638e13d47f7d"
        },
        "date": 1787589952925,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32749651947 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608241610 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32749651947 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608241610 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.12,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32749651947 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608241610 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7536,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32749651947 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608241610 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7521 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8939,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32749651947 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608241610 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3821 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4e0848dcdf94f3d4be0c1e3ce51db99bc93f8b8c",
          "message": "[fix](dspark): keep Kimi-K3 KDA out of the piecewise cudagraph (#2004)\n\nServing Kimi-K3 with a DSpark drafter died during capture with \"HIP error:\noperation not permitted when stream is capturing\".\n\nDSpark makes a capture batch carry 1 + num_spec tokens per request, which\ndecode_threshold=1 reads as prefill, so capture takes the chunked KDA path.\nThat path builds chunk_indices from the batch's own cu_seqlens via a host\nreadback -- illegal mid-capture, and frozen into every replay if the read is\ndodged. Plain K3 has one token per request, is classified as decode, and\nnever reaches it.\n\nMark the mixer with @eager_break_during_capture so it runs eagerly and is\nre-executed per replay against live metadata, matching vLLM's own Kimi GDN\nlinear attention. The decorator rejects ops returning a fresh tensor -- its\naddress moves each replay and breaks downstream segments -- so the plugin\nregisters its own write-into-output op rather than widening the shared one,\nleaving the native ATOM and SGLang paths untouched.\n\nFull decode graphs are unaffected: they reach the builder through\nbuild_for_cudagraph_capture, which synthesises the draft counts and lands on\nthe fused spec path, so KDA stays inside those graphs.\n\nAlso drops DCP from the Kimi-K3 CI entry -- vLLM rejects it outright for this\nmodel in config/speculative.py, so the entry could never start -- and moves\nextra_args after the harness defaults so an entry can override them.\n\ngsm8k 5-shot, TP8, N=7: 0.9522 flexible / 0.9515 strict, against 0.9553 /\n0.9560 for plain K3; draft acceptance 48.5%.\n\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-08-25T09:19:20Z",
          "url": "https://github.com/ROCm/ATOM/commit/4e0848dcdf94f3d4be0c1e3ce51db99bc93f8b8c"
        },
        "date": 1787676150239,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32870878654 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608251555 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32870878654 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608251555 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.18,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32870878654 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608251555 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.99,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8764,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32870878654 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608251555 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3662 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "carlushuang",
            "username": "carlushuang",
            "email": "carlus.huang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ae38bd9ca40e3d92c293cc421d72bd9f81cbc0c2",
          "message": "[atom] Add diffusion subsystem and MiniMax-H3 video+audio generation (#1836)\n\n* [atom] Add diffusion subsystem and MiniMax-H3 video+audio generation\n\nATOM has been an autoregressive LLM engine: registry keyed on *ForCausalLM,\nprefill/decode with a KV cache and a BlockManager. A denoise loop shares\nalmost none of that -- no KV cache, one fixed N-step loop per job instead of\ncontinuous batching, minutes per request instead of milliseconds per token,\nfour heterogeneous networks instead of one, and sequence parallelism across a\n*single* request rather than tensor parallelism over a replicated batch.\n\nSo this adds `atom/diffusion/` as a sibling subsystem rather than extending\n`atom/model_engine/`, with MiniMax-H3 as its first model.\n\n    atom/diffusion/\n      config.py request.py            DiffusionConfig / DiffusionJob\n      stages/ pipelines/              stage contracts + ComposedPipeline\n      distributed/ulysses.py          sequence-parallel all-to-all\n      layers/attention/               asm | triton | sdpa varlen FMHA\n      models/                         DiT, VAEs, text encoder, scheduler\n      engine/                         scheduler, runner, ZMQ workers, engine\n      entrypoints/                    async /v1/videos server\n      postprocess/mux.py              H.264 + AAC stereo MP4\n\nEverything outside `atom/diffusion/` is additive: a `[diffusion]` extra for\nPyAV/Pillow/torchaudio, those same test deps in pre-checks CI, the subsystem in\nCLAUDE.md's index, and recipes/MiniMax-H3.md. No existing behaviour changes.\n\nAll three MiniMax-H3 tasks are validated against the upstream sglang reference\non 4x MI308X (gfx942), same seed, Triton attention:\n\n    task     packed seq   conditioning                    PSNR      SSIM\n    t2va         37,760   --                            41.48 dB   0.963\n    fl2va        39,808   1,008 keyframe rows           40.66 dB   0.970\n    ref2va       52,544   7,168 image + 414 audio rows  41.52 dB   0.969\n\nComponent-level, all measured rather than asserted: DiT forward at steps 0 and\n45 bit-exact (max_rel_err 0.000e+00), 535/535 weights, packed layouts\nvalue-exact for all three tasks including the fp64 position grid, 45 steps of\nthe full loop bit-exact, fl2va conditioning rows to mean |diff| 5.4e-7. The\n~41 dB residual is H.264 re-encode loss between two independently encoded\nvideos.\n\nServing is asynchronous by contract, because the work is: POST /v1/videos\nreturns a job id in milliseconds while the generation runs for minutes.\nWorkers are spawned per rank behind ZMQ; a request fans out to every rank\nbecause Ulysses is collective, and only rank 0 -- which decodes and muxes --\nreplies. Admission rejects with 429 past the queue cap rather than queueing:\nwith 4-minute jobs an unbounded queue is an unbounded invisible wait. t2va and\nfl2va were both driven end to end over HTTP on 4 GPUs, including clean shutdown\nwith no stranded VRAM.\n\nMemory is the one place the design had to change on contact: the 67 GB Qwen3-VL\ntext encoder is staged in host memory and moved onto the device only for the\nencode it performs once per request. Left resident alongside the DiT it\noverflows a 192 GB card -- the first served request died with 182 GiB\nallocated.\n\nFour ROCm-specific traps worth naming, all found the hard way:\n\n* `tensor.is_cuda` is True for HIP tensors. Upstream gates three CUDA-only JIT\n  kernels on it and each is fatal under hipcc even though the correct eager\n  fallback is the next statement.\n* Attention must dispatch on `q.device.type`, not on whether aiter imports --\n  aiter imports fine in a CPU-only process and then dies inside the kernel.\n* The video VAE emits ImageNet-normalized pixels; decode must finish with the\n  checkpoint's transform_rev. Skipping it is invisible to every structural\n  check and costs ~22 dB.\n* Do not copy upstream's USE_AITER_GFX942 Triton fallback as a default: the\n  ASM varlen path matches the tuned fixed-length kernel here (124.0 vs 123.9\n  TFLOP/s), so the workaround costs ~20% for nothing. Triton stays selectable\n  because it is the only backend that reproduces the reference bit-for-bit.\n\n247 CPU-only tests (no GPU, no AITER), black and ruff clean. Recipe in\nrecipes/MiniMax-H3.md.\n\n* [atom] Condense diffusion docstrings and comments\n\nThe subsystem's total prose volume was in line with the repo (0.30 vs 0.25\nprose/code) but its composition was not: 2.7 docstring lines per comment line\nagainst the repo's 0.9, i.e. long narrative docstrings explaining rationale and\nhistory where a contract would do.\n\nCuts 211 prose lines, almost all from module docstrings and multi-line comment\nblocks, bringing prose/code to 0.25. Kept: measured constants, the ROCm traps,\nthe RNG contracts, and anything a reader would otherwise have to re-derive.\n\nAlso fixes a docstring that had gone stale -- pipelines/minimax_h3 still said\nref2va was refused rather than implemented.\n\n* [atom] Restructure atom/diffusion to be model-major\n\nThe layout mirrored sglang's `multimodal_gen/runtime/`, which groups by\ncomponent type (dits/, vaes/, encoders/, schedulers/). That is right for a repo\nhosting ~30 models that share components; with one model it only fragments.\nMeasured before this change:\n\n* 65% of the subsystem (4,433 of 6,845 lines) was MiniMax-H3, spread across\n  seven directories, so adding a second model would touch all seven;\n* `stages/` contained **zero** PipelineStage subclasses -- all eight lived in\n  `pipelines/minimax_h3.py`, and the 2,155 lines under `stages/minimax_h3/`\n  were a pure-function library. The name was simply false;\n* eight of sixteen directories held exactly one file, and `layers/` held none\n  (a directory containing a directory containing one file);\n* `models/loader.py` was fake-generic: 99 lines, one H3 function, importing\n  from `models/dits/minimax_h3` -- a shared layer depending on a model.\n\nNow the framework sits at the top level and each model is one package:\n\n    atom/diffusion/\n      config.py request.py pipeline.py attention.py ulysses.py mux.py\n      engine/ entrypoints/ examples/\n      models/minimax_h3/   arch, dit, vae, text_encoder, scheduler, loader,\n                           pipeline (with its stages), and the H3 helpers\n\nSixteen directories become six, every single-file directory is gone, the stages\nlive with the pipeline that runs them, and the loader is honestly H3-specific.\nThis also matches ATOM's own convention -- `atom/models/` is one file per model\nfamily, not a split by layer type.\n\nThe cost is losing path-parity with sglang, which made side-by-side diffing of\nported files easy. Judged not worth seven directories per model.\n\nPure relocation: no behaviour change, no signature change beyond\n`stages/base.py` and `pipelines/base.py` merging into `pipeline.py` (they were\nmutually dependent). 247 tests pass and the server's pipeline path resolves and\nconstructs.\n\nA component graduates out of a model package into the shared layer when a\nsecond model uses it, not in anticipation.\n\n* [atom] Decode the video VAE in bf16 (3.3x faster, parity unchanged)\n\nDecode took 91.8 s against 486 s of denoise -- a sixth of the request, never\nnoticed because every parity run measured pixels rather than time.\n\nThe first guess was wrong. Poor MIOpen Conv3d is a known ROCm problem, so\nCausalConv3d looked like the obvious suspect; profiling says convolution is\n**0.0%** of decode. H3's video VAE is\ntransformer-based, not a CNN: 39.7% of decode is `aten::addmm` and 6.3% is\nattention. The checkpoint ships fp32 weights, so we were running 69 s of fp32\nGEMMs.\n\nMeasured at 1344x768x124f:\n\n    fp32   88.4 s\n    bf16   24.4 s          agreeing to 51.4 dB, mean |diff| 0.49/255\n\n51 dB is an order of magnitude inside the 41 dB bar the pipeline is validated\nat -- that bar is set by H.264 re-encode loss between two independently encoded\nvideos, not by the VAE.\n\nEnd to end on the captured t2va state, Triton attention, against the same\ngolden:\n\n                    decode     PSNR       SSIM\n    fp32 (before)   91.8 s     41.48 dB   0.963\n    bf16 (after)    27.8 s     41.47 dB   0.9633\n\nSo 64 seconds off a 585 s served request -- 11% -- for no measurable quality\nchange. Encode still runs fp32: that is the reference's recipe and the\nposterior is sampled there.\n\n* [atom] Stop copying the text encoder back to host (12.7 s -> 1.0 s per request)\n\nStaging the 50 GiB encoder off the GPU is what makes a 4-GPU replica fit, but\nthe way it was written cost 12.7 s of every request: 5.0 s to upload and 7.7 s\nto copy back, both through pageable memory.\n\nThe copy back is pure waste. Weights are read-only under inference, so the host\ncopy is already authoritative -- releasing only has to drop the device copy and\nrestore the pointers. Pinning the host side at load then makes the upload a DMA.\n\n    before   H2D 5.01 s + D2H 7.71 s  = 12.72 s per request\n    after    upload 0.99 s + release 0.02 s = 1.02 s per request\n\nPinning (~11 s) happens once in load_components rather than lazily, so no\nrequest pays it. Verified the rows are bit-identical across three stagings and\nthe encoder returns to the host each time.\n\nt2va at Ulysses-4 is now ~476 s end to end: ~23 s text encode, 1.0 s\nstaging, 424.7 s denoise, 27.7 s decode.\n\n* [atom] Skip the padding segment in attention (-30 s, output identical)\n\nThe packed sequence rounds up to a 64-row boundary and hands the leftover rows\nto attention as a second segment: `cu_seqlens = [0, 37736, 37760]`, where the\ntail is 24 rows of pure alignment padding whose output is discarded.\n\nThat is not free. rocprofv3 gives the ASM kernel's grid as\n`(heads, num_segments, ceil(max_seqlen / 256))` -- 512 threads per workgroup,\nBLOCK_M 256:\n\n    1 segment    grid (7168, 1, 148)  -> 14 x 1 x 148 = 2,072 workgroups\n    2 segments   grid (7168, 2, 148)  -> 14 x 2 x 148 = 4,144 workgroups\n\nZ is sized from `max_seqlen`, not from each segment's own length, so the 24-row\nsegment gets a full plane of 2,072 workgroups of which exactly one has work.\nThe grid doubles; the work does not.\n\n    1 seg  37,736            80.87 ms   125.9 TFLOP/s\n    2 segs 37,736 + 24       93.00 ms   109.7 TFLOP/s\n    2 segs balanced x2       40.60 ms   125.5 TFLOP/s   (full speed)\n\nThe balanced case is what identifies the cause: it is not the segment count,\nit is `max_seqlen x num_segments` overshooting the real work.\n\nFix: pass `pad_from` and drop those rows from the kernel call, writing through\naiter's `out=` into a full-length buffer so nothing is copied. Bit-exact by\nconstruction -- the padding already sat in its own segment, so no real token\nattended to it either way.\n\nMeasured, t2va at Ulysses-4 with ASM:\n\n    attention   93.00 -> 80.87 ms per layer   (-13.0%)\n    denoise     424.7 -> 394.6 s              (-30.1 s, -7.1%)\n    output      PSNR inf, mean|diff| 0.000, SSIM 1.0000 against the same\n                configuration without the fix -- pixel-identical\n\nAlso verified: the kernel's real rows are bit-identical under torch.equal, the\n5-step bisect against the reference capture is unchanged (video cos 0.99999994,\naudio 1.00000000, max|rel| 1.847e-04), and the padded tail is zeroed rather\nthan left as uninitialised memory -- this codebase has already produced one\nintermittent-NaN bug from a torch.empty buffer.\n\nASM only: Triton measures 104.78 vs 104.66 ms, no benefit.\n\n* [atom] Distribute video VAE decode across ranks (27.5 s -> 4.1 s)\n\nDecode was flat at ~27 s whether the replica had 4 GPUs or 8, because\nDecodeStage was MAIN_RANK_ONLY -- rank 0 decoded alone while the others\nidled.\n\nThe fix turned out to be almost entirely wiring. The checkpoint's bundled VAE\n*already* implements tiled decode and the rank sharding for it --\n`_local_tile_indices(num_tiles, sp_rank, sp_size)` and\n`_all_gather_tiled_results` -- and `from_pretrained` enables it from the\nconfig. What it cannot discover is our process group, so it seeds a\nsingle-process state:\n\n    sp_size = 1, sp_rank = 0, sp_process_group = None\n\nwhich tiles the work and then runs every tile on one rank. Pointing that state\nat the Ulysses group, loading the video VAE on every rank (~5 GB in bf16), and\nmaking DecodeStage REPLICATED so no rank skips the gather is the whole change.\n\nMeasured, t2va at Ulysses-8:\n\n    video decode   27.5 s -> 4.1 s     (6.7x)\n    output         PSNR inf, mean|diff| 0.000, SSIM 1.0000 against the serial\n                   decode -- pixel-identical\n\nDecodeStage is REPLICATED rather than MAIN_RANK_ONLY because the tiled decode\nis a collective: a rank that skips it hangs the rest in the all-gather. Audio\nstays serial on rank 0 -- 3 s of work on a 0.6 GB model, and\n`components.get(\"audio_vae\")` is already None off the main rank.\n\n* diffusion: warm the DiT at load, not inside the first request\n\nThe first DiT forward in a fresh process costs far more than the rest. On\ngfx950 at Ulysses-8 the token refiner's first attention forward is 8.9 s of\naiter kernel JIT and the first denoise step is 1,373 ms against 563 ms for\nevery later one -- roughly 10 s the first generation paid for no model work.\nMeasured, paired, same harness:\n\n                              --no-warmup    default\n  warmup at load                      --      10.8 s\n  rope + refine_prompt_embeds      8.9 s       0.0 s\n  denoise step 1                  1373 ms      552 ms\n  first denoise block             13.0 s       3.4 s\n\nComposedPipeline.warmup() is opt-in per pipeline -- a generic \"run the\npipeline once\" would need a real prompt and would decode and mux a throwaway\nfile. MiniMaxH3Pipeline runs one step of the real denoise loop on zeros at the\nreleased 1344x768 / 5.17 s geometry, so what gets warmed is what the first\nrequest will actually call rather than a synthetic forward that drifts from it.\n\nImplementations must be collective and identical on every rank: this runs\ninside the denoise process group, so a rank that skips hangs the ones that do\nnot. A failure is logged rather than raised -- the same work reruns on the\nfirst request, where the error is attributable to a job instead of killing a\nreplica that just spent minutes loading.\n\nThis reverses the pre-PR audit, which removed warmup() as an unkept promise\n(\"called by nothing; the server has no geometry to warm at\"). That reasoning\nheld on gfx942, where the cost was buried under 6x slower kernels; on gfx950\nit is the largest single item left in a first request.\n\n* diffusion: consolidate the model package from 17 files to 7\n\nAdding a second model meant adding another 17 files, most of them 100-200\nlines. Group them by role instead, so a model is seven files:\n\n  arch.py          architecture config\n  dit.py           the network\n  components.py    both VAEs, text encoder, weight loading\n  layout.py        geometry, packed sequence, patchify, initial latents\n  conditioning.py  keyframes, references, noise aug, presentation\n  denoise.py       the loop and its rectified-flow sampler\n  pipeline.py      the 8 stages and the pipeline\n\nMechanical: bodies move unchanged, imports are unioned, callers are rewritten.\nNo behaviour change and no new abstractions.\n\nThe alternative -- promoting the generic-looking pieces to a shared layer\nahead of a second model -- does not survive inspection. Weight sharding sits\nin the same file as H3's grouped-QKV reorder, patchify beside H3's packed\nscatter, rectified-flow Euler under minimax_h3_* names. Each would have to be\nsplit first, and the result would be a shared API with exactly one caller.\nThey graduate when a second model uses them.\n\nAlso drops the vestigial config surface: ComponentConfig, the components list\nand tp_size were parsed and never read (the H3 loader hardcodes its subfolders\nand the DiT runs at tp_size 1), so a second model author would have had to\nreason about all three for nothing. ulysses_degree now simply has to equal\nnum_gpus, which is what the code already assumed.\n\nComment density is down to 0.21 prose lines per code line, the lowest of any\nATOM subsystem (model_engine 0.34, models and model_ops 0.26).\n\n253 diffusion tests pass; the five that covered the removed config surface are\ngone with it.\n\n* diffusion: trim the test suite\n\n253 tests for 7.3k lines was 0.51 test:code against 0.14 for the rest of ATOM\n-- 3.6x the repo norm, and the first thing a reviewer sees.\n\nTwo changes:\n\nDropped 31 exception guards that can only be triggered by our own code:\npatchify on an indivisible grid, denormalize with mismatched channels, an\nunknown ref2va block kind. Guards reachable from a request are kept -- task\nvalidation, conditions without a uri, unaligned resolutions, reference media\nwith degenerate dimensions -- as are the framework stage contracts a second\nmodel will lean on.\n\nFolded two genuinely uniform families into parametrized tables: backend\nresolution (5 -> 1) and reference image shape (4 -> 1). The second is\nstronger than what it replaced, since every invariant now runs against every\ninput rather than one property per case.\n\n223 tests, 3447 LOC, ratio 0.47. Short of where a mechanical count-reduction\nwould land, because most of the remaining short tests are not a family --\nthey check different functions with different assertions, and collapsing them\ninto a table of lambdas trades clarity for a smaller number.\n\nEvery regression test for a bug that actually happened is untouched: the\nuninitialised RoPE buffer that emitted NaN on ~1 run in 15, the queued job\nresurrected after a rank died, the ImageNet de-normalisation worth 22 dB.\n\n* diffusion: warm the VAEs as well as the DiT\n\nBenchmarking at the cookbook's 209-frame geometry showed decode taking 14.5 s,\nwhich did not survive a second look: decoding the same latents three times on\n8x gfx950 gives\n\n    video   4.524 s, 1.375 s, 1.370 s\n    audio   5.676 s, 0.078 s, 0.077 s\n\nSo ~9 s of that 14.5 s was first-call kernel setup, not work -- the same thing\nthe DiT warmup was added for, and proportionally worse. Warm decode is 1.45 s.\n\nwarmup() now runs both decoders once after the denoise step. The canvas and\nrow count come from the geometry it is given rather than from WARMUP_GEOMETRY,\nso a caller that warms a different shape gets a decode that matches it.\n\nWorth noting for anyone reading a diffusion benchmark: a run that decodes once\nreports setup as if it were throughput. Ours did, until it was checked.\n\n* diffusion: clear requires_grad when placing components\n\nRunning the scaling matrix at Ulysses-1 crashed in aiter:\n\n    File \"aiter/ops/mha.py\", line 2916, in forward\n        assert return_lse\n\naiter refuses a varlen attention whose inputs require grad. `.eval()` does not\nclear the flag, and the loaded weights carry it, so every q/k/v in the model\nrequires grad. At Ulysses >= 2 the all-to-all writes into a fresh `torch.empty`\nand launders the flag away before attention ever sees it -- which is why every\nvalidated topology (2, 4, 8) missed this and degree 1 fails immediately.\n\nplace_components() now calls requires_grad_(False), which is what an inference\nrunner should have been doing regardless.\n\nReproduced in isolation: one Linear + one aiter varlen call asserts with the\nflag set and passes without it.\n\n* diffusion: fuse RMSNorm with the indexed AdaLN modulation\n\nEach DiT block normalises, then applies a per-token affine gathered from a\nsmall modulation table, twice. Unfused that is: write the normalised\nactivation and read it straight back, and materialise both table gathers at\n[tokens, hidden] -- 680 MB each at a 209-frame request.\n\natom.diffusion now routes both call sites through aiter's\nfused_rmsnorm_indexed_adaln, which reads the activation once and writes the\nresult once, with the table served from cache. On 63,232 x 5376 bf16:\n\n    eager (this path before)   1.708 ms\n    fused                      0.329 ms      5.2x\n\nEnd to end at 209 frames, 1344x768, 50 steps on MI355X:\n\n    Ulysses-4   111.52 -> 110.11 s\n    Ulysses-1   387.42 -> 381.35 s\n\nNumerics move by bf16 rounding, not more: against the eager path on real\nweights, one full step gives cos 0.9999999 and max_rel 1.0e-4 on both the\nvideo and audio predictions. The fused path keeps the row in fp32 across the\nnorm and the affine, so it is nearer the fp32 result than the eager path is,\nnot further -- the same category of difference as the ASM/Triton attention\nchoice, which is documented as different-but-equally-valid.\n\nFalls back to the eager expression when aiter is absent or the input is not\nCUDA bf16, so CPU tests and non-ROCm environments are unaffected.\n\n* diffusion: fuse QK-Norm with 3-D RoPE\n\nThe aten-level trace of a Ulysses-1 step showed the remaining elementwise work\nwas not mostly AdaLN -- it was QK-Norm and RoPE:\n\n    aten::mul  175.5 ms   aten::cat  157.0 ms   aten::add  70.7 ms\n    aten::neg   22.3 ms   aten::_fused_rms_norm  290.3 ms\n\nUnfused, RoPE broadcasts the token's cos/sin row into a [tokens, heads, 128]\ntemporary, then spends a slice, a negate, two concatenates and two multiplies\nper tensor, on top of a separate per-head norm.\n\natom.diffusion now routes both through aiter's fused_qk_norm_rope_cached, one\nprogram per token: a token's heads are contiguous, so the [H, D] tile is one\ncoalesced run and the cos/sin row is read once for all 56 heads. It writes\nthrough the qkv projection's own storage, so the split views are never\nmaterialised either.\n\n    eager   11.690 ms      fused   1.262 ms      9.3x   (63,232 x 56 x 128)\n\nEnd to end at 209 frames, 1344x768, 50 steps on MI355X:\n\n    Ulysses-1   381.35 -> 355.07 s\n    Ulysses-4   110.11 -> 103.13 s\n\nWith both fusions active, one full step against the fully eager path on real\nweights gives cos 1.0000000 with max_rel 1.3e-4 -- bf16 rounding, and on the\naccurate side of it, since the fused path holds the row in fp32 across the\nnorm and the rotation.\n\nThe existing aiter rope ops do not cover this shape: they assume the rotated\nsubspace is the whole head or half of it, and H3 rotates 96 of 128. The\ncache-write variants additionally want a paged KV cache, which a diffusion\nmodel does not have.\n\n* diffusion: consolidate duplicated MiniMax-H3 layout and conditioning helpers\n\nThe H3 package accumulated near-duplicate code as the t2va and ref2va paths\nwere added side by side. Both packed-sequence builders re-derived the\nalignment arithmetic, the per-frame spatial grid and the audio w-axis pinning;\nboth visual conditioning paths repeated the same seeded fp32 posterior-sample\nencode; and dit.py still carried four single-use RoPE and QK-norm wrappers\nfrom before the aiter fusions replaced them.\n\nFactor the shared pieces into one definition each -- align_packed_length,\nspatial_grid, _pin_audio_w and _text_tags in layout.py, _encode_visual_latent\nin conditioning.py, _rope_qk in dit.py -- and hoist the duplicated constants to\nthe module top.\n\nAlso drop three unreferenced leftovers: frame_count_from_video_latent_t (an\ninverse nothing inverts), the build_packed_sequence_t2va keyword shim, and\naudio_cond_noise_aug_rows. The last is the only judgement call -- it was a\nno-op at the released default of noise_aug = 1.0 and had no caller, so it was\nuntested-in-anger code standing in for a configuration the model does not\nship. The visual equivalent, imgvid_cond_noise_aug_rows, stays because it does\nrun.\n\n191 diffusion tests pass. The three tests that exercised the removed helpers\ngo with them; test_video_latent_t_roundtrips is replaced by\ntest_video_latent_t_is_five_per_seventeen_frames, which checks the forward\nmapping the code actually uses.\n\n* diffusion: select the pipeline from the checkpoint, as the LLM side does\n\nATOM resolves an LLM checkpoint to an implementation by looking up\n`hf_config.architectures[0]` in a dict of dotted paths -- support_model_arch_dict\nin model_runner, and now _MULTIMODAL_ARCH_TO_MODEL in model_engine/multimodal.py\nfor the Kimi-K3 vision tower. Diffusion had no equivalent: diffusion_server\nhardcoded DEFAULT_PIPELINE = MiniMaxH3Pipeline, so every checkpoint got the H3\nstages whether or not it was an H3 checkpoint, and a second model would have\nmeant a second default to get wrong.\n\nDiffusion checkpoints carry the same information under a different key --\nmodel_index.json names its producer in `_class_name`. Add\natom/diffusion/registry.py mapping that to a pipeline qualname, so\n`--model /path/to/FL2VA` identifies the pipeline on its own and an unrecognised\ncheckpoint fails naming what is supported instead of running the wrong stages.\n`--pipeline` still wins, which is what out-of-tree pipelines and the tests use.\n\nDrop engine_core.resolve_pipeline_class's hand-rolled importlib body for\natom.utils.resolve_obj_by_qualname, the helper multimodal.py resolves its\nregistry with; the name is re-exported from engine_core, where its callers and\ntests already import it from.\n\nFour serving tests passed paths with no checkpoint on them and now name a\npipeline explicitly. One of those, test_a_bad_ulysses_degree_is_refused_at_\nconfig_time, had started passing for the wrong reason -- it asserts only that\nValueError is raised, and pipeline resolution raises one too.\n\n* diffusion: declare component placement instead of deriving it per pipeline\n\nWhich ranks hold which component was stated three times in three forms and\nnowhere as data: an early return inside load_components, a verify_components\noverride restating the same rule, and the reader's own head. The override\nasked only for the transformer off rank 0, so a video VAE that failed to load\non rank 3 surfaced as a hang in collective decode rather than an error at load.\n\nAdd ComponentPlacement (ALL_RANKS / MAIN_RANK) and a class-level\ncomponent_placement dict, the weights-side sibling of StageParallelism.\nComposedPipeline derives both guards from it: register_component refuses a\ncomponent this rank should not hold, and verify_components checks each rank\nagainst its own expected set. MiniMaxH3Pipeline declares the four components\nand its override goes away. host_staged_components is untouched -- that is\nhost-or-device, a different axis.\n\nAlso register MiniMaxH3Pipeline as a checkpoint architecture. A partition\nmanifest under the checkpoint root declares _class_name MiniMaxH3Pipeline\nwhere the root declares MiniMaxH3ModularPipeline, and --model <root>/FL2VA is\nthe documented invocation, so the manifest the server actually reads was the\nunregistered one.\n\nValidated on 8x MI355X: a probe running the real load_components confirms\nrank 0 holds all four and ranks 1-7 hold transformer + video_vae, and the\nserver generates 124 frames at 1344x768 with audio at both Ulysses-8 and\nUlysses-1. 235 diffusion tests pass.\n\n* tests: move diffusion tests into tests/diffusion/, 14 files into 6\n\nThe branch was adding 14 files flat at the top of tests/, where main has 77\nentries and two subdirectories (plugin/, entrypoints/) that this work ignored.\nTop-level tests/ now gains one directory instead of fourteen files.\n\nGrouped by subject rather than by source module: framework, serving,\nattention, then H3's geometry, networks and pipelines. Merged sources keep\ntheir own docstrings under a heavy rule, so the seams stay readable.\n\nPure reorganisation -- all 224 test functions survive with identical names\n(verified by diffing the collected sets), 235 tests pass. Four collisions\nresolved by renaming, none of which changes a test: FRAME_ROWS split into\nFL2VA_/REF2VA_ (they differed, 1008 vs 24), build() into\nbuild_t2va_pipeline()/build_ref2va_sequence(), and packed_sequence's OBS_SEQ /\nOBS_USED dropped as duplicates of geometry's identical values.\n\nThe recipe's test count was stale at 247; it is 235.",
          "timestamp": "2026-08-26T13:56:02Z",
          "url": "https://github.com/ROCm/ATOM/commit/ae38bd9ca40e3d92c293cc421d72bd9f81cbc0c2"
        },
        "date": 1787763047430,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32988856087 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608251555 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9454 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7506,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32988856087 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608251555 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7491 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8832,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/32988856087 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608251555 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.345 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "ZhangLirong",
            "username": "ZhangLirong-amd",
            "email": "lirzhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f9127a88e755cbfa3709aed5d5f93009982d4763",
          "message": "Reconstruction piecewise core, only piecewise attn compressor (#2026)\n\n* refactor(v4): split the piecewise attention by granularity\n\nOne graph per granularity. The two BATCH-shaped kernels -- the compressor\n(grid `graph_bs * per_seq_bound`) and the DSpark ragged indexer top-k\n(`bs * full_q`) -- are the split op, keyed `(layer, num_tokens, bs, q_eff)`.\nEverything token-shaped moves into the dense pieces, keyed on num_tokens:\nQK-norm/RoPE before, CSA pack + the paged attention itself after. The paged\nattention only ever sat in the eager core because torch.compile could not\ntrace it, which a regular (opaque, non-splitting) custom op solves.\n\nDrops the split boundary from nine tensors to four and leaves nothing on\n`copy_per_step`. PIECEWISE and AF_PIECEWISE now share this structure exactly;\nthe only difference is whether the split op is captured, which is `capture`\ninside `piecewise_core`. Plain PIECEWISE gets the token-shaped work out of\nits eager gap as a side effect.\n\nAlso: publish `kv_indices_{swa,csa,hca}` whole instead of slicing to\n`indptr[T]` -- that length is a per-token cumsum, varies at fixed num_tokens,\nand gets baked at capture while neither consumer reads it.\n\nKNOWN BROKEN: `plugin/vllm/models/deepseek_v4.py` overrides `_attn_core` to\nreconcile padded-vs-real token counts, and that body no longer exists. Left to\nfail at import rather than compute wrong shapes; the header says what the fix\nneeds. Not exercised by any test here.\n\nAccuracy verified on V4-Pro-DSpark tp8 AF_PIECEWISE. PIECEWISE unverified,\nand neither mode has been timed.\n\n* fix(v4): the 2buff packed width is a constant, not head_dim - rope_head_dim\n\n`_qk_norm_rope_out` derived the fp8 2buff Q/K width as `head_dim -\nrope_head_dim` = 448. That is `V4_DIM_NOPE`; the packed row is the NoPE fp8\nplus its inline e8m0 scale plus padding, `V4_DIM_QK_PACKED` = 512. The fake\nimpl and the body share this helper, so both were 448 while the real kernel\nproduced 512 -- an `assert_size_stride` inside the compiled graph. Only on\n`--kv_cache_dtype fp8`; bf16 runs take the other branch and never saw it.\n\nTake both widths from `v4_quant`, the same constants\n`sparse_attn_v4_paged_decode` asserts its Q against.\n\nThe existing fake-vs-body test could not catch this: both sides come from the\none helper, so it was comparing the bug to itself. The new test checks the\nshapes against the consumer's constants instead, and covers both kv_fp8\nbranches -- the fp8 one had no coverage at all.\n\n* refactor(v4): the core is the compressor alone, and prefill is what it skips\n\nTwo changes, both narrowing what the captured core is for.\n\nThe indexer top-k leaves it. On the FP8 path it could not --\n`_score_topk_decode_ragged` pads into a `bs * full_q` rectangle -- but FP4 is\nthe default indexer (`index_cache_dtype` resolves to fp4 off gfx942) and its\nvarqlen path is token-shaped throughout: `padded_tokens = q_fp4.size(0)`, a\nconstant `n_ctas` grid, windows read from fixed-address buffers the builder\nrefreshes every decode. So it belongs in a dense piece, and joins the CSA pack\nin `_attn_paged_core`. The compressor is now the only thing left whose launch\nis sized by the batch, which leaves the split op at one tensor in and a\none-element ordering token out -- the token is what keeps the compressor ahead\nof the top-k that reads what it wrote.\n\nCapture eligibility asks whether the step is a DECODE instead of bounding rows\nat 512. Prefill is what must not be captured; the row bound was trying to say\nthat in the wrong units, and at DSpark q=6 it also cut every decode above\nbs~85, silently disabling AF for the three largest buckets. `max_tokens`\nsurvives as an optional memory cap, off by default -- the capture pool measured\n8.37GB before the granularity split and 1.62GB after.\n\nAccuracy verified on V4-Pro-DSpark tp8. Latency still unmeasured, and the newly\neligible bs=128/256/512 decode buckets are the open question there.\n\n* docs(v4): say why the split op returns a one-element tensor\n\nInlines the `_compress_done` helper -- one line at two call sites did not\nneed a name -- and moves the explanation to `v4_attn_compress`, which is\nwhere the question gets asked.\n\nThe token reads like a workaround and is not one. A custom op's registered\ncontract IS its signature: the body is opaque on purpose, so \"returns nothing,\nmutates nothing\" is the op telling the compiler it does nothing, and deleting\nit is correct. Measured under inductor: the no-return no-mutation form is\nDCE'd and the compressor never runs at all. The only other way to declare an\neffect is a mutated argument, and every buffer the compressor really writes is\neither None or a placeholder at trace time -- the builder setattr-replaces\n`kv_cache`/`kv_state`/`score_state` in `build_kv_cache_tensor`, after warmup\nhas traced. So one element is the cheapest available declaration, and on the\ncaptured path it costs nothing: the allocation is recorded once, not replayed.\n\nAlso drops a fabricated figure from an earlier draft of that docstring: it\nclaimed declaring `x` mutated buys a defensive clone, measured at +60MB. It\ndoes not. A 256MB buffer declared mutated showed a 0.00MB peak increase. The\nobjection to that route is that `x` is not mutated, not that it costs.\n\n* chore(v4): one test file, and trim the docstrings\n\nFolds the kv_indices length-invariance tests into tests/test_dspark.py --\n47 tests, one file. Cuts the docstrings on the three attention halves and\ntheir ops roughly in half; the reasoning that earned its place stays, the\nessays do not.\n\n* fix(v4-vllm): move the padded/real reconciliation to the paged half\n\nThe plugin overrode `_attn_core` to clip every per-token input from the padded\nbucket width down to the real token count and pad the output back, because the\nnarrow split calls the core directly and `forward_impl`'s clip never runs.\nThe granularity split left that override with no body to wrap.\n\nIt belongs on `_attn_paged_core` now -- of the three halves that is the one\nreading the real-sized metadata (`batch_id_per_token`, `kv_indptr_*`), and it\nis the one whose padded output the graphed `_attn_post` piece downstream was\ncaptured at. Simpler than before, too: `_attn_paged_core` carries no\n`@piecewise_core`, so the override no longer has to re-apply the decorator or\nreach through `__wrapped__` to keep the output-slot bookkeeping at the padded\nwidth -- the decorated half now returns a one-element token whose slot is\nwidth-independent.\n\n`x` is left unclipped for the compressor: its plan is built from the real\nlengths and addresses rows through it, so padded rows are never read. Stated in\na comment rather than assumed silently -- this path has no test coverage here\nand was not run.\n\nAlso trims the kv_indices comment in the metadata builder.\n\n* refactor(v4): the split op returns nothing\n\n`v4_attn_compress` was returning a one-element tensor purely so something\ndownstream would consume it. It does not need to, and the reasoning that said\nit did was measured in the wrong place: an effect-free custom op is dropped by\nAOT autograd (survives `backend=\"eager\"`, gone under `aot_eager` and\n`inductor`), and a split op's submodule is exactly the piece the backend leaves\nuncompiled -- `submod_names_to_compile` excludes `is_splitting_graph` -- so it\nnever reaches that layer. Ordering comes from `split_graph`'s\n`keep_original_order=True` and the sequential submodule calls it generates.\n\nSo the op is `-> ()`, `_attn_compress` returns None, and `StableOutputs` drops\nout of V4 with it -- there is no result left to stabilise for the downstream\npiece. `piecewise_core` and `CudagraphCaptureRunner` now take a void core:\nnothing to size a slot from, nothing to copy into one, nothing for replay to\nhand back.\n\nThe new test pins both facts this rests on, because getting either wrong stops\nthe compressor silently: that AOT is the layer that DCEs, and that the backend\nexcludes split-op submodules from compilation.\n\n* fix(test): drop a dead dict the op-body scan never used\n\nCI's ruff caught F841. It was a first-draft leftover -- the scan builds\n`registered` from the decorator/registration calls and never looked at it.\n\n* chore(v4): shorten two comments in _attn_pre\n\n11 lines to 4 and 8 to 3. The facts survive; the argument for each does not\nneed to be written out at the call site.\n\n* chore(v4): shorten the qk_norm_rope op docstrings\n\n* chore(v4): name the two QKNormRopeOut helpers after what they do\n\nNeither has anything to do with rope. `_qk_norm_rope_list` takes a\nQKNormRopeOut and returns a list -- it is the custom-op boundary's flattening,\nnamed after its caller. `_qk_norm_rope_out` builds a blank one. Now\n`_qkn_to_list` and `_qkn_blank`, plus the shortened docstrings on the op.\n\n* chore(v4): _qkn_blank -> _qkn_placeholder\n\n'blank' said empty but not what for. It is the stand-in the op's fake impl and\nthe dummy_run short-circuit both build, and the docstring now leads with why\none function serves both: they have to agree on shape, or the compiled graph\nfails on assert_size_stride.\n\n* refactor(v4): lift the piecewise attention path into its own method\n\nPull the narrow-split branch out of the attn dispatch into\n_forward_piecewise_attention; the dispatch now just picks piecewise vs the\nwide eager op. Rename the carried activation to `hidden` and trim the stale\ntwo-kernel-split comments -- the split op is the compressor alone.\n\n* refactor(v4): rename _attn_paged_core -> _sparse_attention\n\nRename the op family (method, custom op, fake impl, op name, call sites) and\nits doc/comment mentions to say what it is -- the sparse attention -- across\nthe model, the vllm override, and the tests. No behavior change.\n\n* fix(v4): size the sparse attention output on the Q, not on positions\n\n`_attn_paged_core` took its row count from `positions.shape[0]`. The\nattention output feeds the mHC residual stream, which is sized by the\nhidden state -- and the Q descends from the hidden state through\n`wqkv_a`/`wq_b`, so it carries that token count. `positions` does not have\nto: under `--enable-dp-attention`, a step where any rank is prefilling\ntakes the variable-length path (`model_runner.py`, `dp_uniform_decode`),\neach rank keeps its own token count, and the two diverge.\n\nIt surfaced as an aiter assert deep inside a compiled piece, far from the\ncause: `mhc_fused_post_pre residual_in shape mismatch: expected (6,4,7168),\ngot (5,4,7168)`.\n\nAnchor both the body and `_v4_attn_paged_core_fake` on the Q, and move the\n\"did the QK-norm/RoPE run upstream\" assert ahead of the dummy-run guard so\nthat path is anchored too. Fake and body disagreeing is its own class of\nfailure, so the regression test pins both with T_q != T_positions.\n\nSigned-off-by: ZhangLirong-amd <Lirong.Zhang@amd.com>\n\n---------\n\nSigned-off-by: ZhangLirong-amd <Lirong.Zhang@amd.com>",
          "timestamp": "2026-08-27T14:20:08Z",
          "url": "https://github.com/ROCm/ATOM/commit/f9127a88e755cbfa3709aed5d5f93009982d4763"
        },
        "date": 1787867845031,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33109303754 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608271830 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33109303754 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608271830 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.99,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33109303754 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608271830 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7475,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33109303754 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608271830 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7453 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8726,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33109303754 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608271830 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3222 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "a5e3958eb3ce9e1d0e4bda65aff6346aec5176af",
          "message": "[feat](vllm-atom k3): support DSpark speculative decoding under DCP (#2033)\n\n* [feat](k3): support DSpark speculative decoding under DCP\n\nLifts the MLA-DSpark DCP config guard, localizes the draft's KV slots and\nseq lens to the DCP rank, routes causal multi-token decode through aiter's\nround-robin (cprr) kernel, and restores the KDA reorder_batch_threshold that\nvLLM otherwise clamps to 1 under DCP.\n\nTP8 + DCP8 + N=7 measures gsm8k 5-shot 0.9538, matching the no-DCP baseline\n(0.9538), with ~52% draft acceptance. Needs --gpu-memory-utilization 0.75:\nFULL cudagraph capture OOMs on a 9.35 GiB scratch alloc at 0.85.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* [ci](k3): run the Kimi-K3 DSpark accuracy job under DCP8\n\ngpu-memory-utilization drops 0.93 -> 0.75 because it has to: DCP8 makes every\nrank compute all 128 MLA heads over its 1/8 KV shard, and with DSpark's 8-token\nqueries the FULL cudagraph capture needs ~10 GiB of scratch on top of a 38 GiB\ngraph pool. At 0.93 capture deadlocks, at 0.85 it OOMs on a 9.35 GiB alloc.\n\nMeasured at 0.75: gsm8k 5-shot 0.9538 / 0.9530, matching the no-DCP baseline.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* [ci](k3): lower Kimi-K3 DSpark DCP8 gpu-memory-utilization to 0.7\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-08-28T13:44:57Z",
          "url": "https://github.com/ROCm/ATOM/commit/a5e3958eb3ce9e1d0e4bda65aff6346aec5176af"
        },
        "date": 1787952361807,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33206557484 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608281849 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33206557484 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608281849 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.07,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33206557484 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608281849 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7491,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33206557484 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608281849 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7506 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8787,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33206557484 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608281849 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3033 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Xin Huang",
            "username": "gyohuangxin",
            "email": "Xin.Huang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "00760297ef69af7ab5d345af9c8fc6da00f5314d",
          "message": "[CI] Prune stale Docker data on TW runners (#2084)\n\n* ci: prune stale Docker data on TW runners\n\n* Potential fix for pull request finding\n\nCo-authored-by: Copilot Autofix powered by AI <175728472+Copilot@users.noreply.github.com>\n\n* ci: prune stale Docker data on TW runners\n\n* Potential fix for pull request finding\n\nCo-authored-by: Copilot Autofix powered by AI <175728472+Copilot@users.noreply.github.com>\n\n---------\n\nCo-authored-by: Copilot Autofix powered by AI <175728472+Copilot@users.noreply.github.com>",
          "timestamp": "2026-08-29T13:17:36Z",
          "url": "https://github.com/ROCm/ATOM/commit/00760297ef69af7ab5d345af9c8fc6da00f5314d"
        },
        "date": 1788024534380,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33262501395 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608291452 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9477 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33262501395 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608291452 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.11,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33262501395 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608291452 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7528,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33262501395 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608291452 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7536 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8772,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33262501395 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608291452 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3351 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Xin Huang",
            "username": "gyohuangxin",
            "email": "Xin.Huang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "00760297ef69af7ab5d345af9c8fc6da00f5314d",
          "message": "[CI] Prune stale Docker data on TW runners (#2084)\n\n* ci: prune stale Docker data on TW runners\n\n* Potential fix for pull request finding\n\nCo-authored-by: Copilot Autofix powered by AI <175728472+Copilot@users.noreply.github.com>\n\n* ci: prune stale Docker data on TW runners\n\n* Potential fix for pull request finding\n\nCo-authored-by: Copilot Autofix powered by AI <175728472+Copilot@users.noreply.github.com>\n\n---------\n\nCo-authored-by: Copilot Autofix powered by AI <175728472+Copilot@users.noreply.github.com>",
          "timestamp": "2026-08-29T13:17:36Z",
          "url": "https://github.com/ROCm/ATOM/commit/00760297ef69af7ab5d345af9c8fc6da00f5314d"
        },
        "date": 1788108689526,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33321974827 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608301440 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7521,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33321974827 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608301440 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7506 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8779,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33321974827 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608301440 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3427 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "Jiaoliang.Yu@amd.com",
            "name": "JiaoliangYu",
            "username": "JiaoliangYu"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "79ccec285785cac11878f59843532e62459d30d2",
          "message": "bench: add DeepSeek-V4-Pro EPLB + MegaMoE case at c=512/4096 (#2002)\n\n* bench: add DeepSeek-V4-Pro EPLB + MegaMoE case at c=512/4096\n\nAdds a `deepseek-v4-pro-eplb` catalog entry running MegaMoE on top of\nEP + EPLB (r0, naive placement) at 8k1k, concurrency 512 and 4096. It\nis a distinct server configuration -- expert parallel with EPLB\nenabled and --moe-backend mega -- so it gets its own entry and\nworkflow toggle rather than a variant of the base model.\n\nc=4096 needs client-side sizing the runner cannot infer: the default\nconc*10 prompts is 40960 requests, roughly 90 minutes at the measured\nthroughput, well past the 80-minute benchmark step timeout. Scenarios\nmay now carry `num_prompts` / `num_warmups`, plumbed\ncatalog -> matrix config -> benchmark-tmpl -> atom_test.sh. Empty\nmeans unset, so every existing cell keeps the conc*10 / conc*2\ndefaults; `NUM_PROMPTS_OVERRIDE` already existed for the regression\npath and `NUM_WARMUPS_OVERRIDE` mirrors it.\n\nTwo scenarios can now share (isl, osl, ratio) and differ only in that\nsizing, so both the config grouping key and the\none-config-per-server-key test include it -- otherwise the two bands\nsilently merge and one override is dropped.\n\nVerified: the 317 pre-existing cells expand byte-identically, and the\ncatalog test suite passes.\n\n* bench: scale the EPLB rebalance interval with the request count\n\nThe two cells differ 4x in request count (5120 vs 20480), so a shared\nrebalance_interval would give them very different numbers of rebalance\nevents over a run and make the two points hard to read together. Scale\nit with the load instead: 200 at c=512, 800 at c=4096.\n\nServer args resolve per variant, not per scenario, so the eplb-config\nmoves out of the shared model config and the entry splits into two\nvariants, each pinned to its own concurrency. They keep the same\n`-mega` suffix; every uniqueness key that matters (result filename,\ncell identity, config grouping) already includes the concurrency.\n\n* bench: cap c=4096 client load via bench_args instead of new catalog keys\n\nUse the existing variant bench_args path for --num-prompts/--num-warmups\noverrides and drop the num_prompts/num_warmups scenario plumbing.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* bench: hoist EPLB scenarios to model level\n\nDeclare the 8k1k c=512/4096 grid once on the model entry and let each\nvariant's conc band select its cell, instead of duplicating scenarios.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* change interval size\n\n* Bench/dsv4 eplb mega c512 c4096 (#2093)\n\n* bench: add DeepSeek-V4-Pro EPLB + MegaMoE case at c=512/4096\n\nAdds a `deepseek-v4-pro-eplb` catalog entry running MegaMoE on top of\nEP + EPLB (r0, naive placement) at 8k1k, concurrency 512 and 4096. It\nis a distinct server configuration -- expert parallel with EPLB\nenabled and --moe-backend mega -- so it gets its own entry and\nworkflow toggle rather than a variant of the base model.\n\nc=4096 needs client-side sizing the runner cannot infer: the default\nconc*10 prompts is 40960 requests, roughly 90 minutes at the measured\nthroughput, well past the 80-minute benchmark step timeout. Scenarios\nmay now carry `num_prompts` / `num_warmups`, plumbed\ncatalog -> matrix config -> benchmark-tmpl -> atom_test.sh. Empty\nmeans unset, so every existing cell keeps the conc*10 / conc*2\ndefaults; `NUM_PROMPTS_OVERRIDE` already existed for the regression\npath and `NUM_WARMUPS_OVERRIDE` mirrors it.\n\nTwo scenarios can now share (isl, osl, ratio) and differ only in that\nsizing, so both the config grouping key and the\none-config-per-server-key test include it -- otherwise the two bands\nsilently merge and one override is dropped.\n\nVerified: the 317 pre-existing cells expand byte-identically, and the\ncatalog test suite passes.\n\n* bench: scale the EPLB rebalance interval with the request count\n\nThe two cells differ 4x in request count (5120 vs 20480), so a shared\nrebalance_interval would give them very different numbers of rebalance\nevents over a run and make the two points hard to read together. Scale\nit with the load instead: 200 at c=512, 800 at c=4096.\n\nServer args resolve per variant, not per scenario, so the eplb-config\nmoves out of the shared model config and the entry splits into two\nvariants, each pinned to its own concurrency. They keep the same\n`-mega` suffix; every uniqueness key that matters (result filename,\ncell identity, config grouping) already includes the concurrency.\n\n* bench: cap c=4096 client load via bench_args instead of new catalog keys\n\nUse the existing variant bench_args path for --num-prompts/--num-warmups\noverrides and drop the num_prompts/num_warmups scenario plumbing.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* bench: hoist EPLB scenarios to model level\n\nDeclare the 8k1k c=512/4096 grid once on the model entry and let each\nvariant's conc band select its cell, instead of duplicating scenarios.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* change interval size\n\n---------\n\nCo-authored-by: JiaoliangYu <jiaolyu@amd.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* bench: use catalog scenarios when dispatch param_lists is empty\n\nManual runs defaulted to 1024,1024,128,0.8 which overrides model.scenarios\nand drops EPLB cells (conc bands 512/4096). Empty param_lists now matches\nnightly behaviour so custom-grid models run without extra inputs.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Revert \"bench: use catalog scenarios when dispatch param_lists is empty\"\n\nThis reverts commit 1bed2aa592289fbb394f363d9a80809ce4360a3c.\n\n* Bench/dsv4 eplb mega c512 c4096 (#2094)\n\n* bench: add DeepSeek-V4-Pro EPLB + MegaMoE case at c=512/4096\n\nAdds a `deepseek-v4-pro-eplb` catalog entry running MegaMoE on top of\nEP + EPLB (r0, naive placement) at 8k1k, concurrency 512 and 4096. It\nis a distinct server configuration -- expert parallel with EPLB\nenabled and --moe-backend mega -- so it gets its own entry and\nworkflow toggle rather than a variant of the base model.\n\nc=4096 needs client-side sizing the runner cannot infer: the default\nconc*10 prompts is 40960 requests, roughly 90 minutes at the measured\nthroughput, well past the 80-minute benchmark step timeout. Scenarios\nmay now carry `num_prompts` / `num_warmups`, plumbed\ncatalog -> matrix config -> benchmark-tmpl -> atom_test.sh. Empty\nmeans unset, so every existing cell keeps the conc*10 / conc*2\ndefaults; `NUM_PROMPTS_OVERRIDE` already existed for the regression\npath and `NUM_WARMUPS_OVERRIDE` mirrors it.\n\nTwo scenarios can now share (isl, osl, ratio) and differ only in that\nsizing, so both the config grouping key and the\none-config-per-server-key test include it -- otherwise the two bands\nsilently merge and one override is dropped.\n\nVerified: the 317 pre-existing cells expand byte-identically, and the\ncatalog test suite passes.\n\n* bench: scale the EPLB rebalance interval with the request count\n\nThe two cells differ 4x in request count (5120 vs 20480), so a shared\nrebalance_interval would give them very different numbers of rebalance\nevents over a run and make the two points hard to read together. Scale\nit with the load instead: 200 at c=512, 800 at c=4096.\n\nServer args resolve per variant, not per scenario, so the eplb-config\nmoves out of the shared model config and the entry splits into two\nvariants, each pinned to its own concurrency. They keep the same\n`-mega` suffix; every uniqueness key that matters (result filename,\ncell identity, config grouping) already includes the concurrency.\n\n* bench: cap c=4096 client load via bench_args instead of new catalog keys\n\nUse the existing variant bench_args path for --num-prompts/--num-warmups\noverrides and drop the num_prompts/num_warmups scenario plumbing.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* bench: hoist EPLB scenarios to model level\n\nDeclare the 8k1k c=512/4096 grid once on the model entry and let each\nvariant's conc band select its cell, instead of duplicating scenarios.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* change interval size\n\n* bench: use catalog scenarios when dispatch param_lists is empty\n\nManual runs defaulted to 1024,1024,128,0.8 which overrides model.scenarios\nand drops EPLB cells (conc bands 512/4096). Empty param_lists now matches\nnightly behaviour so custom-grid models run without extra inputs.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Revert \"bench: use catalog scenarios when dispatch param_lists is empty\"\n\nThis reverts commit 1bed2aa592289fbb394f363d9a80809ce4360a3c.\n\n---------\n\nCo-authored-by: JiaoliangYu <jiaolyu@amd.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci: add 10-min hang window for EPLB MegaMoE benchmark case\n\nRead ATOM_BENCHMARK_STUCK_POLLS from models.json env_vars (60 polls =\n10 min) and keep the global default at 18 polls for other benchmarks.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: JiaoliangYu <jiaolyu@amd.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-08-31T20:21:16+08:00",
          "tree_id": "065f2a6621431c4d28ceed73267f3f03a2dd9cab",
          "url": "https://github.com/ROCm/ATOM/commit/79ccec285785cac11878f59843532e62459d30d2"
        },
        "date": 1788180687592,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33391340897 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608301440 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7415,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33391340897 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202608301440 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.7392 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "jasen",
            "username": "Jasen2201",
            "email": "yajizhan@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "171de4553944a8bee86c587928e4afa1211d0448",
          "message": "Log the KV transfer hot path at debug, not info (#2092)\n\nEvery per-request and per-step step of a PD KV transfer was logged at\ninfo: the consumer's write_request, the producer's receipt of it, the\nRDMA write itself, the per-rank and all-stage write-done notifications,\nstart_load_kv, get_finished, build_connector_meta, and the per-seq\nPD transition/first-decode/decode lines in the scheduler. At 48-way\nconcurrency and pp=4 that is ~36 lines per request on the consumer and\n~16 on the producer, which buries the startup and failure lines that\nactually need reading.\n\nMove those to debug. A one-hour 4842-request run drops from 403k to 25k\ndecode lines and from 599k to 228k prefill lines (of which 196k are\nLMCache's own pin-timeout and allocation warnings, not ours).\n\nStartup and registration lines stay at info, as do every warning, error\nand exception on the transfer paths. PD backpressure also stays at info\n— it reports a real stall — but now prints every 1000 schedule ticks\ninstead of every 100.",
          "timestamp": "2026-08-31T13:47:56Z",
          "url": "https://github.com/ROCm/ATOM/commit/171de4553944a8bee86c587928e4afa1211d0448"
        },
        "date": 1788195534925,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33413428249 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202608301440 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9484 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33413428249 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608301440 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.16,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33413428249 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202608301440 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8749,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33413428249 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202608301440 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3071 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Hexiang Wang",
            "username": "whx-sjtu",
            "email": "56632993+whx-sjtu@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "0093d6c8bb07abaf18c3f0e3e74fcaa1e42ee775",
          "message": "fuse prefill dcp (#2113)\n\nSigned-off-by: whx-sjtu <xiaowang990929@gmail.com>",
          "timestamp": "2026-09-02T12:58:51Z",
          "url": "https://github.com/ROCm/ATOM/commit/0093d6c8bb07abaf18c3f0e3e74fcaa1e42ee775"
        },
        "date": 1788369325883,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9416,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33654285662 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609021444 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9393 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9522,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33654285662 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609021444 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.76,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33654285662 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609021444 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.97,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7612,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33654285662 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202609021444 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.7582 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8878,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33654285662 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609021444 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3609 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "carlus.huang@amd.com",
            "name": "carlushuang",
            "username": "carlushuang"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "d3b2a3de79e5da2a64ec7eb6857146867c510d2a",
          "message": "[Model] GLM-5.3-Flash (glm5_next) — text path on MI355X (#2051)\n\n* [atom] GLM-5.3-Flash bring-up: k-pool DSA indexer + reference harness\n\nFirst step of GLM-5.3-Flash (`glm5_next`) support. The model is not servable\nunder ATOM yet; this lands the one genuinely new op plus the reference oracle\nthe rest of the port will be built and validated against.\n\natom/model_ops/kpool_indexer.py\n  k-pool compressed DSA indexer. GLM-5.3 scores *pools* of `index_kpool`\n  consecutive keys rather than individual keys, so with index_topk=2048 and\n  kpool=4 only 512 candidates are ranked to cover 2048 tokens. Closest existing\n  ATOM code is DeepSeek-V4's Compressor, which pools the same way at\n  compress_ratio=4 with an `ape` term but is overlapping and RoPE'd; GLM's is\n  non-overlapping and NoPE (the whole text model is NoPE, qk_rope_head_dim == 0).\n\n  Verified to select byte-identical token indices to transformers'\n  Glm5NextTextIndexer on real layer-3 weights at seq 7/64/300/2048/3000 and with\n  5 and 17 tokens of left padding. seq=3000 exceeds index_topk, so real sparse\n  pool selection is exercised. This is the dense form; the paged/ragged variant\n  the scheduler wants is the follow-up, and this is its correctness oracle.\n\nrecipes/GLM-5.3-Flash.md\n  Architecture breakdown, the mapping of each component onto existing ATOM code\n  (KDA -> KimiKDAAttention + aiter kimi_delta_attn; mHC -> hc_split_sinkhorn,\n  which is a math-exact match down to the checkpoint tensor names; MoE, block\n  FP8, MTP, vision), the checkpoint->model weight remap, and remaining work.\n\n  Also records two upstream bugs found during bring-up:\n  - transformers mis-quantizes the KDA forget gate. modules_to_not_convert names\n    it model.layers.N.self_attn.f_a_proj, but the keys are under\n    model.language_model.layers.N and the glm5_next conversion mapping renames\n    those tensors to self_attn.forget_gate.f_a_proj before the FP8 quantizer\n    runs. All 68 forget-gate linears end up wrapped in FP8Linear while holding\n    BF16 weights with a freshly-initialised weight_scale_inv.\n  - kernels-community/finegrained-fp8 does not compile on gfx950 (LLVM\n    iota_range assert). Every block-FP8 Linear and the MoE experts route through\n    it, so no FP8 glm5_next forward runs on MI355X without a substitute. ATOM\n    uses its own aiter block-FP8 GEMMs and is unaffected.\n\nrecipes/glm5_3_flash/\n  Reference harness: ROCm torch 2.10 + transformers 5.16.1 image, the loader\n  that dumps oracle logits, a torch-only stand-in for the broken FP8 kernel, and\n  the parity check. Loads in ~131s on 4x MI355X and generates coherent text.\n\ntests/model_ops/test_kpool_indexer.py\n  CPU tests for causality, padding, whole-pool expansion, tail coverage and the\n  token budget. No GPU or checkpoint needed.\n\n* [atom] GLM-5.3-Flash: run the reference on aiter block-FP8, fix multi-GPU launch bug\n\nThe reference path now uses ATOM's own block-FP8 GEMM instead of the hub Triton\nkernel that does not compile on gfx950, so GLM-5.3-Flash runs end to end on\n4x MI355X through aiter kernels: 4.25 tok/s vs 2.68 for the torch dequant bundle,\nwith the top-4 next tokens identical to the torch oracle (the small logit deltas\nare FP8 activation quant, which is what the checkpoint was trained for).\n\nfp8_aiter_backend.py routes matmul / batched_matmul / grouped_matmul to\naiter.gemm_a8w8_blockscale. aiter_fp8_check.py pins it against a torch dequant\nreference on a real GLM weight (cos 0.9997 at M=1/21/256).\n\nThird bug found while wiring this up, now in the recipe as §4c: aiter kernels\nlaunch on the *current* CUDA device, not the tensor's device. With a multi-GPU\ndevice_map, accelerate moves tensors to cuda:1..3 without touching the CUDA\ncontext, so aiter reads and writes GPU 0's memory and returns NaN. Every input\nwas finite and well-scaled; only the output was garbage, and only past the first\ndevice boundary -- so the model loads, runs, and silently emits nonsense.\ntransformers guards DeepGEMM against exactly this; aiter has no such guard.\nFixed by pinning the context with torch.cuda.device(t.device) around every call.\nATOM proper is unaffected (one device per rank) but any multi-device\nsingle-process user of aiter is exposed.\n\nref_run.py gains GLM53_FP8_BACKEND / GLM53_MAX_NEW_TOKENS / GLM53_FP8_VERIFY.\nThe verify mode runs both backends on every call and reports the first\ndivergence with shapes and devices -- that is what localised the bug.\n\n* [atom] GLM-5.3-Flash runs end to end under ATOM on MI355X\n\nAdds atom/models/glm5_next.py and the engine wiring behind it. GLM-5.3-Flash\n(320B total / 18B active) now loads and generates under ATOM on 4x MI355X:\nevery one of its parameters loads, and greedy decoding produces coherent text\nthat opens identically to the transformers oracle (\"The user is asking why the\nsky appears blue ...\"). 21-token prompt, TP4, --enforce-eager: TTFT 3.12s,\nTPOT 45ms (~22 tok/s decode) -- 5.2x the 4.25 tok/s transformers reference,\nbefore CUDA graphs or MTP.\n\nThe model is assembly of components ATOM already had:\n  KDA            -> kimi_k3.KimiKDAAttention + aiter kimi_delta_attn\n  mHC            -> sparse_attn_v4.hc_split_sinkhorn + aiter mhc_pre/mhc_post\n  MLA            -> attention_mla via MLAModules\n  MoE            -> FusedMoE (sigmoid / noaux_tc), swiglu_limit=10\n  clamped SwiGLU -> swiglu_oai_split(alpha=1, beta=0, limit=10), which is\n                    exactly GLM's silu(clamp(gate)) * clamp(up)\n\nThree decisions worth knowing about, each exact rather than approximate:\n\n- DSA layers run DENSE. index_topk=2048 with index_kpool=4 selects 512 pools\n  covering 2048 tokens, so at or below 2048 tokens the indexer selects\n  everything and dense causal MLA is numerically identical. Beyond that this\n  model is not yet correct. The indexer weights are loaded (Glm5NextIndexer)\n  but unused; model_ops/kpool_indexer.py already implements and validates the\n  selection maths the sparse path will need.\n- NoPE runs on a zero-width rope slice with an identity rotary. Padding those\n  lanes with zeros would also have been exact but is impossible: qk_nope_head_dim\n  is already 256 and the CK prefill kernel caps head dims at 256.\n- The KDA output gate is folded at load. GLM factorises it (g_b_proj @ g_a_proj)\n  where Kimi-K3 has a single g_proj; both are linear with nothing between, so\n  materialising the product once lets KimiKDAAttention -- and all of its state\n  cache, TP and CUDA-graph integration -- be reused unchanged.\n\nEngine wiring, all following existing precedent:\n- config.py: glm5_next joins the multimodal text-config extraction, and\n  glm5_next_text the set of text configs this image's transformers has no class\n  for (loaded as a bare PretrainedConfig, like kimi_linear).\n- model_runner.py: registers the arch, and is_kimi_linear() -- really \"hybrid\n  MLA + KDA\", which selects KimiMLAGDNBackend -- now covers glm5_next_text.\n- llm_engine.py: glm5_next_text added to per_req_cache_model_types, as its own\n  startup assert demands for any model with a recurrent state pool.\n- gdn_attn.py: the KDA layer lists are read 0-based for GLM (Kimi numbers them\n  1-based), and the temporal state is fp32 for both, which aiter's\n  chunk_kimi_delta_attn requires and reads back verbatim.\n\nTwo things that cost real debugging time and are worth recording:\n- packed_modules_mapping must be a class attribute. model_runner remaps the\n  quant config from the class before the model exists; doing it a second time\n  from __init__ to add per-layer entries corrupts the layer pattern specs and\n  silently marks every attention projection quantized. GLM needs no per-layer\n  mapping anyway -- its MLA layers use q_a/q_b/kv_*, so a layer-agnostic\n  .q_proj/.k_proj/.v_proj -> .in_proj mapping is unambiguous.\n- Parameter names come from the module attribute path, not the `prefix` string.\n  The mHC parameters are flat on the layer in the checkpoint (hc_attn_fn), so\n  they are declared flat here; nesting them in a submodule renamed them to\n  attn_hc.fn and left them at their init values. ATOM's loader caught this\n  immediately (\"1189/1190 model parameters were NOT loaded\") -- that report is\n  worth its weight.\n\nRequires an aiter with chunk_kimi_delta_attn and mla_decode_fwd(causal=...);\nrocm/atom-dev:nightly_202608270231 or newer.\n\n* [atom] GLM-5.3-Flash: validate the ATOM port against the reference layer by layer\n\nAdds the validation harness and records what it says. Headline: ATOM's forward\ntracks the transformers reference to cosine >= 0.9997 at every one of the 45\nlayers, and does not degrade with depth -- which is the property that separates\na sound port from a mis-wired one.\n\n  layer   0     3     7    11    19    27    35    43    44\n  cosine  .99972 .99976 .99970 .99999 1.00003 .99999 1.00002 .99998 .99998\n\ncompare_layers.py drives that: it hooks the reference's decoder layers and diffs\neach against ATOM's ATOM_FWD_DUMP output. Two traps it now handles, both of which\nproduce convincing-looking nonsense:\n\n- ATOM_FWD_DUMP_ONE_SHOT defaults on and writes only the FIRST call, which is the\n  warmup forward over 16384 dummy tokens. Comparing against that reports cosine\n  0.08 at layer 0 and reads as a catastrophic bug. Dump with ONE_SHOT=0 and pick\n  the call whose row count matches the prompt.\n- Teacher-forced rank-1 agreement stops meaning much once two implementations\n  fork. score_atom_tokens.py scores ATOM's tokens under the reference and gets\n  67% rank-1 / mean p 0.58, versus a 98.4% / 0.86 baseline from rescoring the\n  reference's own torch-FP8 output with the aiter-FP8 backend. That gap is mostly\n  an artifact: the baseline never forks, while ATOM forks at position 4 on\n  ' why' (p 0.63) vs ' about' (p 0.11) -- a genuinely split distribution -- after\n  which the reference is grading a prefix it would not have written. The\n  per-layer cosines are the load-bearing evidence; this number is not.\n\nOne real numerical gap found and measured, not yet fixed: GLM clamps its expert\nSwiGLU at +-swiglu_limit (10.0), but only ATOM's flydsl and mori MoE paths plumb\nswiglu_limit -- the default standard/CK path drops it. Instrumenting the\nreference shows the clamp binds on under 0.001% of elements (max |gate| 19.6,\nmax |up| 14.2), so it is small but real. Dense layers 0-2 are unaffected; they go\nthrough swiglu_oai_split.\n\nAlso: GLM53_DISABLE_FUSED_MHC=1 forces the torch mHC path for bisecting (it\nproduces the same output as the fused aiter kernels, at 2.8x the decode cost),\nand atom_run.py gained --logprobs plus a dump of its generated ids.\n\nrecipes/GLM-5.3-Flash.md is rewritten for the new status: how to run it, the\nmeasured numbers, and what is left (contexts past index_topk, swiglu_limit, MTP,\nvision, CUDA graphs).\n\n* [atom] GLM-5.3-Flash: vision tower\n\nAdds atom/models/glm5_next_vl.py -- the 24-layer ViT, 2-D rope, packed\nvariable-length attention, 2x2 spatial merge and projection into the language\nmodel's 4096-wide embedding space -- and wires it into\nGlm5NextForConditionalGeneration behind the engine's existing multimodal\ncontract (get_vision_embeddings / merge_multimodal_embeddings).\n\nValidated against transformers' Glm5NextVisionModel with the real\nmodel.visual.* weights, on the merged [n_tokens, 4096] output that gets\nscattered onto image placeholders:\n\n  fp32 + SDPA   bit-exact on all four grids (max|d| = 0.00000)\n  bf16 + aiter  cos .9941 - .9998\n\nThe fp32 row is the assertion: same kernel as the reference and no BF16\nrounding, so it isolates the maths -- patch embed, the block-major 2-D rope\nlayout, 24 blocks, clamped SwiGLU, the merge, downsample conv and merger. The\nbf16 row is the serving path, reported not asserted; it carries aiter\npacked-varlen vs SDPA plus ATOM's single fused [gate|up] GEMM vs the\nreference's two, compounded over 24 blocks on random patches far worse\nconditioned than real image input.\n\nTwo things worth recording:\n\n- config.py: when this image's transformers has no class for the architecture,\n  get_hf_config fell through to _multimodal_config = None, which left the model\n  with no vision_config and no way to build a tower. It now rebuilds the\n  multimodal config from the raw dict, promoting sub-configs to\n  PretrainedConfig so attribute access works either way.\n- The model's packed_modules_mapping rewrites .gate_proj / .up_proj to\n  .gate_up_proj by substring, so it hits the vision tower too. Leaving the\n  tower's projections unfused silently dropped 98 tensors (24 blocks x 4, plus\n  the merger's 2) -- the load report caught it. They are fused here, with a\n  plain nn.Linear carrying a (param, tensor, shard_id) weight_loader rather\n  than MergedReplicatedLinear, so the tower stays usable without an initialised\n  TP group (the parity harness has none).\n\nLoad is clean: all 1614 parameters load, no checkpoint tensor dropped, and the\ntext path is unchanged (TTFT 3.15s, TPOT 46ms).\n\nStill missing for actually serving an image: Glm5NextProcessor only exists in\ntransformers >= 5.16 while ATOM pins 5.12.1, so nothing turns an image into\npixel_values + image_grid_thw, and model_engine/multimodal.py has no glm5_next\nbranch. Recorded in recipes/GLM-5.3-Flash.md section 7.\n\n* [atom] GLM-5.3-Flash: move the bring-up harness to tools/, add a raw-prompt runner\n\nThe harness is tooling, not a recipe, so it moves from recipes/glm5_3_flash/ to\ntools/glm5_3_flash/ alongside the other standalone scripts. It does not belong\nin tests/ either: everything there runs on CPU with aiter mocked, while these\nneed four GPUs and the 306 GiB checkpoint. recipes/GLM-5.3-Flash.md stays where\nrecipe docs live and now points at the new location.\n\nAdds raw_prompt_offline.py: feeds an un-templated prompt through the offline\nengine. atom_run.py applies the chat template, but GSM8K is scored on\n/v1/completions with a plain few-shot prompt, so this isolates whether a\nserved-path failure is in the model or in serving -- same prompt, same weights,\none request, no scheduler.\n\n* Fix GLM-5.3-Flash accuracy: pad the NoPE rope block to 64\n\nGLM-5.3-Flash is NoPE (`qk_rope_head_dim == 0`), and this port expressed that\nas a zero-WIDTH rope slice. Measured over all 1319 gsm8k questions that scored\nflexible-extract 0.0099 / strict-match 0.0000; it now scores 0.9682 / 0.9689.\n\nThe zero-width representation fails in two independent ways:\n\n* The paged MLA entry is sized `kv_lora_rank + qk_rope_head_dim`, so it came out\n  512 while aiter's asm decode kernel is built for a 576-wide query. That kernel\n  asserts the 576 only on the gfx1250 path and `cfg_mla_asm` never dispatches on\n  head_size, so on gfx950 the mismatch is computed rather than rejected. 69% of\n  replies came back empty and, of the rest, an extraction-free audit found the\n  gold value in only 8.8% (98.0% after this change). Prefill was unaffected --\n  it goes through head-dim-generic `flash_attn_varlen` -- which is why a\n  prefill-only per-layer cosine check reads 0.9997 on a broken model.\n* `KV_PeDim == 0` turns every `tl.arange(0, KV_PeDim)` into `arange(0, 0)`,\n  which Triton rejects at compile time, and upstream aiter's three\n  `gather_kv_b_proj` kernels carry no guard for it. It fires only on the\n  cached-prefix prefill path, so a single-prompt run passes and any concurrent\n  one dies ~15 s in with `NameError('kv_pe_data is not defined')`.\n\nSo materialize the rope block at `_ROPE_PAD = 64` lanes and hold it at zero.\nThe objection that ruled this out before -- `qk_nope_head_dim` is already 256\nand CK caps head_dim at 256 -- conflates two constraints that apply to\ndifferent tensors: the latent/cache/decode side wants 576, the per-head\nqk/prefill side wants <= 256. `MLAModules.rope_is_zero_pad` makes the MLA drop\nthe zero lanes at every `flash_attn_varlen_func` site, which is exact because\nthe lanes are identically zero, so both widths are satisfied at once. All five\nsites are patched: prefill has plain, cached-single-pass and chunked\ncontext/suffix variants, and a short-prompt smoke test only reaches one.\n\nThe padded width has to be declared to the cache allocator as\n`config.mla_kv_entry_dim`. `KimiMLAGDNBackend` shadows the plain MLA allocator\nand sizes the pool from the raw config, so without it the pool is built 512\nwide under a 576-wide write and the server dies at startup. `aiter_mla` grows a\n`mla_kv_entry_dim()` helper that prefers the declared width and falls back to\nthe old expression, leaving every other MLA model unchanged.\n\n`_ZeroRopePad` appends the pad at call time and is deliberately not an\n`nn.Module`: wrapping `q_b_proj` in one inserts a level into the parameter path\nand the weights then silently never load.\n\nAlso widens `TritonMLAMetadataBuilder.set_mla_persistent_worker_buffers` to take\n`**kwargs`. That is a pre-existing bug on main, unrelated to this model: the\naiter caller passes `is_cp_round_robin`, so the Triton MLA path dies at init for\nany hybrid model and this port had no working fallback backend.\n\nAdds the `GLM-5.3-Flash` CI accuracy entry (baseline 0.9682, threshold 0.94) so\nthe number is guarded, and records it in the recipe. Verified with the standard\nCI config -- TP8, bf16 KV, max-num-batched-tokens 2048, 32 concurrent -- which\nis the configuration that used to crash.\n\n* Add the k-pool sparse indexer so GLM-5.3-Flash serves past 2048 tokens\n\nContexts at or below `index_topk` (2048) were already exact: top-k selects\nevery pool, so the expansion yields every token position and dense causal MLA\nis numerically identical. Past that threshold the pooled selection decides what\nthe model attends to, and it was not implemented -- so long context was\nsilently wrong rather than refused.\n\nThis ports the measured implementation from the parallel GLM-5.3-Flash port:\n\n* `model_ops/glm5_next/kpool.py` -- the pooled ops. One cached entry per\n  `index_kpool` tokens: a per-dimension softmax over the pool weighted by\n  `index_kpool_compress_gate` plus the per-slot `index_kpool_compress_ape`\n  bias, Hadamard-rotated and FP8-quantized. `model_ops/kpool_indexer.py` stays\n  as the dense `transformers`-parity oracle it was written to be, off the\n  serving path.\n* `Glm5NextIndexer` becomes a real `Indexer` subclass driving that path, with\n  the NoPE override (no rope component to split or rotate) and a guard that\n  REFUSES the regime where pooled and token-granular top-k genuinely differ\n  rather than quietly returning the fallback.\n* `KimiMLAGDNBackend` grows the pooled index cache sizing and the per-request\n  tail slots. The tail rides the KDA state pool rather than a paged cache.\n* `glm5_kpool_block_size()` sets the KV block to `index_kpool * 16 = 64`.\n  `deepgemm_fp8_paged_mqa_logits` is correct only in its preshuffled layout,\n  which needs the per-block index row count to be a multiple of 16; a 16-token\n  block gives 4 rows and forces the index cache back to one row per token.\n\nThree wiring points were needed beyond the ops themselves, and each failed in a\nway worth recording:\n\n* `is_deepseek_v32` -- which is what binds the index cache -- was gated on\n  `use_mla`, but this model is served by the Kimi MLA+GDN hybrid backend and so\n  sets `use_kimi_mla` instead. A sparse indexer is orthogonal to that choice.\n  Without it `sparse_kv_indptr` stays None and decode dies in\n  `mla_decode_stage1_asm_fwd`.\n* MLA does not call the indexer; the model's forward has to drive it. Missing\n  that call is silent: `is_sparse=True` makes MLA read a selection buffer that\n  nothing ever fills, so short contexts stay perfect and only long ones break.\n* The `sparse_attn_indexer_kpool` custom op and its `mutates_args` registration\n  must be present, or inductor is free to hoist the MLA read above the in-place\n  pooled cache write.\n\nMeasured, all 1319 gsm8k questions, chat + fewshot_as_multiturn, TP8, bf16 KV:\n\n    3-shot  @2048  0.9682 / 0.9689   (dense, unchanged by this commit)\n    16-shot @8192  0.9659 / 0.9666   (pooled)\n\nOnly the 16-shot row exercises pooling: 3-shot prompts are ~389 tokens, so they\nnever reach `index_topk` and the pooled selection is computed and discarded. A\nshort-context score shows only that the pooled writes did no harm. Long-context\nretrieval additionally checked with a control at 6166 tokens -- two different\nsecrets in the same prompt shape, each recovered exactly, so it is retrieval\nrather than a guess.\n\nAdds the `GLM-5.3-Flash-kpool-16shot` CI entry (baseline 0.9659, threshold 0.94)\nbeside the 2048 one, which does not cover this path.\n\n* Gate the pooled path in PR CI, and fix claims the last two commits falsified\n\n`GLM-5.3-Flash-kpool-16shot` moves from `nightly` to `pr`. The pooled indexer is\nthe part of this port with the least static coverage -- there is no bit-exact\nunit test for `model_ops/glm5_next/kpool.py` on this branch -- so it is the part\nthat most needs an end-to-end gate on every PR. The dense `GLM-5.3-Flash` entry\nstays nightly; note that this leaves the dense-only regime (context at or below\n`index_topk`) uncovered by PR CI.\n\nStale claims, each left false by the two commits before this one, and each of\nthem the kind that reads as fact to the next person:\n\n* `atom_run.py` said \"v1 of this model is only exact at or below index_topk\n  (2048) tokens\". The k-pool path lifted that.\n* The module docstring said the vision tower was \"not yet wired\". It is built\n  and loaded from `model.visual.*`; what is missing is upstream of it -- nothing\n  turns an image into `pixel_values` -- so the tower cannot be reached at\n  serving time. Naming the actual gap is the useful form.\n* §2's mapping table pointed at `model_ops/kpool_indexer.py` as the k-pool\n  implementation. That is the dense `transformers`-parity oracle; the serving\n  path is `model_ops/glm5_next/kpool.py`.\n* §7's preamble pinned `--max-model-len 2048` while the table below it lists an\n  8192 row.\n\nAlso states the coverage gap plainly in §3, because it is not visible to a\nreviewer: the k-pool code that serves has no bit-exact test here, and a gsm8k\nscore cannot pin what one would -- the pooling softmax being per-dimension\nrather than per-slot, the Hadamard being orthonormal, and the pool/tail slot\narithmetic all have wrong spellings that still produce plausible keys and a\nscore in the right range.\n\nDocumentation and CI config only; no behaviour change.\n\n* Silence BLE001 on the multimodal-config fallback so PR ruff passes\n\nThe ruff job runs reviewdog with `-filter-mode=diff_context -fail-on-error=true`,\nso any finding on a line inside this PR's hunks fails it -- including lines the\nPR only touches as context. `get_hf_config`'s broad `except Exception` is one:\nunchanged itself, but sitting in the hunk that rebuilds `_multimodal_config`.\n\nThe catch is deliberate and stays. `AutoConfig.from_pretrained` raises whatever\nthe architecture's own code raises when this image has no class for it, so\nenumerating the types would be guesswork that silently stops handling one. Marked\nwith the reason, matching the `# noqa: BLE001 - <why>` convention already used\nacross `atom/diffusion/`.\n\n* Give a PAGE unit the index-cache regions it was priced with\n\nPR CI's GLM-5.3-Flash-kpool-16shot job never reaches the eval: every\nrank dies in `allocate_kv_cache`, before a single request.\n\n    RuntimeError: a PAGE unit is 836352 B but this pool gives a logical\n    block 11 rows x 73728 B = 811008 B; the two disagree about block\n    granularity\n\nNeither side is wrong alone. This branch put GLM-5.3's sparse indexer\nkey cache in the paged pool, so `sub_pool_specs` prices a block with it\nin -- 11 indexer layers x 16 pooled rows x 144 B = 25,344 B on top of\nthe 11 MLA rows, which is the 836352/811008 gap exactly. Meanwhile main\ngained `_page_unit_regions`, the destination side of K3's PAGE-backed\nKDA checkpoints, and it describes a unit as the MLA rows alone -- true\nfor K3, which has no indexer. The two only meet in the merge, and the\nequality between them is the assertion that fires.\n\nNaming the shorter list is not a smaller, safer copy:\n`units_per_checkpoint` is `ceil(image_bytes / page_unit_bytes)`, priced\nagainst the whole block, so regions covering 811,008 of every 836,352\npriced bytes leave the tail of every image with nowhere to land. So the\nindex cache is named here too, the way the DSV4 builder names its\nindexer pools. Its block axis is the logical block a unit id already\ncarries -- no `block_ratio` conversion, unlike the MLA side -- so a unit\nowns one contiguous region per indexer layer, the layers a fixed stride\napart: the same affine answer the MLA rows give. The region list now\nsums to the priced 836,352 B exactly.\n\nThe check stays, since it is the one relation that cannot hold if the\ngranularity is wrong, and gains the index term in its message so the\nnext mismatch says which pool is short.\n\nTests: ten cases over a stub whose indexer shares the pool -- addresses\nagainst what slicing gives, the region sum against the price, a unit\npriced without the index cache refused, a model without an indexer left\nwith the MLA regions alone, both pools in the cache key, and a\nstore/restore round trip whose image genuinely spills into the index\nregions and leaves every block past it untouched.\n\n* Read the dense last-page lengths only where a prefill has them\n\n`_forward_prefill_mla` derived its sequence count from\n`attn_metadata.kv_last_page_lens` before splitting dense from sparse. That\narray is per SEQUENCE and the prefill builder fills it only for a drafter or a\ncached prefix; a sparse (DSA) prefill has neither in the common case and\ncarries its own per-QUERY `sparse_kv_last_page_lens` instead, which the branch\nthree lines below substitutes for exactly that reason. So the read landed on\n`None` and took down all eight ranks:\n\n    n_seqs = attn_metadata.kv_last_page_lens.shape[0]\n    AttributeError: NoneType object has no attribute shape\n\nGLM-5.3-Flash is the first model in CI to reach it. It is sparse, has no MTP\ndrafter yet, and serves with prefix caching off (its KDA state is\nper-request), so every request past `index_topk` = 2048 tokens crashed the\nengine -- which is every 16-shot GSM8K prompt, on the first one.\n\nThe value it computed was dead on that path anyway: the only use is cutting\n`cu_seqlens_q`, and sparse replaces that with `sparse_cu_seqlens_q` regardless.\nMove both into the dense branch, where the array is present because the kernel\ncall itself needs it.\n\nReproduced and verified on 8x MI355X, GLM-5.3-Flash TP8, the CI accuracy\nconfig verbatim: gsm8k 16-shot pooled over all 1319 questions, previously dead\nbefore the first response, now flexible-extract 0.9583 / strict-match 0.9591\nagainst a 0.94 threshold.\n\n* Drop the bring-up harness and the test report that rode in with it\n\n`tools/glm5_3_flash/` was scaffolding for building a transformers oracle to\ndiff this port against. That job is finished and its results are in the recipe;\nwhat would ship is 1409 lines that nothing in ATOM imports, no test exercises,\nand CI never runs.\n\nIt could not be run from ATOM anyway. The harness needs `transformers>=5.16`\nfor `glm5_next` while ATOM pins 5.12.1, so its own Dockerfile builds a separate\nimage; five of the eleven files exist only to work around `finegrained-fp8`\nfailing to compile on gfx950 (recipe section 4b), and `vision_parity.py` covers\na tower that no input path reaches yet. `atom_run.py` and `raw_prompt_offline.py`\nduplicate `atom.examples.simple_inference` and the offline engine, differing\nonly in using the oracle prompt. Code that cannot run in this repository's\nenvironment and has no caller does not get maintained; it gets believed, and\nthen found stale.\n\n`unit-report.xml` is a 745 KB pytest JUnit artifact. `run_unit_tests.sh` writes\nit into the workspace root, and it was committed by accident in 545593a76 with\nfour failures recorded inside it. #1662 removed one of these before, so this\nadds a .gitignore rule rather than relying on care.\n\nThe recipe keeps every measurement and now stands on its own: section 5 says\nwhat rebuilding the oracle takes, including the two non-obvious parts (the FP8\nkernel replacement, and that having both backends is what exposed the aiter\nmulti-GPU bug of section 4c); sections 3 and 6 say which results are bring-up\nfindings and which are the standing CI guard. The quickstart now runs\n`atom.examples.simple_inference`, verified on GLM-5.3-Flash at TP4.\n\n* Fix GLM-5.3 k-pool state consistency\n\nPreserve partial pool state across checkpoint, relocation, and chunk boundaries so long-context requests cannot consume stale cross-request data. Align configuration and quantization edge cases with their existing contracts.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Format GLM-5.3 review fixes\n\nApply the repository's Black formatting so the correctness fixes pass PR pre-checkin.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Fix GLM-5.3 second-pass review findings\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Format GLM-5.3 environment settings\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Refactor GLM-5.3 model into ATOM style\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Size the chunked-prefill K workspace from mla_kv_entry_dim\n\nThe has_cached chunked-prefill workspace was still sized from the raw HF\nconfig, `qk_nope_head_dim + qk_rope_head_dim`. That is the one place the\nNoPE widening was not swept into: the pool allocator and every\nflash-attention call site already go through `mla_kv_entry_dim` /\n`rope_is_zero_pad`, and this buffer is fed to the gather at three call\nsites, so it was the last raw-config geometry left on the MLA path.\n\nFor GLM-5.3-Flash the config deliberately holds `qk_rope_head_dim` at its\ntrue 0 -- the indexer has to stay NoPE -- and the rope block is widened to\na 64-lane zero pad on the MLA side only. The raw sum therefore gives 256\nwhere the kernels want 320.\n\nIt does not fail as a size mismatch. `gather_kv_b_proj` takes the rope\nwidth from its DESTINATION buffer (`qk_nope_pe_dim = k_prefix.shape[-1]`)\nand the nope width from the kv_b_proj weight, so a 256-wide workspace\nagainst a 256-wide nope half makes `KV_PeDim = 0` and Triton rejects the\nresulting `tl.arange(0, 0)` at compile time -- exactly the failure the\n`_ROPE_PAD` note in glm5_next.py warns about, one kernel below where the\nwidth is chosen. The line right after the gather already calls\n`_drop_rope_pad` on this buffer, so the surrounding code was written for\nthe padded width; only the allocation disagreed.\n\n`mla_qk_head_dim` derives the rope width from `mla_kv_entry_dim` instead,\nwhich is the declared padded width. For a real-rope model that reduces to\nthe sum it replaces, so no shipped model changes shape.\n\nThe line dates to #911 and only became wrong when a NoPE model arrived, so\nit is not reachable on main today. Note also that it needs a CACHED prefix\nto fire, which `--no-enable_prefix_caching` in the CI entry suppresses --\nCI would not have caught this.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* Run the GLM MoE router in fp32\n\nATOM had no reference to `moe_router_dtype` anywhere, so the router ran at\nthe model dtype. That is wrong for every `glm_moe_dsa` model, and the\ndamage is not in the gate logits but in the `noaux_tc` correction bias.\n\nIts 256 values sit in a narrow band riding a large offset -- measured on\nGLM-5.3-MXFP4 layer 10: min 6.817, max 7.063, 238 distinct values. bf16's\nULP at ~7 is 1/64, four orders of magnitude coarser than the ~6e-6 median\nspacing, so loading that tensor into a bf16 parameter collapses 238\ndistinct values onto 8 and discards almost all of the selection signal it\nexists to carry. Every GLM-5.x checkpoint on disk ships it as fp32, and\nGLM-5, 5.1, 5.2 and 5.3 all share the same [6.02, 8.11] range.\n\nvLLM forces fp32 routing for this model_type unconditionally, including\nfor GLM-5/5.1/5.2, whose configs predate `moe_router_dtype` and so cannot\nask for it; keying on model_type rather than the config key matches that\nand keeps those generations correct. ATOM already did this for `glm4_moe`\nand `glm5_next`, both of which build the gate and the bias in fp32 --\n`deepseek_v2.py` was the one GLM path that missed it.\n\nThe dtype must be set at parameter CREATION. The loader casts the\ncheckpoint tensor into whatever the parameter holds, so an fp32 bias\nlanding in a bf16 parameter is rounded once, on load, and the existing\n`.to(torch.float32)` calls in the MoE backends then widen a number whose\nlow bits are already gone.\n\nGate output and bias are not independently choosable: aiter's\n`biased_grouped_topk` dispatches on `gating_output.dtype()` and then\nreinterpret_casts `correction_bias` to that same `scalar_t`, so an fp32\ngate with a bf16 bias would read the bias buffer at double width. One\ndtype governs both, and `ReplicatedLinear.forward` already accepts\n`otype`. Non-GLM models resolve to None and are untouched, keeping both\n`torch.empty` and the gate call byte-identical.\n\nMeasured on GSM8K, and it is NOT a scores change: paired McNemar over all\n1319 questions gives b=7/c=6 (p=1.00) in chat 5-shot and b=52/c=56\n(p=0.77) in 3-shot completions. Two runs of the UNFIXED code scored 0.9719\nand 0.9773 in chat, a wider gap than the change produces, so aggregate\nrates cannot speak to this either way. This is a faithfulness fix; GSM8K\nsimply does not probe routing quality. It costs +0.14-0.29 ms per decode\nstep across 75 MoE layers, inflated because aiter carries no tuned config\nfor the fp32-output gate shape and falls back to a torch path.\n\nGLM-5/5.2 CI baselines were measured on the old routing numerics and\nshould be re-confirmed.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* Gate GLM-5.3 accuracy in CI, and drop the redundant Flash entry\n\nGLM-5.3 (`glm_moe_dsa`) ran on ATOM but had no accuracy entry and no\nrecipe, and its MXFP4 checkpoint ships with no evaluation on its model\ncard at all. Adds GLM-5.3-FP8 (tp8, baseline 0.9719) and GLM-5.3-MXFP4\n(tp4 + ptpc_fp8 online quant, baseline 0.9765), both over all 1319\nquestions on 8xMI355X.\n\nBoth must run the chat client, not the default raw-completions one.\nGLM-5.3's template ends `<|assistant|><think>` and the server reports that\nit has no switch for reasoning, so few-shot completions suppress the\nreasoning the model is trained to do: the same checkpoints score 0.9136\n(MXFP4) and 0.9234 (FP8) that way, which would fail this threshold on a\nhealthy model. Chat is also far steadier -- two runs of identical code\ndisagree on 13 of 1319 questions in chat versus 108 in 3-shot completions.\n\nMXFP4 tracks its FP8 source (0.9765 vs 0.9719), so the quantization costs\nnothing detectable here.\n\nThe short-context GLM-5.3-Flash entry is removed in favour of the 16-shot\nkpool one. Below index_topk the indexer selects every token and\nattention_mla runs dense, so that entry exercised a strict subset of the\n16-shot path while costing a second 8-GPU nightly.\n\nThresholds are set to 0.96 as requested. This is comfortable for the two\nGLM-5.3 entries (~1.6pp of headroom below the worst observed run) but\nTIGHT for GLM-5.3-Flash-kpool-16shot: its baseline is 0.9659 and repeat\nruns of identical code have landed at 0.9613/0.9629/0.9644, so the worst\nobserved run clears 0.96 by 0.0013 and that entry should be expected to\nflake. It was 0.94 before.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* Modernize an annotation this PR pulled into ruff's diff context\n\nCI runs ruff through reviewdog with `-filter-mode=diff_context` and\n`-fail-on-error=true`, so a finding fails the PR whenever it lands on a line\ninside the diff -- including lines this PR never edited. Adding\n`_moe_router_dtype` directly above `_can_fuse_indexer_wk_weights_proj` brought\nthat function's pre-existing `Optional[QuantizationConfig]` into the context\nwindow, and UP045 fired on it.\n\n`Optional` still has 71 other uses in this file, so the import stays live and\nnothing else in the diff moves.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* Fix GLM-5.3 third-pass review findings\n\nFinding 1 (raw-config chunk workspace) was already fixed; this covers 2-5.\n\n2. Bound the decode index conversion to the request's own output region.\n   `_convert_req_index_to_global_index_kernel` gated its store on\n   `indice_id < kv_len`, which counts entries on the INPUT side and is not the\n   width of the output region -- that is `page_kv_indptr[b+1] - [b]`, since the\n   output is packed by that indptr. A pooled selection makes the two diverge\n   (the row is padded to `round_up(index_topk + kpool - 1, 128)` = 2176 columns\n   while the region holds at most 2051) and a long context pushes kv_len past\n   both, so every column stored. The surplus columns are top-k padding, -1,\n   which `tl.where(out_val >= 0, ...)` maps to cache slot 0 -- written over the\n   START of request b+1. `OUT_NUMEL` only caught the final request, so it was\n   silent for every other one. Now masked by `out_offset < out_kv_end`, which is\n   a no-op wherever the two widths already agree.\n\n3. Widen `_is_kda()` to both KDA models. Its two siblings in the same file\n   (`gdn_attn.py:129`, `:331`) were widened for GLM-5.3-Flash and this one was\n   not, so it answered \"not KDA\" for a KDA model and\n   `_replayssm_buffer_shapes()` sized the ReplaySSM record buffers for the wrong\n   head geometry -- an out-of-bounds write reachable with\n   `ATOM_ENABLE_REPLAYSSM=1`. Swept the tree: no `== \"kimi_linear\"` test remains.\n\n4. Let `--load_dummy` start. The KDA shard-coverage check exists to catch a\n   checkpoint that supplied only part of q/k/v, but dummy loading never runs a\n   weight_loader, so the set is empty by design and all 34 KDA layers refused to\n   start. Skipped when `load_dummy` is set; the gate fold still runs, so the\n   layer keeps the shape and dtype it would otherwise have had.\n\n5. Guard both sparsity-off knobs the same way, at startup. `ATOM_GLM5_KPOOL=0`\n   raised `NotImplementedError` from inside `forward_impl`, which takes the\n   engine down mid-batch rather than refusing a request the way `envs.py` and\n   `docs/environment_variables.md` both describe; `ATOM_GLM5_FORCE_DENSE_MLA`\n   had no length guard at all despite being documented as short-context only, so\n   the two failed in opposite directions. Both are now validated in\n   `Config.__post_init__` against `max_model_len`, which already bounds\n   `max_seqlen_k`: the launch fails cleanly with a message naming the fix, and a\n   per-forward branch leaves a 45-layer hot path.\n\nUnit suite unchanged at 4831 passed / 14 failed; those 14 fail identically on\nplain origin/main (they arrived with #1965 / #2113, after the review's measured\n4902/0). black and the diff-context ruff gate are clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* Keep the new unit tests off the AITER import path so CI can run them\n\nThe Pre Checkin unit-test job failed with pytest exit code 2 -- a COLLECTION\nerror, not test failures. It runs on a plain CPU runner with no AITER, and the\ntwo tests added for the round-3 fixes imported their subjects from modules that\npull AITER at module scope (`aiter_mla.py:11`, `deepseek_v2.py:30`), so both\nfiles errored during collection and took the whole run down.\n\nReproduced locally by blocking `aiter` on the meta path: \"Interrupted: 2 errors\nduring collection\", exit 2, matching CI.\n\n`importorskip` would have turned the job green while leaving the tests unrun,\nwhich is the complaint the last two reviews already made about this PR's test\nsurface. Moved the subjects instead, into modules that need nothing but the\nconfig:\n\n* `atom/model_ops/mla_geometry.py` -- `mla_kv_entry_dim`, `mla_qk_head_dim`,\n  `aligned_index_cache_dim`. Pure integer arithmetic on config fields.\n* `atom/models/moe_router.py` -- `moe_router_dtype`. Needs torch and the\n  config, nothing else.\n\nBoth follow the reasoning already written down in `atom/model_ops/__init__.py`,\nwhich resolves its attention frontend lazily for exactly this purpose.\n`kimi_mla_gdn_attn` now imports the geometry helpers straight from the light\nmodule rather than through `aiter_mla`, so no re-export is left dangling.\n\nVerified with AITER blocked: both modules import with zero `aiter.*` in\nsys.modules, and all 8 tests run and pass. Local full suite is unchanged at\n4831 passed / 14 failed -- those 14 fail identically on plain origin/main.\nblack clean, diff-context ruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* Guard the new unit tests with importorskip(\"aiter\") instead of relocating them\n\nReverts the module split from 6b0e5d464 and takes the simpler route requested:\nthe two tests added for the round-3 fixes now guard on `pytest.importorskip\n(\"aiter\")` before importing their subjects, matching\n`tests/plugin/test_vllm_mha_backend.py`.\n\nThe Pre Checkin unit-test job runs on a CPU-only runner with no AITER, and\n`aiter_mla.py` and `deepseek_v2.py` both import AITER at module scope, so\ncollecting these files raised `ModuleNotFoundError` and pytest exited 2 --\na collection interrupt, which fails the whole job rather than one test.\n\n`mla_geometry.py` / `moe_router.py` are gone again; `mla_kv_entry_dim`,\n`mla_qk_head_dim`, `aligned_index_cache_dim` and `_moe_router_dtype` sit back\nwhere they were, and `kimi_mla_gdn_attn` imports the geometry helpers from\n`aiter_mla` as before, so the production import graph is exactly what it was\ntwo commits ago.\n\nTrade-off, recorded because it is the known cost rather than an oversight:\nthese 8 assertions now SKIP on the CPU runner instead of executing, so they\nonly ever run on a machine with AITER. Verified both directions -- with AITER\nblocked they report as 2 skips and the run exits cleanly; with AITER present\nall 8 pass.\n\nblack clean (682 files), diff-context ruff clean, no `noqa` needed: the repo's\nruff config does not enable E402, so `importorskip` ahead of the imports is\naccepted as-is.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* Fix GLM-5.3 fourth-pass review findings\n\nRound 4 was taken at a883ea8b1, so three of its items were already fixed by\nb01d4232a / cf023234d: `_is_kda()` widening, `_assert_kpool_regime` raising\nfrom inside the forward, and finding 1 (the two new test files aborting the\nwhole CI unit run -- now guarded with `importorskip(\"aiter\")`). The rest:\n\n2. `_moe_router_dtype` now matches the sibling predicates in this file and\n   accepts the MTP draft. `SpeculativeConfig._MTP_TYPE_MAP` rewrites\n   `glm_moe_dsa` to `deepseek_mtp` while keeping the GLM-only\n   `index_share_for_mtp_iteration` marker, so a model_type test alone left the\n   draft router in bf16 against an fp32 target -- different experts selected on\n   each side and a lower acceptance rate, which shows up as a throughput\n   regression while task accuracy stays clean.\n\n4. Fake-EPLB's synthetic router table is cast to the dtype of the logits it\n   replaces. It is built once at the default dtype, and this PR's own docstring\n   states the invariant it broke: `biased_grouped_topk` dispatches on\n   `gating_output.dtype()` and reinterpret_casts `correction_bias` to that\n   scalar_t, so a bf16 table against an fp32 bias read that buffer at half\n   width. Stating an invariant and leaving a path unswept was the actual\n   mistake.\n\n5. `hybrid_mla_layers` no longer treats an empty list as the hybrid layout.\n   `[] is not None`, so a config without `full_attn_layers` took the hybrid\n   branch with zero MLA layers and every index-cache region was numbered on top\n   of the KV regions instead of after them -- a P/D transfer would write index\n   bytes into KV rows. The adjacent length check cannot catch it because both\n   sides derive from the same empty list.\n\n6. Not a defect, and now recorded so it is not re-raised. `_drop_rope_pad`\n   hands non-contiguous slices to five flash-attention sites; measured on\n   gfx950, the output is bit-identical to a `.contiguous()` copy (max abs diff\n   0.0), so the kernel takes its row pitch from the stride, and the call is\n   ~1.5% slower at 4096 tokens -- far cheaper than materializing K per chunk\n   per layer. Written into the docstring with the numbers.\n\n8. The accuracy manifest. Reverted the `0.90 -> 0.9` reformat on gpt-oss-120b\n   (x2) and Llama-3.3-70B: that was a `json.load`/`json.dump` round-trip in my\n   own edit script, and those three entries are now byte-identical to main\n   again. Separately, `GLM-5.3-Flash-kpool-16shot` keeps threshold 0.94 rather\n   than the 0.96 asked for earlier: it is a `pr`-level gate, and repeat runs of\n   IDENTICAL code measured 0.9613/0.9629/0.9644/0.9659, so 0.96 clears by\n   0.0013 in the worst case and would fail roughly one unrelated PR in four.\n   Baseline moved to the 0.9613 measured on this tree.\n\nAlso modernized one annotation that finding 2's edit pulled into ruff's\ndiff_context window, the same way a883ea8b1 did.\n\nLocal suite unchanged at 4831 passed / 14 failed; those 14 fail identically on\nplain origin/main. black clean (682 files), diff-context ruff clean, catalog\nschema valid.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* Modernize three more annotations ruff 0.16.5 flags in the diff context\n\nThe Ruff check failed on d77ef46fd while my local replay of the same gate\nreported clean. Cause: CI does `pip3 install ruff` and got 0.16.5, this\ncontainer had 0.16.3, and 0.16.5 reports UP045 on annotations the older build\nleft alone. Reproduced by installing 0.16.5 into a scratch venv and re-running\nthe gate, which surfaced the same finding CI did.\n\nThree `Optional[...]` annotations in `DeepseekV2MoE` are now `X | None`. All\nthree are pre-existing lines that this PR's edits pulled into ruff's\n`diff_context` window -- the same mechanism as a883ea8b1, which is why the\ngate fails on lines the PR never meant to touch. `Optional` still has 68 uses\nin the file, so the import stays live.\n\nChecked with a +/-10 line window as well as CI's +/-3, so a slightly wider\ncontext in reviewdog will not surface another one.\n\nblack clean, catalog valid, local suite unchanged at 4831 passed / 14 failed.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-09-03T11:19:53+08:00",
          "tree_id": "4210fe59cc2b85a182df3242f7d341f3a30ea43a",
          "url": "https://github.com/ROCm/ATOM/commit/d3b2a3de79e5da2a64ec7eb6857146867c510d2a"
        },
        "date": 1788407595273,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33710971199 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609021444 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9424 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7491,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33710971199 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202609021444 | GPU: AMD Instinct MI355X | VRAM: 252GB | ROCm: 7.2.4 | strict-match: 0.7506 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "junyyang@amd.com",
            "name": "junyyang-amd",
            "username": "junyyang-amd"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "db725f422c39cb5d0dfcc4ff90416ef2f7c4b9c2",
          "message": "ci: prevent benchmark dashboard history loss (#2099)\n\n* ci: prevent benchmark dashboard history loss\n\nValidate and normalize existing dashboard data before every benchmark action so parser failures cannot replace history with a single result.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(ci): resolve dashboard helper lint failures\n\nUse Python 3.10 type annotations, correct type exceptions, mark the helper executable, and replace the deprecated reviewdog failure option.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(ci): make dashboard publishing race-safe\n\nSynchronize gh-pages from the remote, validate data before publishing, and reject history shrinkage before any dashboard push.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* style: format dashboard data test\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci: kill leftover GPU occupants in vLLM/SGLang plugin preflight\n\nAccuracy jobs were failing HIP smoke tests on leftover VRAM; opt-in occupant kill for plugin CI only, leaving ATOM native preflight unchanged.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Revert \"ci: kill leftover GPU occupants in vLLM/SGLang plugin preflight\"\n\nPID kill could not signal leftover KFD processes across namespaces, so revert it in favor of docker-level cleanup.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci: kill leftover docker containers in vLLM/SGLang plugin preflight\n\nReplace host PID signaling with docker kill of other running containers, keeping the current job container and leaving ATOM native CI unchanged.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\nCo-authored-by: Junyan Yang <junyyang@crs-m2m-cpu-spur-v2-009.us-east2-a.compute.internal>",
          "timestamp": "2026-09-03T14:29:45+08:00",
          "tree_id": "1dcd6cd7c63c6512e9129e02ce78bbd0c949e0b2",
          "url": "https://github.com/ROCm/ATOM/commit/db725f422c39cb5d0dfcc4ff90416ef2f7c4b9c2"
        },
        "date": 1788421862160,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33723474050 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609021444 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9477 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7089,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33723474050 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202609021444 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.6619 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "ZhangLirong",
            "username": "ZhangLirong-amd",
            "email": "lirzhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "412f5bfe5241e2f15801b5bc6f46c82fbdaff529",
          "message": "feat(dp): DP-vocab-sharded greedy argmax for speculative drafting (#2128)\n\n* feat(dp): DP-vocab-sharded greedy argmax for speculative drafting\n\nMTP/eagle draft compute_argmax_token runs a replicated full-vocab GEMM per DP\nrank ([N, V]) -- weight-read bound at the tiny draft M, re-reading the whole\n[H, V] lm_head every draft step. Shard the vocab across the DP group so each\nrank reads only [H, V/dp]; DP ranks own distinct rows, so hidden is gathered\nfirst, each rank reduces its shard to a packed (max, global_id), and only the\n[Sigma-rows, 2] pack is all-gathered (never the O(vocab) logits) before the\nglobal argmax is sliced back to this rank's rows. Token-identical to the\nreplicated argmax, tie-break included.\n\nShares the gather/pad/project front half with the decode head: the argmax is a\nthird mode of _dp_sharded_logits (alongside all2all / allgather), so a draft\nstep calls it with mode='argmax' and gets ids back.\n\nOn by default (ATOM_DP_DRAFT_ARGMAX); engages only on pure DP for a unified\n(rectangular) draft step, and only while the GEMM is weight-read bound -- past\nATOM_DP_DRAFT_ARGMAX_MAX_ROWS (default 256) rows the hidden gather outweighs the\nread it saves, so it falls back to the replicated argmax. Every gate value is\nDP-agreed, so the verdict stays consistent across ranks.\n\n* fix(dp): harden the draft argmax gate (review)\n\nAddress valarLip's review at 41a3fa1: _can_use_dp_sharded_argmax was the decode\ngate with its safety removed, reachable from contexts the sibling excludes.\n\n- Total predicate: get_dp_group() (which asserts the group exists) now runs\n  last, behind the dp_metadata check -- so an unbuilt DP group is a False, not\n  an AssertionError. The unit-test monkeypatch that worked around the raise is\n  dropped.\n- dp_metadata is not None: the proof running_tokens was DP-reduced. Absent under\n  SGLang dp-attention (aiter DP group >1 while ATOM data_parallel_size ==1) and\n  single-GPU, where the fixed-size all_gather would otherwise post mismatched\n  sizes and deadlock.\n- Skip plugin mode (both the dispatch and the gate): its caller issues one\n  collective per per-rank chunk, so ranks disagree on the count -> DP deadlock.\n- Exclude is_prefill, matching the decode gate.\n\nTests (CPU, no DP group): tests/test_dp_sharded_argmax.py covers the gate\nverdict table, the total-predicate no-raise case, and the rank-major offset\narithmetic of the argmax exchange.\n\nDocstring: the DP path reshapes the GEMM ([M,V]->[dp*M,V/dp]), so its logits are\nnot bitwise-identical to the replicated path -- only the TP path is. Softened\nthe identity claim accordingly.",
          "timestamp": "2026-09-03T15:10:38Z",
          "url": "https://github.com/ROCm/ATOM/commit/412f5bfe5241e2f15801b5bc6f46c82fbdaff529"
        },
        "date": 1788456660084,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9454,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33777866079 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609031453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33777866079 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609031453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.1,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33777866079 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609031453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::Meta-Llama-3-8B-Instruct accuracy (GSM8K)",
            "value": 0.7574,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33777866079 | Threshold: 0.73 | Baseline: 0.75 | BaselineModel: meta-llama/Meta-Llama-3-8B-Instruct | BaselineNote: HF reports 0.796 but 8-shot CoT; CI uses 3-shot, not comparable | Docker: rocm/atom-dev:nightly_202609031453 | GPU: AMD Instinct MI355X | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.7597 | fewshot: 3 | Model: /models/meta-llama/Meta-Llama-3-8B-Instruct"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8795,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33777866079 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609031453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.351 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "2ce5f68f83639967d6f228d416a070ac1d1b1c3a",
          "message": "refactor(attn): derive a prefill step's token indices without a Python loop (#2139)\n\n* fix(dspark): let ragged verify shrink, and stop re-deriving the step's spans\n\n`_dspark_apply_ragged` handed `ragged_verify_len` the batch-MAX bonus count, so\nevery request took the largest one's floor. At any real concurrency some request\naccepts all of its drafts on nearly every step, which makes that floor `full_q`\n-- the ragged path had never once shrunk anything, and so had never been\nexercised. Measured from the `decode[bs= tok=]` trace labels: 0/146 decode steps\nshrank before, 122/146 after, with `tok` down to 29 against a rectangular 96 at\nbs=16.\n\n`ragged_verify_lens` now takes the counts as an array, so there is no scalar for\na caller to reach for, and runs the rule vectorized rather than per request\n(14400-case exhaustive parity against the scalar version).\n\nThree defects surfaced only once the path started firing:\n\n* A newly admitted request never got its draft columns staged.\n  `fill_deferred_decode_ids` skips it (`src < 0`) and the host-side staging was\n  gated on `ragged_lens is None`, so it verified its own committed history as\n  drafts -- rejected on sight, so the output stayed correct and only the\n  acceptance rate showed it.\n* The drafter anchor rebuilt `num_bonus` as `mtp_k - num_reject_tokens`, an\n  identity that holds only where `num_reject_tokens` was DEFINED as its\n  complement. On a step that scored no drafts it is a zero buffer, and the\n  offset went negative. The sampler's own count is threaded through instead.\n* `make_compress_plans` derived each token's position from the unreduced\n  `context_lens`, tail-anchoring the plan against attention's span-head anchor.\n\nThe anchor itself collapses to one expression. `prepare_inputs` counted back\nfrom each segment's END, which needs the segment length -- and ragged makes that\nper-request, which is why this carried three special cases (`1 + num_reject`,\nthe q-bucket's `q - num_bonus`, and a ragged branch). `cu[1:]` cancels out of\n`cu[1:] - (len - num_bonus)`, so none of them had to be asked: the anchor is\n`segment start + accepted drafts`, read forward.\n\nOne representation per quantity, which is what let the two disagree:\n\n* `cu_seqlens_q` gets a single publisher (`CommonAttentionBuilder`, which\n  declares the buffer) and a single H2D per step; `prepare_prefill` and the\n  MLA/aiter decode paths cross-check or take views instead of re-uploading.\n  The private `decode_cu` copy is gone -- it was sized by\n  `forward_mode.max_seqlen_q`, which `ForwardMode.decide` raises to the DP-wide\n  maximum, so under dp>1 the ids were written at wider offsets than attention\n  read positions from.\n* `decode_spans()` is the one derivation of `(bs, per-request lengths, prefix\n  sum)`, replacing three copies.\n* `dynamic_spec_query_tokens_per_req`, `last_token_offset`, `draft_ragged_lens`\n  and the `ragged_lens`/`ragged_extend` staging buffers are deleted:\n  `num_scheduled_tokens` states the lengths and every reader reads it, so a\n  shrunk step is that array with smaller entries rather than a second shape.\n\nValidation: unit suite unchanged against HEAD (13 failed / 4818 passed -- the 13\nare a pre-existing aiter signature drift in test_dcp_topk). GSM8K, each against\nits own clean-HEAD control: V4-Flash-DSpark ragged n=6 mean 0.9508 vs ragged-off\nn=3 mean 0.9500 (indistinguishable, ranges overlap); Qwen3.5-27B 0.8867 vs\n0.8733; GLM-5.2-MXFP4 0.9242 vs 0.9265 with strict-match identical. Zero faults\nand zero assertion failures across all runs.\n\n* perf(v4): derive each step's metadata once instead of rebuilding it\n\nThree places built a quantity the step already had:\n\n`make_compress_plans` re-derives every token's position from\n`(ctx - extend) + j`, so its `ctx` must be the seq length THROUGH the last\ntoken this forward writes. The caller was computing that as\n`ctx - (full_q - len_i)` -- a second anchor, correct only as long as it\nstays in step with the one `positions` was built on. `plan_context_lens`\nreads the length off `positions` itself, so the two cannot drift; the\nubatch path derives its own the same way rather than slicing the\nstep-level array, and the parameter that carried it disappears.\n\nThe fp8 decode `qo_indptr` allocated a temporary, filled its head with a\nfresh `arange`, and handed it to `_stage` to copy again -- while the\nconstant it needs is already precomputed and budgeted for exactly this.\nWrite the head slice and the flat pad tail straight into the staging\nbuffer. `_stage`'s capacity check is owed here instead, so it is asserted\nlocally. `prepare_mtp_decode` and the vLLM bridge were already this shape.\n\nThree of the four compress-plan columns do not depend on the ratio, yet\nthe whole `[T, 4]` row block was stacked and cast once per ratio (twice on\nV4). Build it once and rewrite only `window_len`. The cast is not dropped\nbut absorbed: an int32 destination truncates exactly as `.astype` did, so\ncallers that pass int64 lengths -- the plugin bridges, which we cannot run\nhere -- keep their behavior, and the dtype dependency goes away entirely.\n\nSharing the row block across ratios is only safe because both selections\nare boolean fancy-indexing, which numpy always materializes as a copy. The\nexisting ten tests all check counts and none check row content, so that\nproperty had no coverage; one is added. Verified against HEAD over 22\nshapes (eager / decode-CG / verify-cap / empty / single-ratio / ragged /\nint64 inputs), byte-identical on every staged buffer, GPU view, count and\npublished plan. Hoisting `window_len` out of the loop -- the mistake this\nrefactor invites -- drops that to 4/22 and fails the new test.\n\n* refactor(attn): derive a prefill step's token indices without a Python loop\n\nThe per-token loop in `CommonAttentionBuilder.prepare_prefill` built\n`positions` and `slot_mapping` one token at a time, walking each sequence's\nown ragged block list. Both are now numpy over the whole token axis, reading\nthe 2-D table `prepare_block_tables` already packs. That makes the marshal a\nonce-per-step thing serving both the slot arithmetic and the upload, instead\nof the same rows being packed again by every caller that only wanted the\ntable on the device.\n\nThe cached prefix is subtracted out of `context_lens` and the scheduler's\n`num_scheduled_tokens` rather than read from `num_cached_tokens`, so it cannot\ndisagree with the query lengths the rest of the step uses -- and is then\nasserted elementwise against `num_cached_tokens` anyway, because that\ncomparison is the one thing the derivation costs. `context_lens` is\n`cached + scheduled` for a PREFILL row and `seq.num_tokens` for a DECODE one,\nso a decode row among the first `scheduled_bs` shows up there even in the\ncases where the totals agree and the cu_seqlens_q assert lets it through.\n\n26x at the shapes a step runs -- bs=16 x 1024 tokens: 821us -> 31us; bs=32 x\n1024, the 32768-token envelope: 1652us -> 59us -- and slower on a 16-token\nstep, where numpy's dispatch costs more than the loop it replaces. Measure\nthis kind of thing with the arms alternating: timing one to completion and\nthen the other lets each run with numpy's free list holding its own\nallocation pattern, a state no real step ever sees, and on the slot mapping\nthe two harnesses disagree by 2.6x.\n\nWhere things live changed with it. `attentions/` was 14 flat files mixing\nbackends with helpers, so the helpers moved into two packages named for the\nquestion they answer: `pool_layout/` (where a byte lives in the cache pools,\na function of the config) and `token_layout/` (where this step's tokens go, a\nfunction of the batch). Both also import neither aiter nor the rest of atom,\nwhich is what lets a runner with no AITER build check the arithmetic against\na naive reference; `tests/test_layout_packages.py` holds them to that,\nbecause CI is such a runner and one import failure there aborts collection\nfor every test rather than one. The invariant is a property the packages\nhave, not the reason they are separate -- membership is decided by the axis.\n\nThe DCP slot mapping moved to `dcp_ops`, beside the `dcp_owner_rank` /\n`dcp_local_index` pair whose docstring already spelled out the formula it was\nduplicating; the generic builder no longer needs to know what interleaving\nis. Nothing in this tree runs dcp_size > 1, so the move is backed by a\ntranscription of the pre-move body checked over 630 (block_size, W, S, rank,\nshape) combinations rather than by a test.\n\n`num_cached_tokens` becomes a resident mirror like every other per-sequence\narray. It had been a fresh pinned tensor per step whose lifetime was never\nfenced against its own async H2D.\n\nGSM8K on DeepSeek-V4-Flash-DSpark tp2 fp8, 1319 questions, n=3 with a fresh\nserver each: 0.9522 / 0.9553 / 0.9530, mean 0.9535, against 0.9492 for this\nsame branch before the reorganization. The arms overlap, so read it as\nunchanged. DSpark acceptance 64.99-65.54% at 4.25-4.28 tokens/forward, flat.\n\n* refactor(attn): move the page-unit geometry into the package for it\n\n`page_unit_geometry` landed on main while this branch was splitting the flat\n`attentions/` directory into packages named for the question each answers. It\nbelongs in `pool_layout/`, and says so itself: its docstring opens \"Where a\ncheckpoint image's bytes live in the MLA paged pool\" -- the package's topic --\nand justifies its own existence by being reachable without aiter so the\ngeometry deciding where every checkpoint byte goes can be tested on a GPU-less\nrunner, which is the package's invariant. It imports neither aiter nor atom.\n\nThe module no longer restates that invariant; `pool_layout/__init__.py` is\nwhere it is written, and `tests/test_layout_packages.py` now enforces it over\nsix members rather than five.\n\n* refactor(attn): one derivation per quantity on the metadata path\n\n`token_layout` had one module and a prefill-shaped name on a function both\nsides of the forward want. It now splits by what actually differs -- `prefill`\nand `decode` shape the token axis, ragged and rectangular -- from what does\nnot: `slots` maps a position to a KV slot and `batch_ids` maps a token to its\nsequence, and neither cares which side shaped the axis. Both were transcribed\nper caller before, and both go wrong in silence: a slot lands a KV write on\nanother request's row, a batch id reads one.\n\nThe decode slot mapping was a per-token Python loop over each sequence's ragged\nblock-table row, held byte-identically by the MHA and MLA builders. It is now\nthe same gather prefill uses, over the table `prepare_block_tables` packs --\n13-15x at the shapes a speculative decode step runs (bs=256 x 6 tokens:\n94 -> 7 us), and unchanged at block_size 1, 16 and 256, which the ragged loop\nwas checked against. The marshal moves ahead of the slots to make that\npossible; it already ran on the same step, and in the MLA builder it ran twice.\nA caller that trimmed its own rows for rejected drafts may still hand over the\nuntrimmed table, because a token's block index stays under its own row's\ntrimmed length.\n\n`decode_positions` writes the rectangle as a rectangle instead of a tile plus a\nrepeat, which leaves the token axis touched once rather than three times\n(1.3-2.2x). The MLA sparse path stops walking that rectangle a second time for\n`per_token_kv_lens`, which is the position it already has, plus one.\n\nFour transcriptions of the token -> sequence map become one module, and the two\ncallers that built it before calling `_attach_v4_per_fwd_meta` no longer have\nit built again inside. That function now takes the map rather than the\ningredients and the width to pad it to: taking both would be two ways in, and\nthe ingredients were dead the moment the map arrived.\n\nOne name per quantity on the decode path. `running_tokens` is how many token\nrows a forward runs -- previously also `sum_scheduled_tokens_padded`,\n`padded_total_tokens`, `sum_tokens`, `padded_tok_count` and `running_bs *\nmax_q_len` recomputed in four places. `scheduled_tokens` is how many tokens\nwere scheduled onto it -- previously also `sum_scheduled_tokens` and, where it\nmeant this, `total_tokens`. Names left alone where the quantity differs: an\nMLA chunk's KV length, a PCP rank's shard, a TBO ubatch's share.\n\nCUDAGraph capture pads nothing: its per-sequence lengths already sum to the row\ncount, so the metadata is sized to that rather than to `running_bs * max_q_len`\nas the old argument resolved to. On the ragged AF_PIECEWISE path those differ,\nand the wider one disagreed with the `Context` the same function returns. This\nnarrows the buffers there; the capture path is not runnable on the machine this\nwas developed on.\n\nStatic checks for the two defect shapes this refactor kept producing by hand --\nan expression recomputed when a local already holds it, and one name assigned\nto another -- are in `/app/logs_claude/tool/find_redundant_derivations.py`. It\nfound three more in the functions being edited, which are fixed here; it\nreports zero over the new package.\n\nUnit tests 5278 passed; the 22 failures are `test_dcp_topk` (an aiter signature\ndrift) and `test_deepseek_v4_wo_a_dequant` (a test double behind its subject),\nboth present on main. GSM8K on DeepSeek-V4-Flash-DSpark tp2 fp8, 1319\nquestions, n=3 with a fresh server each: 0.9515 / 0.9538 / 0.9492, mean 0.9515\nagainst 0.9535 before -- overlapping arms, read as unchanged; DSpark acceptance\n65.18-65.37% at 4.26 tokens/forward, flat. That model uses the V4 builder, so\nit exercises `backends` and `deepseek_v4_attn` but NOT the two aiter decode\npaths this changes most; those have the unit corpus and the byte-for-byte\ncomparison against the loop they replaced, and want an MLA model to gate.\n\n* style(tests): restore the import-group blank line the formatter took\n\nMoving `page_unit_geometry` into `pool_layout` turned a one-line import into a\nparenthesised one, and reformatting it dropped the blank line between the\nthird-party group and `atom`. The `I001` that follows was already standing on\nmain, so a whole-repo ruff count against main shows nothing -- CI runs ruff\nthrough reviewdog with `-filter-mode=diff_context`, which reports a finding\nonly when it lands on a touched line, and this branch had just touched a line\ninside that import block.\n\n`/app/logs_claude/tool/ruff_in_diff_context.py` answers the question the count\ncannot: which findings CI will actually report. Note it has to intersect a\nfinding's whole RANGE with the diff, not its start row -- `I001` is reported at\nthe top of a block it spans, which is why its first version answered 0 here\nwhile CI answered 1.\n\n* perf(v4): stop building a per-token block table the FP4 indexer never reads\n\n`_attach_v4_paged_decode_meta` expanded `block_tables` to one row per query\ntoken on every decode forward. Its only reader is `deepgemm_fp8_paged_mqa_logits`\non the FP8 path, whose schedule gives one id per CTA that has to serve as both\nthe q row and the block-table row -- so the two are made the same tensor. The FP4\nscorer's schedule carries `row_id` and `batch_id` as separate fields and indexes\n`block_tables` as it stands, and has done since a19cac998 routed decode through\n`flydsl_pa_mqa_logits_fp4_prefill`. Under that indexer the gather has been\nwritten and never read.\n\nIt is not small: `[max_num_seqs * (1 + spec steps), block_table_cols]` int32 is\n24 MiB written per decode step at 256 x DSpark-5 with a 1M context, plus the\nsame again resident.\n\nThe buffer is gated too, not just the gather, so a reader added back without\nungating raises on a missing key instead of reading rows nobody wrote.\n\nBoth plugin bridges keep theirs: `grep -ci fp4` is 0 in each, so their\n`block_tables_per_token` is live.\n\nValidated on DeepSeek-V4-Flash-DSpark tp2, fp8 KV, FP4 indexer confirmed active\nin the server log: GSM8K 1319 questions flexible 0.9522 / strict 0.9530 against\na 0.948-0.950 baseline, MTP acceptance 65.43% at 4.27 toks/fwd against 65.2% /\n4.26. Unit suite 5278 passed / 22 failed, the 22 being test_dcp_topk and\ntest_deepseek_v4_wo_a_dequant, both already failing on main.",
          "timestamp": "2026-09-04T14:28:51Z",
          "url": "https://github.com/ROCm/ATOM/commit/2ce5f68f83639967d6f228d416a070ac1d1b1c3a"
        },
        "date": 1788555099488,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33894404452 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609041453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33894404452 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609041453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.14,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33894404452 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609041453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8886,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33894404452 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609041453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.3063 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "60f1e1b41f976696921d64b1273915e7fa8c90aa",
          "message": "ci: retry docker push, gate manual dashboard uploads, set ATOM_MOE_GU_ITLV on gpt-oss (#2143)\n\n* ci: retry docker push with a fresh login\n\nThe nightly release build intermittently fails at push time. Each push step\nalready re-authenticates immediately before it, because the ~1h build leaves\nthe initial token stale and the manifest PUT comes back \"unauthorized:\nauthentication required\". That covers the first image only: a step pushing two\nmulti-GB tags can outlive the fresh token between them, and a transient\nregistry 5xx or dropped connection is not covered at all.\n\nAdd .github/scripts/docker_push_retry.sh and route all 13 push call sites\nthrough it. It re-authenticates before each retry rather than only sleeping,\nsince an expired token is the dominant failure and a bare retry reproduces it.\nThree attempts, backoff 15s doubling. Credentials arrive via stdin, never argv,\nmatching .github/actions/docker-auth.\n\nTwo properties worth stating, both exercised against a fake engine:\n- the happy path costs nothing extra (one push, zero logins);\n- with no credentials reachable it fails immediately with the reason named,\n  rather than burning the remaining attempts on the same auth error.\n\nThe per-step re-login is kept, so the first attempt still starts with a fresh\ntoken and the script only adds work when something actually fails.\n\nIn the native release step, `latest` and the nightly tag are now tagged\ntogether and pushed in one call. Previously the second push sat after the\nfirst multi-GB upload -- exactly where the token is most likely to have\nexpired -- with no retry behind it.\n\n* ci: default manual runs to not publishing dashboard data\n\nA hand-triggered run is usually a one-off experiment, and its numbers landing\nin the scheduled series read as a regression later. Manual runs should opt in.\n\nSix of the nine dashboard workflows already implement this and are untouched:\natom-test and atomesh-accuracy-validation gate on `push || schedule`, and\natomesh-benchmark, atomesh-mocker-benchmark, atom-vllm-accuracy-validation and\natom-sglang-accuracy-validation each already carry a dispatch input defaulting\nto false. Only three needed a change:\n\n- atom-vllm-benchmark, atom-sglang-benchmark: publish_to_dashboard and\n  upload_to_custom_dashboard flipped from default true to false. The\n  `schedule` branch sets both unconditionally, so only manual runs move.\n- atom-benchmark: had no gate at all. Adds the same input plus a\n  PUBLISH_DASHBOARD job env consumed by the five dashboard steps. Per-step\n  rather than a job-level `if` because the summary steps share that job and\n  must keep running.\n\nVerified with a script that parses every workflow and reports the gating input\nand its default: all nine now answer \"no upload\" for a bare manual run, and no\nnon-dispatch trigger changes behaviour.\n\nThe gate is spelled three ways across the repo already -- publish_to_dashboard,\npublish_dashboard, upload_accuracy_to_dashboard. This follows the majority for\nthe one new input; unifying the other five is a separate change.\n\n* ci: set ATOM_MOE_GU_ITLV=1 on the gpt-oss accuracy entries\n\nBoth gpt-oss-120b entries were the only MoE accuracy entries without it; the\nDeepSeek-V4-Pro family has carried it since it was introduced.\n\nMeasured on 8xMI355X, tp1, the same client_command this entry uses\n(chat-completions, 3-shot, conc 65, max_gen_toks 2048), GSM8K flexible-extract:\n\n  with    ATOM_MOE_GU_ITLV=1   0.9022 +/- 0.0082\n  without                      0.8825 +/- 0.0089\n\nso the pr-level entry moves from 0.0125 above its 0.87 threshold to 0.0322.\nn=1 per arm, and this repo has seen 1.6pp of run-to-run spread on an unchanged\ntree, so treat +1.97pp as \"no regression, likely a gain\" rather than a\nmeasurement. strict-match moves the other way (0.3450 -> 0.2153), which is the\nknown gpt-oss chat-format artifact -- flexible is the number this entry gates on.\n\nThe 2-GPU entry is unverified locally: that config faults on this box with or\nwithout the variable (Memory access fault, both arms), which is an environment\nproblem unrelated to this change. It is test_level main, so CI will be the\nfirst real signal.\n\n* ci: reserve publish_to_dashboard in the benchmark matrix builder\n\nThe new atom-benchmark dispatch input is not a model checkbox, but\n`build_benchmark_matrix.py` derives the model set as \"every input not in\nRESERVED_INPUTS\". Left out, `validate_dispatch_inputs` reports it as an extra\ncheckbox and every manual atom-benchmark run fails while building the matrix --\nso this is a runtime break, not only a red test.\n\nCaught by test_workflow_dispatch_inputs_match_catalog, which asserts the\ndispatch toggles equal the catalog prefixes. Single consumer: atom-benchmark is\nthe only workflow that runs the matrix builder, and nothing else enumerates\ndispatch inputs.",
          "timestamp": "2026-09-04T23:47:40Z",
          "url": "https://github.com/ROCm/ATOM/commit/60f1e1b41f976696921d64b1273915e7fa8c90aa"
        },
        "date": 1788627617476,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33977312390 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609051454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9401 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9553,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33977312390 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609051454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.94,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33977312390 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609051454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/33977312390 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609051454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1683 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "honglie",
            "username": "yhl-amd",
            "email": "hyi@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "5a9c2068bac9cf620425c673be5faee8e0062fc5",
          "message": "[MoE] Add native RCCL DEP transport (#2110)\n\n* feat(moe): add native RCCL DEP transport\n\n* test(ci): add DeepSeek V4 DEP RCCL accuracy case\n\n* fix(moe): preserve exact RCCL dispatch rows",
          "timestamp": "2026-09-06T14:06:23Z",
          "url": "https://github.com/ROCm/ATOM/commit/5a9c2068bac9cf620425c673be5faee8e0062fc5"
        },
        "date": 1788716560199,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34044915725 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609051454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9454 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9522,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34044915725 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609051454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.02,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34044915725 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609051454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34044915725 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609051454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.2032 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "ZhangLirong",
            "username": "ZhangLirong-amd",
            "email": "lirzhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "83a22aa72075016832ab7a6b72946c6fcaacc373",
          "message": "kv_transfer/offload: add PAGE-only m3 layout for MiniMax-M3 (#2140)\n\n* kv_transfer/offload: add PAGE-only m3 layout for MiniMax-M3\n\nMiniMax-M3 is a 60-layer MoE + NSA sparse-attention model: PAGE-only KV,\nno per-request SLOT/compression state. With no offload layout of its own it\nfell through to \"dense\", whose byte codec is built from the per-layer\nKVCacheTensor K/V and never sees the NSA index_cache -- that region is\ndelivered only via transfer_tensors.block_regions. So dense would offload\nK/V and silently drop the index cache, corrupting restored prefixes; in\npractice evicted-prefix KV was dropped and every request re-prefilled\n(prefix_cache_hit_ratio ~= 0).\n\n- config.py: register the \"m3\" alias; add _is_minimax_m3() arch/model_type\n  detection; route it to \"m3\" in _layout_from_model() ahead of the\n  text-config family probe; add the \"m3-page-regions\" page namespace mode.\n- connector.py: route _build_worker/_build_scheduler to M3Offload*.\n- hybrid/m3/: new PAGE-only connector = DenseOffloadConnector whose\n  register_kv_caches builds a page-only DSV4PageSlotCodec from\n  block_regions (slot_regions=(), num_slots=0); scheduler reused unchanged.\n\nServing-layer only; no model files touched. Validated on node 027 (tp4):\nload_failures=0, prefix_cache_hit_ratio 0 -> 0.76 and climbing, ttft p50\n~327ms, ~3x output throughput vs the no-offload baseline.\n\n* tests: expect MiniMax-M3 -> m3 offload layout, add detection coverage\n\nselect_offload_layout now routes MiniMax-M3 to the PAGE-only \"m3\" layout,\nso test_minimax_and_dense_model_types_still_route_to_dense (which asserted\nminimax_m3 -> dense) no longer holds and failed the non-GPU unit-test job.\n\nSplit it: MiniMax-M2 / llama / None still route to dense, and add two focused\ntests for the M3 detection paths flagged in review -- model_type and the\narchitecture-name path (architectures=[MiniMaxM3ForCausalLM]).\n\n* docs: add MiniMax-M3 agentic KV-offload serving recipe\n\nConcurrency ladder for the PAGE offload connector: no offload <=16c,\nsingle-TP4 + offload at 32-48c, DP2 + offload at >=64c. Documents the\nKV-uncompressed HBM ceiling that drives the ladder, the disjoint two-tier\ncache composition (measured 32c/48c), per-rank CPU pool sizing, the\nmandatory env (ATOM_FORCE_ATTN_TRITON, PYTHONHASHSEED=0, session affinity),\nand the fully expanded server command for each concurrency band.\n\n---------\n\nCo-authored-by: ZhangLirong-amd <ZhangLirong-amd@users.noreply.github.com>",
          "timestamp": "2026-09-07T14:47:40Z",
          "url": "https://github.com/ROCm/ATOM/commit/83a22aa72075016832ab7a6b72946c6fcaacc373"
        },
        "date": 1788809908368,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34142623212 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609071454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8976,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34142623212 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609071454 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1592 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "la",
            "username": "junhaha666",
            "email": "junchen2@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "2655fd25dee04ff27a8c2026d199495b99718dbc",
          "message": "Reduce frontend stalls by coalescing tokens before detokenization (#2161)\n\n* perf: coalesce streaming tokens before detokenization\n\nDecode pending collector token deltas on consumer read to avoid per-token decoding and GIL contention across DP output threads. Skip the router lock once a sequence prefill charge is released, while retaining the locked recheck for mutations.\n\nAdd regression coverage for Unicode, fanout, synthetic output, concurrent delivery and lock-free decode bookkeeping. Validated with 1912 entrypoint/DP tests and DeepSeek-V4-Pro 4096-request A/B: 221.05s to 155.80s, with the 30.76s inter-wave scheduling gap eliminated.\n\n* fix: contain deferred stream decoding failures\n\nLog decode exceptions without dropping token accounting, terminal metadata or sibling streams. Document the single-mutator invariant, pending-state lifetime and delivery latency limits.\n\nExercise collector dispatch in existing tests, verify failed-update recovery and terminal fanout isolation, and compare merged versus single-token decoding with an offline byte-level BPE tokenizer. Name the prefill charge in the no-op path and assert the charged-to-released transition.\n\nCPU-only validation: 1952 passed, 31 skipped, 3 xfailed. No GPU runs for this revision.",
          "timestamp": "2026-09-08T14:04:20Z",
          "url": "https://github.com/ROCm/ATOM/commit/2655fd25dee04ff27a8c2026d199495b99718dbc"
        },
        "date": 1788891850831,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9462,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34250392196 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609081546 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9424 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34250392196 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609081546 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.15,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34250392196 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609081546 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8954,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34250392196 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609081546 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1926 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "jasen",
            "username": "Jasen2201",
            "email": "yajizhan@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "5b78f17b3f567e3b5fff0da711ec5ffcef0549e6",
          "message": "Expose streaming ITL and API TTFT histograms with latency reports (#2165)\n\n* feat(metrics): expose streaming ITL histogram\n\nObserve frontend output intervals after detokenization and before stream\ncoalescing. Exclude the first token batch and normalize later intervals by\nnew token count, weighting the histogram by that count.\n\nKeep the cumulative histogram independent of runtime snapshot refreshes.\nAdd streaming regression coverage and Prometheus scrape configurations\nfor standalone and prefill/decode deployments. No TPOT metric is added.\n\nValidation: 25 streaming tests passed; 375 histogram parity cases\npassed. Standard GLM-5.2 CPP4+DCP4 P/D verification completed 120 streaming\nrequests with 30,242 ITL samples and both Prometheus targets UP.\n\n* feat(metrics): expose API and Mesh TTFT histograms\n\nRecord one local API TTFT sample per request for streaming output or the first internal token delivery. Measure HTTP Mesh TTFT from ingress through queueing and routing to the first generated SSE payload.\n\nAdd Prometheus scrape labels and a Mesh target, with regression coverage for event parsing, request isolation, and managed router selection.\n\nValidated with 49 Python timing/streaming tests, 5 Rust TTFT tests, and a 10-minute GLM-5.2 CPP4+DCP4 run: 1150 successful requests and exactly 1150 TTFT observations at each of Prefill, Decode, and Mesh.\n\n* ci: generate latency reports for agentic PD benchmarks\n\nBuild Mesh from the current checkout and collect Prefill, Decode, and Mesh metrics with an isolated Prometheus instance for each agentic benchmark invocation. Export interactive offline HTML and JSON while preserving benchmark exit codes and partial results.\n\nUpload a separate report artifact for each matrix job and link it from the Actions summary, selecting only the current Slurm job. Include the reusable report interface, examples, documentation, and regression tests.\n\nValidation: 16 tests passed, including real Prometheus integration; 10 agentic matrix cells passed submit dry-run; workflow, shell, lint, and whitespace checks passed. The Mesh build helper was verified inside the requested development image.\n\n* chore: remove unused Prometheus example configurations\n\n* fix(observability): address latency instrumentation review\n\nAggregate ITL samples with weighted histogram updates and separate delivery timing from detokenization. Parse fragmented SSE incrementally in Python and Rust.\n\nSeparate report collection, finalization and publication while preserving benchmark exit codes. Build Mesh in an explicit CI setup container with release profile, persistent cache and recorded provenance.\n\nValidated in the ATOM image: 90 focused Python tests, 7 Rust tests, real Prometheus collection, non-root Mesh release build, report CLI checks and formatting checks. The full unit suite encountered AITER/rocminfo collection errors without GPU devices.\n\n* fix(observability): preserve cold-start and final latency samples",
          "timestamp": "2026-09-09T15:31:30Z",
          "url": "https://github.com/ROCm/ATOM/commit/5b78f17b3f567e3b5fff0da711ec5ffcef0549e6"
        },
        "date": 1788973758779,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34375993124 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609091600 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34375993124 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609091600 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.31,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34375993124 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609091600 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.99,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.9014,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34375993124 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609091600 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.2055 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "gbyu-amd",
            "username": "gbyu-amd",
            "email": "Guanbao.Yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "23a99bc5bbc72afa838947a88c5985e4dcce4fc4",
          "message": "add flydsl backend for gather_kv_b_proj (#2170)\n\n* add flydsl backend for gather_kv_b_proj\n\n* test(mla): cover the flydsl gather dispatch, and name the gate for what it gates\n\nThe backend swap had no tests. What needs pinning is not the kernel -- flydsl\nvalidates its own preconditions and raises ValueError before it launches -- but\nATOM's dispatch around it: off means Triton, on means flydsl, an unavailable\nimport means Triton, and a refusal must fall back with the outputs still\nproduced rather than take the server down, and must not re-attempt on every\nlater chunk. The last of those is the one worth a test: the retry guard is a\nmutation of self inside an except branch, and losing it would cost a failed\nlaunch per layer per chunk while still returning correct results, so nothing\ndownstream would show it.\n\nRename use_flydsl_gather to use_flydsl_gather_kv_b_proj. There is now a second\nflydsl gate in this module (the fp8 prefill FMHA), and the short name no longer\nsays which one it is at the call site.\n\nCo-Authored-By: Claude <noreply@anthropic.com>\n\n* clean code and update env doc\n\n* delete unnecessary test file\n\n* clear code\n\n* add a date to better track the env var\n\n---------\n\nCo-authored-by: ganyi <ygan@amd.com>\nCo-authored-by: Claude <noreply@anthropic.com>",
          "timestamp": "2026-09-10T14:46:56Z",
          "url": "https://github.com/ROCm/ATOM/commit/23a99bc5bbc72afa838947a88c5985e4dcce4fc4"
        },
        "date": 1789062309227,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34501149102 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609101456 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9484 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.08,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34501149102 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609101456 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9484 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8992,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34501149102 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609101456 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1638 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c74e8ce72aa686a09ac549a2a483c292eca0db71",
          "message": "perf(minimax-m3): route wide index rows to aiter's selector (#2227)\n\n* perf(minimax-m3): route wide index rows to aiter's selector\n\nThe lightning indexer's per-row top-k has a second implementation in aiter\n(`topk_per_row_small_k`), which narrows in one pass where the Triton kernel\nfolds `tl.topk` over `ceil(max_block / BLOCK_SIZE_K)` tiles. It pulls ahead as\nthe row widens -- 7us against 36us at a 1M context -- but it only selects,\nwhere the Triton kernel also emits the page-16 sparse block table, and it wants\neach row's causal bound as a tensor where the Triton one holds it in registers.\n\nBoth costs are paid once, not per layer:\n\n- The bound is layer-invariant, so the attention metadata builds it and\n  publishes `MiniMaxM3SparseMetadata.n_valid_column_per_row`, the way\n  `deepseek_v4_attn.csa_n_committed_per_token` does for the sibling indexer.\n  Decode fills a persistent buffer, since a captured replay reads the pointer\n  baked in at capture. The plugins, whose metadata is framework code with no\n  field to publish into, hoist onto their per-forward batch object instead.\n- Emission becomes `_emit_sparse_block_table_kernel`, which calls the same\n  compaction helper as the fused path so the two cannot drift.\n\nWhich selector serves is decided by row width, measured (device us, MI355X,\ntopk=16, rows 1..512, triton/aiter):\n\n    width        64     512    1024    2048    8192\n    emit=True   0.6x    0.7x    1.0x    1.4x    3.7x\n    emit=False  0.8x    ~1.0x   1.25x   2.0x    4.8x\n\nso aiter from 2048 columns when the call emits and 1024 when it does not.\nBelow that the fused kernel is cheaper and nothing changes. aiter's support\npredicate costs 11.4us of Python against 7-10us of device time, so its answer\nis memoized per shape.\n\naiter is an optional import: without it, or under the thresholds, the Triton\nselector runs exactly as before.\n\n* fix(minimax-m3): bound the row-bounds buffer, and stop building it on one CU\n\nTwo things were wrong with the same small launch.\n\n`build_n_valid_column_per_row` slices the caller's persistent buffer to\n`rows`, and a slice shorter than that is simply shorter -- while the kernel\nstill writes `rows` of them off the raw pointer. Measured: asking 8 rows of a\n7-row buffer returned 7 and wrote 8, with nothing said. The check is on\n`numel()`, so it is a host-side compare and no sync.\n\nThe grid was `(batch,)` with the query axis folded into a loop, so a single\nlong request was served by one compute unit. The same 32768 tokens cost 23.4us\nas one request and 10.6us split over four -- the gap was parallelism, not\nwork. Query tiles become the grid's second dimension, which puts one request\nat 11.5us and leaves every other shape on the ~11.5us launch floor. The tile\nwidth is named now, since the grid and `BLOCK_Q` have to be the same number.\n\n* perf(minimax-m3): launch the standalone emission at one warp\n\nThe compaction's widest tensor is `topk x pages_per_block` -- 16x8 -- so\ntriton's default four warps is more lanes than there is work, and the row\nhelper's cumsum crosses warp boundaries to reach them. The fused kernel\nalready arrives at one warp from the other side (`PREFILL_TOPK_NUM_WARPS`);\n`DECODE_TOPK_NUM_WARPS` is 8 for the scoring this kernel does not do.\n\nDevice time, `aiter.test_common.perftest`, `sparse_bt`/`sparse_ctx` bit-equal\nat every shape measured:\n\n    prefill 4x2048   8.03us -> 4.66us\n    prefill 1x4096   5.22us -> 3.48us\n    decode bs=256    2.63us -> 2.50us\n\nThat is the floor. A bare `fill_` over exactly the bytes this kernel writes\ncosts 4.01us at 256 rows and 4.44us at 8192, against its 2.50 and 4.66 -- the\ncompaction is already down at the cost of touching the memory once.\n\nThe docstring's `26us a call` was wall time, and is corrected: the device half\nis 2.5-4.7us and the other ~14us is the python launch, which a captured replay\ndoes not pay. Re-measured through `_launch_select` at decode bs=256,\ntriton/aiter with emission on, that leaves `_AITER_MIN_WIDTH_WITH_EMIT` room\nto come down -- 0.98x at 1024 columns, 1.26x at 1536, 1.60x at 2048 -- but\nmoving it changes what ships rather than what it costs, so it stays at 2048.\n\n* fix(minimax-m3): take the index head count's world size from the caller\n\nCI's ruff flags the blind `except Exception` this added, and narrowing it\nturns up what the catch was hiding. The fallback inside it was `tp_size = 1`,\nso an sglang whose dp-attention module is not importable did not degrade --\nit returned the full 8 heads on a tp8 rank. The row bounds then come out 8x\ntoo long, aiter's predicate declines them for the length mismatch, and the\nTriton selector serves every call at full correctness. The dispatch this PR\nexists for would have been inert, and nothing would have said so.\n\nSo the caller passes its own world size, and only the import stays guarded.\nThe call itself is safe to let raise here: this runs inside a forward, where\nthe attention group is up. `_local_kv_heads` answers the same question while\nthe memory pools are still being sized, which is why that one keeps its\nbroader catch.\n\n* style(minimax-m3): let ruff rewrite a constant-name setattr\n\nUntouched by hand -- the repo's PostToolUse `ruff --fix` applied B010 while\nthe file was open for the change above. Kept in its own commit so that one\nstays the size of its argument.",
          "timestamp": "2026-09-14T15:20:12Z",
          "url": "https://github.com/ROCm/ATOM/commit/c74e8ce72aa686a09ac549a2a483c292eca0db71"
        },
        "date": 1789414283213,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34867765396 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609141448 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9393 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9553,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34867765396 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609141448 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.21,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34867765396 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609141448 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.99,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.887,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34867765396 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609141448 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1645 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Zhiwei",
            "username": "ZhiweiYan-96",
            "email": "yanzhw5@mail3.sysu.edu.cn"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "e03b7f17a2e2835cc1b9b0f8121f0c54985e0b71",
          "message": "[GLM5.2] elementwise fusion around sprase attention (#2235)\n\n* dcp: fold the per-token FP8 quant into the a2a combine\n\nThe combine wrote bf16 and a separate per-token quant launch immediately\nrequantised it for o_proj. Emit the quantised activation directly instead.\n\nOff by default (ATOM_DCP_A2A_FUSED_QUANT): it costs occupancy, and it\nquantises from the fp32 accumulator rather than a bf16 round trip, which\nshifts results by up to one bf16 step.\n\n* dcp: wire the fused combine-quant into the MLA call site\n\nHook the fused kernel up behind ATOM_DCP_A2A_FUSED_QUANT, and let o_proj\ntake the scale the combine produced.\n\n* mla: one kernel for the prefill LSE mask, not six\n\ntorch.where(isfinite(lse), o, zeros_like(o)) costs six launches: four to\ndecompose isfinite, one to fill an o-sized buffer with zeros, one to select.\nA Triton kernel does it in one, and skips o entirely for a finite row --\nwhich is nearly all of them.\n\n716 -> 281 us per layer, measured at ISL=49152 TP4/DCP4.\n\n* indexer: stop prefilling the sparse logits buffer with -inf\n\nPositions outside a row's window have no reader: top_k_per_row_prefill gets\nthe same row_starts/row_ends and offsets every access by rowStart. aiter\nexposes clean_logits for exactly this case.\n\n9.1 ms of a 1.3 s prefill. ATOM_SPARSE_INDEXER_CLEAN_LOGITS=1 restores it.\n\n* dcp: make both fusions unconditional and drop their env switches\n\nSwept under CUDA-graph replay, the fused combine-quant is faster at every\nbatch from 1 to 16384 -- the occupancy loss never catches the saved launch --\nand its quantization error is 0.998x the unfused path's against an fp64\nreference. The gsm8k gap that motivated the switches was replicate noise.\n\nRemoves ATOM_DCP_A2A_FUSED_QUANT and ATOM_SPARSE_INDEXER_CLEAN_LOGITS.\n\n* style: black\n\nFormatting only, no behaviour change.\n\n* ci: fix the Pre Checkin failures on this branch\n\nBoth new test modules drove Triton kernels with no device guard, so all 15\nof their tests failed on the non-GPU runner. Ruff also flagged four dead\n`# noqa: E402` directives and a `# noqa: PLR0124` that black had moved off\nits line, re-exposing the self-comparison it was there to exempt.\n\n* dcp: mask the padding lanes of the a2a combine load\n\nN_ROUNDED rounds the rank axis up to a power of two, so a 3-rank group has a\nlane addressing one slab past `recv`. Its factor is already zero, so this\nchanges no result -- it stops the read. Same fix in the unfused kernel, which\nhas carried the pattern since the a2a backend landed.\n\n* tests: drop the fused-quant gating matrix\n\nIt mirrored the predicate's five ifs against a stub that hard-coded the very\no_proj assumption it would need to check, so it could only confirm the code\nagreed with itself. The kernel tests cover this change on real tensors.\n\n* tests: check the device before importing triton\n\nimportorskip only catches an import error, and triton raises when no GPU\ndriver is active. Matches the guard order in test_dcp_a2a_fused_quant.py.\n\n* dcp: spell the isfinite predicate with & like the rest of the file\n\nThe `and` form compiled and ran -- `lse` is a scalar load, one program per\nrow -- but every other predicate here is bitwise, and tl.abs has no side\neffect, so nothing is lost by not short-circuiting.\n\n* dcp: make the fused quant reproduce aiter bit for bit\n\nDividing by FP8_MAX instead of multiplying by its reciprocal is 1 ulp off on\nROCm: 54% of rows got a different scale and 0.116% of elements landed on an\nadjacent FP8 code. o_proj cannot tell the two quantizers apart, so they have\nto agree. Test compares against aiter directly; the tolerance test could not\nsee this.\n\n* dcp: check the fused-quant/LSE combination before the single-rank return\n\nThe assertion sat after the world_size==1 shortcut, so that path returned\n(out, None) and dropped the requested LSE instead of rejecting the call.\n\n* dcp: fold the a2a padding lanes onto lane 0 before forming pointers\n\nThe loads were already masked, which is the documented Triton contract; this\nkeeps the addresses themselves inside `recv` as well. No result changes --\nthe bit-for-bit comparison against aiter still passes.\n\n* mla: accept both FP8 spellings and emit the layer's own\n\ndtypes.fp8 is e4m3fn here and e4m3fnuz on MI300, so matching one identity\nskipped the fusion for a layer carrying the other. Returning the constant\ninstead of the layer's dtype would also have quantized to the wrong format.\nMirrors the predicate in attention_residual.py.\n\n* dcp: keep the zero scale on empty rows, and harden the LSE-mask kernel\n\nAn all-zero row now keeps scale 0 with a zero reciprocal, which is what aiter\nstores at these shapes and what kimi_k3/quant.py mirrors; the 1e-10 floor made\nthe fused and unfused quantizers non-interchangeable. Also folds the LSE-mask\ntail lanes onto 0 before forming addresses, and asserts the head dim really is\ncontiguous -- the kernel indexes it as base + idx.\n\n* tests: check in the alignment-tail and non-power-of-two coverage\n\nThe indexer buffer's padding columns were verified by hand, not by anything a\nreviewer can rerun; this pins them, plus aiter's multi-block kernel, which\nMI355X dispatch never selects at these sizes. The LSE-mask matrix was all\nHEAD_DIM=512, so the kernel's masked tail was never exercised.",
          "timestamp": "2026-09-15T14:20:01Z",
          "url": "https://github.com/ROCm/ATOM/commit/e03b7f17a2e2835cc1b9b0f8121f0c54985e0b71"
        },
        "date": 1789490973506,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34994168854 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609151450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34994168854 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609151450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 64.71,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34994168854 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609151450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.94,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/34994168854 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609151450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1676 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "b6e2a39433d73b586c366ca90e661f098eb463e3",
          "message": "Support LMCache KV offload for GLM-5.2 on the vLLM plugin backend (#2231)\n\n* Support LMCache KV offload for GLM-5.2 on the vLLM plugin backend\n\nGLM-5.2 (GlmMoeDsaForCausalLM) cannot use LMCache's own GPU connector:\nLMCache probes for one global KV format and GLM-5.2 registers two\n(MLA latent and DSA indexer keys). AtomLMCacheOffloadConnector drives\nATOM's DenseKVByteCodec from vLLM's KV-connector API instead, so LMCache\nonly ever stores opaque bytes and no format probe runs. Stock LMCache\n0.4.5 is therefore enough -- no source build of 0.5.x.\n\nThe registration mapping needed three things GLM-5.2 does differently\nfrom MiniMax-M3, the first model through this path:\n\n* Indexer entries are spelled `<p>.indexer.k_cache` and belong to\n  `<p>.attn`, not `<p>.index_cache` -> `<p>`. The pairing is the one\n  AiterMlaSparseIndexerMetadataBuilder itself uses, so it is the model's\n  convention rather than a guess. Folding keys on the name, never the\n  shape: a real layer that merely looked indexer-shaped would otherwise\n  be restored under a neighbour's key.\n* IndexShare means only 21 of 78 layers own an indexer at all. A layer\n  without one must get no index_cache slot -- an empty slot would change\n  the codec's per-block byte stride.\n* No scale hook is needed. GLM-5.2's fp8 indexer packs its scale into\n  the moved row and its MLA layers carry only vLLM's scalar _k_scale,\n  so nothing is left behind.\n\nbuild_kv_cache_tensors now also hard-fails when the registered tensors\ndisagree on block count, and the connector hard-fails on multiple KV\ncache groups. The codec derives every segment's per-block stride as\nnumel // num_blocks against one block table; two groups would still\ndivide evenly often enough to pass the codec's own check and then slice\nthe smaller tensor at the wrong granularity, with nothing logged.\n\natom/kv_transfer/offload/ gains the completion-tracking the vLLM plugin\npath needs and the ATOM native path did not: an inflight-job fence\n(wait_for_requests) so a preempted request's copy jobs stop reading HBM\nbefore the blocks are reused, failed-load block draining\n(take_load_error_blocks) so a partially filled block is re-prefilled\nrather than read as valid, and by-request completion on the chunked\nscheduler because vLLM's KVConnectorOutput carries only plain request\nid strings.\n\nMeasured at TP=4 on GLM-5.2-MXFP4: 78 layers registered out of 99\nentries, one KV cache group, 47,700 B per rank per token.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* fix(vllm-plugin): forward ATOM's connector completions from the worker\n\nThe dense offload layout releases a save's block lease through its own\ncompletion channels (DENSE_PAGE_STORE_CHANNEL and\nDENSE_PAGE_SOURCE_SAFE_CHANNEL), not through vLLM's finished_sending or\nfinished_saving sets. The adapter read only the latter and dropped\n`KVConnectorOutput.connector_completions` on the floor, so nothing ever\nreached `connector_completion()` on the scheduler half.\n\nWith early block release on, that is a hard deadlock rather than a leak.\nEvery save freezes its block table into `_save_operation_blocks` and its\nowner into `_save_operation_owner`, and only a store completion pops\nthem. Without it `should_defer_free` never goes false: every finished\nrequest keeps its blocks and its SeqView, and on GLM-5.2 the pool ran dry\nafter ~27 long requests -- zero running, one waiting on capacity, every\nother metric healthy.\n\n`AtomOffloadWorkerMetadata` grows a `completions` list (worker metadata\ntravels by pickle, so the frozen dataclass rides along as-is) and the\nscheduler half applies each event once every rank has reported it, with\nfailure dominant: a store that failed anywhere did not persist that\nrange. The return value of `connector_completion()` is ignored on\npurpose -- the same save also travels the legacy `finished_saving`\nchannel, and completing it twice would retire a newer save generation.\n\nTests drive the real DenseOffloadScheduler, since the deadlock lives in\nthe lease it keeps and not in the adapter's own bookkeeping.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* fix(vllm-plugin): grow the block table as vLLM allocates, not once at admission\n\n`build_connector_meta` caps the save frontier at what the block table\ncovers, which is right -- KV past the table is in no block this connector\nknows about. But the table was only ever set in `update_state_after_alloc`,\nand vLLM calls that exactly once per request, when it leaves the waiting\nqueue, with only the blocks allocated by then. Every block allocated\nafterwards is announced solely through\n`scheduled_cached_reqs.new_block_ids`.\n\nSo for any prompt longer than one prefill budget the table stayed frozen\nat the first chunk, the cap pinned the frontier there forever, the save\nloop saw `aligned == saved` on every later step, and nothing past the\nfirst chunk was ever offloaded. Measured on GLM-5.2 with a 16,384-token\nbudget: 20k-token prompts stored exactly 16,384 tokens and nothing else\n-- the save-event count matched the request count one-for-one, and every\nmetric reported success while half of each long prefix was invisible to\nthe external tier.\n\nGrowth is appended, except for requests in `resumed_req_ids`: those were\nre-admitted after preemption, their old blocks went back to the pool, so\nthe announced ids replace the table rather than extend it.\n\nOnly long prompts reach this, which is why it survived every gsm8k-scale\ntest; it took a 32k-ISL aiperf workload to surface.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* fix(sparse-mla): keep the indexer logits buffer under aiter's 2 GiB cap\n\nA buffer resource descriptor addresses at most 2^31 bytes, so aiter's\nfp8_mqa_logits drops to plain global load/store once the logits tensor\n*reaches* 2 GiB. On gfx950 that USE_BUFFER_STORE=False specialization of\nthe gluon kernel does not survive codegen: the AMDGCN backend trips\n`llvm/ADT/Sequence.h:275: Assertion 'Begin <= End'` and abort()s. There is\nno Python traceback and no HSA fault -- all four TP workers die at once\nmid-request, the engine core reports `Worker proc VllmWorker-N died\nunexpectedly (exit code: None)`, and the API returns 500.\n\nThe existing row-chunk budget was supposed to bound that buffer, but its\nbound was inclusive: `budget_bytes // (row_width * 4) < total_rows` leaves\na product of exactly budget_bytes un-chunked, and the default budget is\nexactly 2048 MB. GLM-5.2 on the vLLM plugin hits the equality squarely --\n16384 rows (max_num_batched_tokens) x 32768 committed tokens x 4 B is\n2 GiB to the byte -- so 8-way concurrent 32k-token prefill crashed the\nserver ~13 s into every run, with or without a KV connector attached.\n\nMove the rule into one helper, make the bound exclusive, and apply the\n2 GiB buffer-descriptor cap even when the soft budget is disabled (0),\nsince exceeding it is a hard crash rather than a memory-pressure\ntrade-off. All four indexer prefill paths that feed fp8_mqa_logits share\nit: the vLLM plugin, native DeepSeek V2/V3.2 and V4, and the GLM-5.x\nkpool indexer.\n\nVerified standalone on gfx950: 16384x32768 aborts, 16256x32768 (what the\nhelper now picks) and 16384x16384 compile and run.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* docs(glm5.2): record the measured LMCache byte-offload result, and the two-pass check\n\nThe recipe shipped without numbers. Two 600 s aiperf pairs on gfx950 x8 (TP=4,\none seed per pair) now say what the tier actually does:\n\n  16 prefixes   25,864 -> 22,679 tok/s   -12.31%\n  64 prefixes   16,420 ->  8,471 tok/s   -48.41%\n\nThe 64-prefix pair is the one to read -- both arms ran clean -- and it is not a\ncase of the tier sitting idle: it supplied 47.2% of all prompt tokens. It still\nloses, and the arithmetic closes. Re-prefilling a token costs 71.0 us; the tier\nmoves one in 60.0 us of retrieve plus 150.3 us of store amortised over a 2.65x\nreuse factor, so 116.6 us, 1.64x recompute. Break-even needs a prefix read back\n~14 times. GLM-5.2's KV is already the MLA latent at fp8, so bytes are not the\nlever -- sparse MLA prefill is simply fast enough that there is no headroom.\n\nTwo configuration defaults were actively wrong and are now documented:\n\n- kv_load_failure_policy defaults to \"fail\", so a chunk evicted between the\n  scheduler-side lookup and the worker-side retrieve becomes a 500 for the user\n  rather than a re-prefill. One run lost 10.09% of its requests to it. The\n  launch line now sets \"recompute\".\n- LMCACHE_MAX_LOCAL_CPU_SIZE must cover the whole run, not the prefix pool. At\n  40 GiB/rank the tier was exhausted ~150 s into a 600 s run; Sizing now works\n  the number out (180) and explains the eviction race that follows.\n\nAlso: the Sizing section recommended a 16-prefix pool, which fits almost\nentirely in HBM -- that off arm served 75.97% of its prompt tokens locally, so\nthe external tier had nothing to do. Corrected to 64.\n\ntools/kv_offload_twopass_check.py is the restore check the recipe describes:\npass 1, flood to evict HBM, pass 2. The off arm returns 0 cached tokens in\npass 2, which is what makes the on arm's 99.84% meaningful. Its --max-tokens\ndefault is 256 because a reasoning model needs room to reach the answer; at 24\nthe marker is truncated and a good restore scores as a failure.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* perf(offload): drop our staging plan cache, #2223 got there first\n\nSuperseded, kept as an empty commit so the rebase records the decision\nrather than losing it.\n\nThis commit cached the chunk-major Triton metadata per plan so a group\ndid not rebuild it. main's #2223 (52b36e50b) solves the same problem one\nlevel up: prepare_chunk_major_groups builds the metadata for *every*\ngroup of a transfer into a single int64 tensor and uploads it once, and\neach group's launch then slices the resident tensor. There is no\nper-group upload left to cache, and _block_gpu_connector's\n_prepare_block_id_stage already routes the dense codec -- the one\nGLM-5.2 uses -- through it.\n\nKeeping both would leave two caches over one upload. Taking main's.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* perf(offload): drop our unconditional async slice copies for #2223's gate\n\nSuperseded, kept as an empty commit so the rebase records the decision.\n\nBoth this commit and main's #2223 (52b36e50b) stop the staging slice\ncopies from blocking. Ours passed non_blocking=True unconditionally;\nmain's _non_blocking_memory_copy asks memory_tensor.is_pinned() first\nand only then, and only on the prepared-ID path.\n\nmain's is the better of the two, and not only because it is safer.\nTorch downgrades a non_blocking copy to a synchronous one when the host\nside is pageable, so an unconditional flag cannot tell a copy that went\nasynchronous from one that silently did not. main's gate carries\nasync_host_copy_chunks / blocking_host_copy_chunks, which answers for\nLMCache's MemoryObjs the question our version could only assume.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* perf(offload): drop the plan-key fast path with the plan cache it served\n\nSuperseded, kept as an empty commit so the rebase records the decision.\n\nThis commit made the per-group setup constant time in two places: a\nbounded plan-cache key instead of one that walked every segment, and a\nnumpy view into the pinned block-id slot instead of torch.as_tensor over\na Python list. Both belong to the plan cache and the per-group ID\nupload, and #2223 (52b36e50b) removes the per-group upload outright --\nthere is no key to shorten and no slot to fill.\n\nIts test (tests/test_dense_staging_plan_key.py) goes with it: it pinned\n_plan_key's separation properties and read count, and neither the\nfunction nor the walk it guarded against exists on main.\n\nNothing measurable is given up. This commit's own number was about 0.2 s\nof a 16.7 s per-rank save budget, under the harness's run-to-run spread.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* perf(staging): size the pack grid by the bytes, not by the widest segment\n\nThe chunk-major pack launched a rectangular grid: one row per (chunk,\nsegment) job, and a column count of cdiv(nblocks * max_seg_bytes, 1024).\nSegments are not the same size. M3 stages, per block and per layer, 16 KiB\nof K and of V next to their 512-byte MXFP8 scales, plus one much larger\ncache -- so every small segment was launched with the largest segment's\ntile count and masked off all but the first tile or two.\n\nOn the geometry the M3 arms actually ran (bytes_per_block=3008512, a\nstaging group of 8 blocks, 23 MiB) that is 1,847,024 programs, about 12\npayload bytes each. It costs what it sounds like: a standalone benchmark\nof that geometry reproduces the 7.7-22.4 GB/s the server logs report for\npack_ms against total_bytes, which is under 1% of this part's HBM\nbandwidth.\n\nSo size the grid by the work. A table maps each flat program id back to\n(job, tile within job), built from the geometry alone -- two int32 entries\nper tile, tens of KiB here. Each job gets its own tile count; nothing is\nlaunched to be masked off.\n\nThat exposed the tile shape, which the old grid had hidden: when most\nprograms move nothing, what the rest cost per lane barely shows. A sweep\nof tile size against warps peaks flat along 8 bytes per lane (643/634/632\nGB/s at 512x1, 1024x2, 2048x4) and falls off either side -- 448 GB/s at\nthe eight warps this had, 45 GB/s at 8192x1. Two warps holds 8 bytes per\nlane at the tile size the rest of the file already assumes.\n\nTogether, on the production geometry:\n\n    before   15.8 GB/s payload   1,847,024 programs\n    after   655.6 GB/s payload      23,984 programs\n\nThe packed bytes are unchanged: old and new kernels agree over all\n17,294,967 bytes of a deliberately lopsided geometry (segments of 7, 512,\n1023, 1024, 1025, 16384 and 980992 bytes, an empty chunk among the\ncounts), and the unpack round-trip restores every touched block and\nleaves the others alone.\n\nRebased onto #2223's prepared-group metadata, which did not exist when\nthis was first written. The tile tables of all groups in a transfer are\nconcatenated and uploaded as one int32 tensor next to the int64 metadata,\nso a transfer still costs a constant number of uploads however many\ngroups it has, and a group's launch is two views into it. They are kept\nout of the int64 block that #2223 builds from a Python list on purpose:\na group is ~24k tiles at production geometry, and unboxing ~48k ints per\ngroup is the cost the batched upload exists to remove.\n\nThe measured 41x is the kernel in isolation. End to end it is worth much\nless on the save side -- an in-server A/B put pack at 1.64x, and save\nruns on the executor thread where it does not block the forward pass.\nThe retrieve side, where unpack is on the critical path, is the leg this\nis kept for.\n\ntests: the tile table's contract -- covers every tile of every job, emits\nnothing for a chunk with no blocks, is sized by total bytes rather than\nby the largest segment, and gives each group of a transfer its own\nnon-overlapping slice of the shared upload.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* perf(offload): build token id tensors through numpy\n\n``torch.tensor(list_of_int)`` unboxes every element through the CPython\nAPI while holding the GIL. Offload runs on save/load worker threads that\ncontend for that lock with the forward loop, so the cost is not confined\nto the worker -- it lands on the model.\n\n``np.asarray`` builds the buffer in C and ``torch.from_numpy`` adopts it\nwithout a copy. Values and dtype are identical, and the tensor aliases a\nfresh buffer nothing else holds, so LMCache owns it outright.\n\nTwo measurements, because they disagree and the smaller one is the one\nto plan against. A microbenchmark at M3's longest requests (32768 ids,\nthree threads spinning on the GIL) gives 16.1 ms per call against 1.8 ms\n-- 8.8x. In the server, across a 180 s window at 440 save calls per\nrank, the conversion moved from 5.07 s to 1.71 s -- 3.0x. The gap is\nrequest length: the benchmark uses the longest requests, the server sees\na distribution, and the numpy path's fixed cost is a larger share of a\nshort one.\n\nEnd to end on MiniMax-M3 mxfp8, TP=4, seed 2026, this and the two\nstaging changes that follow move logical_tpm_per_gpu +2.47% at 46647 KV\nblocks and +5.75% at 16612, where the offload tier is on the critical\npath. Run-to-run variance at fixed seed on this harness is 0.12%.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n(cherry picked from commit ee7eba8597c0effd41087c21a1910ae0c618f6ca)\n\n* debug(offload): decompose a staged transfer into GPU, span, and issue time\n\nRebased onto main's transfer-stats framework (#2223), which already reports\nper-call counts and fast-path evidence through ``last_transfer_stats``. The\nprofile layers timings on top of that dictionary instead of replacing it, so\nthe probe and the offload tests keep reading the counts they assert on.\n\nThe two spans differ: main's counts describe the last ``batched_*`` call,\nwhile the profile accumulates every call since ``reset_transfer_stats`` -- one\nLMCache store issues several. Reporting the window's totals as ``window_*``\nkeeps both available, and ``_last_gpu_connector_transfer_stats`` folds them\nover the per-call counts so the PROF log divides its timings by the byte count\nfrom the same span.\n\nOFFLOAD_TRANSFER_PROFILE=1 is off by default and the shipping path carries\nnone of it: ``_run_staged_pipeline`` issues exactly the calls it always did.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* perf(offload): make the load pool width tunable\n\n`_load_executor` was pinned to one thread while the save pool already had\n`OFFLOAD_COPY_WORKERS`. That asymmetry is invisible until the HBM pool is\nsmall enough for the CPU tier to serve real traffic, and then it dominates.\n\nMeasured on the talos radix workload (MiniMax-M3-MXFP8, TP=4, MTP=7, c25,\n`--num-gpu-blocks-override 7900`, 150 s eval), against the same server with\n`--kv-transfer-config` removed:\n\n| | off | on, 1 load thread | on, 4 load threads |\n|---|---|---|---|\n| logical TPM | 3,046,022 | 2,915,328 | 4,586,372 |\n| total hit | 18.64% | 76.41% | 73.93% |\n| external hit | 0% | 55.30% | 59.86% |\n| TTFT p50 / p90 (ms) | 3561 / 16429 | 13098 / 27800 | 5421 / 12139 |\n| requests completed | 159 | 167 | 242 |\n| load duty cycle / rank | -- | 88% | 118% |\n\nOne thread sat inside `retrieve` for 143 s of a 163 s window. The cost is not\njust the serialized copy: requests park waiting for their load, so the\nscheduler admits far fewer of them (`avg_running` 16.8 off -> 6.3 on), and a\n+57.8pp hit-rate win came out as a 4% throughput loss. Widening the pool\nrestores concurrency to 12.0 and turns it into a 50.6% gain.\n\nThe byte-copy path already keeps its staging buffers and CUDA streams in\nthread-local state (`_BlockGpuConnector._thread_state`), so the extra threads\nare independent; each costs one more `gpu_staging_buffer_bytes` allocation per\nrank (24 MiB at `OFFLOAD_GPU_STAGING_CHUNKS=8`).\n\nDefault stays 1, so existing deployments are unchanged.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n(cherry picked from commit 12c5f9ad67afc69081f2d0b8d66e387894d6c15c)\n\n* docs(offload): the load pool is tunable now, so stop saying it is not\n\nThe env table still read \"LOAD is always a single thread (TTFT-critical)\",\nwhich the load-pool commit had just made false, and both resident-HBM\nformulas still hard-coded one load buffer.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* docs(offload): say what the transfer profile's own instrument costs\n\nThe profiled path brackets each stage with two `Event.record` calls inside\nthe region it times as host issue time. `Event.record` releases the GIL, so\nwith a model co-resident it costs about one interpreter switch interval --\nthe same order as the number being reported. On gfx950 against two\nnon-yielding spinners the two records alone cost 20.4 ms against 5.2 ms for\nthe launch they bracket, and 0.005 ms with the GIL idle; pooling the events\ndoes not help, because the allocation is free and the record is the cost.\n\nSo a reading taken from `issue_pack_ms` -- and from `gpu_span_ms`, which\nstretches by however long the host took to issue the next group -- is partly\nthe instrument. The stage busy times are unaffected: they are GPU timestamps\ntaken when the packet executes. Say so where the instrument is defined,\nrather than leaving the next reader to re-derive it from a number that looks\nlike a measurement.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* perf(staging): skip the stage handshake when both stages share a stream\n\n`OFFLOAD_SINGLE_STREAM` already pointed both stages at one stream, but\n`run_staged_pipeline` went on issuing the four-call handshake around them:\nwait on the free event, record ready, wait on ready, record free. On one\nstream those are no-ops of in-order execution -- semantically. Each still\nenters the GPU runtime, and each of those releases the GIL and has to take it\nback, which with a model co-resident costs about an interpreter switch\ninterval apiece, charged once per staging group.\n\nMeasured on gfx950 against two non-yielding spinners: two `Event.record`\ncalls cost 20.4 ms where the launch they bracket costs 5.2 ms, against\n0.005 ms with the GIL idle. That is why the single-stream mode removed the\nGPU stall without moving throughput -- it never removed any host work. Skip\nthe handshake when the streams are identical, and leave `free_event_valid`\nfalse so a never-recorded event cannot gate a later transfer.\n\nWhile here, keep the pool widths as `save_workers` / `load_workers` instead\nof reaching into `ThreadPoolExecutor._max_workers` from the startup banner.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* fix(offload): stop a failed external-tier load from livelocking a slot\n\nTwo defects turn one unlucky load into a permanently occupied concurrency\nslot. Both are present verbatim in the dense/chunked scheduler and in DSV4,\nso the fix lands in the mixin they share.\n\nTrigger. A lookup hit covering the whole prompt is decremented by one so the\nrequest has something left to compute, and the result goes straight into the\nLoadSpec. LMCache resolves at chunk granularity, so when the prompt length is\nan exact multiple of the chunk size that decrement walks off the boundary and\nnames tokens the tier does not hold: the load's `ret_mask[hbm:lmc].all()`\ncheck can never pass. `_chunk_floor` was already applied to the save floor on\nthe very next line, just not to the hit itself. Floor it, costing at most one\nchunk of re-prefill.\n\nAmplifier. A failed load left no record. `load_failed` clears the pending\nload and the lookup memo, so the next scheduler pass looks up, hits, parks the\nrequest in WAITING_FOR_REMOTE_KVS, and fails again -- forever, holding the\nrequest's KV blocks and its concurrency slot the whole time. This is not\nspecific to the trigger above: any failure (eviction race, exception, short\nretrieve) becomes permanent. Give each request one external-tier attempt; on\nfailure it prefills normally, which is what would have happened with no\nexternal tier at all. The mark is against the sequence, not the ID, so a\nrequest ID leased to a new sequence starts fresh.\n\nMeasured on GLM-5.2 (78 sparse-MLA layers, chunk 64, 32768-token prompts,\nconcurrency 8): every affected request asked for 32767 tokens and got 32704.\nSix of eight workers dead-ended one at a time, the last at t=563s of a 600s\nwindow; 1290.3 of 4800 slot-seconds were lost (26.88%) against a measured\nthroughput drop of 26.93%. One request was retried 137 times at ~1.45 GB per\nattempt; a second run reached 528. On the slots that stayed alive, LMCache on\ncompleted 9.4% more requests per slot-second than LMCache off.\n\n`total_suppressed_load_retries` counts the suppressed second attempts.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* perf(staging): drop the host slot ring -- superseded by #2223\n\nRecorded as an empty commit so the decision stays in history rather than\ndisappearing from the branch.\n\nThe ring existed because every group uploaded its own block IDs through a\nsmall pool of pinned host slots, and on wrap the producer had to\n``event.synchronize()`` on the slot it wanted to reuse. py-spy put 46% of the\nsave thread and 56% of the load thread in that wait, and deepening the ring\n4 -> 32 -> 128 slots moved output throughput 353.77 -> 383.15 -> 393.50 tok/s.\n\nmain's ``prepare_chunk_major_groups`` removes the wait instead of hiding it:\nall groups' pointers, sizes and block IDs for one transfer go into a single\nint64 tensor uploaded once, and each group's launch is a slice of that\nresident tensor. There are no per-group pinned slots left to wrap on -- the\ncurrent file has no ``_NUM_HOST_SLOTS``, no host slot pool and no\n``synchronize`` in the prepare path. The ``OFFLOAD_STAGING_PROBE`` instrument\nthis commit also added measured that wait specifically, so it goes with it.\n\nNot yet re-measured: the 353.77 / 383.15 / 393.50 sweep was taken on our own\nring, not on main's prepared path. Removing the uploads should dominate\ndeepening the ring that buffered them, but that is an argument from mechanism.\nThe rebased base needs its own throughput point before the claim is made.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* docs(glm5.2): the offload tier wins now, and the old analysis was wrong\n\nThe recipe led with \"it costs throughput at both working points tested\" and\nspent a section deriving a break-even of ~14 reads per prefix from measured\ntransfer volume. Both are obsolete: at 64 prefixes the tier is now worth\n+50.4% throughput, and the analysis that said otherwise was reasoning from\nvolume that the livelock had manufactured.\n\nRewrites the result, keeps the -48.41% run rather than deleting it, and says\nwhat was wrong with reading it as a bandwidth limit -- one request in that run\nwas retried 137 times at ~1.45 GiB per attempt, which is where the \"825 s of\ntransfer in a 600 s window\" came from. Replaces the break-even section with\nwhere the cost actually sits: host-side, ~97% of a chunk's 2.1 ms, and a\nstaging-ring depth sweep against it.\n\nStates plainly that the 16-prefix working point has not been re-measured since\nthe fix, so no number for it should be taken from this recipe.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* perf(offload): size the default GPU staging buffer in bytes, not chunks\n\nOFFLOAD_GPU_STAGING_CHUNKS defaults to 2, but a \"chunk\" is not a fixed\nsize: it is LMCACHE_CHUNK_SIZE / block_size blocks. The reference config\n(chunk 256 / block 32) makes that 8 blocks = 16.76 MiB, so the default\nbuys a 33.5 MiB buffer. GLM-5.2 runs chunk 64 / block 64, so one chunk\nis one block = 2.91 MiB and the same default buys 5.8 MiB -- 5.75x\nsmaller than the geometry the default was tuned against. The transfer\ncost that buffer amortizes is per-group, so the small-chunk model pays\nfor it directly.\n\nDerive the default from a byte target instead, applied as a floor-raiser\nso no geometry gets a smaller buffer than it has today:\n\n    chunks = clamp(48 MiB // chunk_bytes, 2, 64)\n\nThe reference geometry still resolves to 2 chunks, unchanged. An\nexplicit OFFLOAD_GPU_STAGING_CHUNKS still wins, and\nOFFLOAD_GPU_STAGING_MAX_BYTES still caps the result.\n\nMeasured on GLM-5.2, TP4, 28K prefix, pool 64, 600 s, seed 71502,\npaired arms, 0 errors in all five:\n\n    CHUNKS   per buffer   tok/s     vs 2      TTFT p50\n    2        5.8 MB       378.73    --        586.61 ms\n    11       33.6 MB      403.24    +6.47%    436.58 ms\n    16       48.8 MB      403.98    +6.67%    425.26 ms\n    32       97.7 MB      403.23    +6.47%    454.51 ms\n    unset    48.8 MB      398.42    +5.20%    446.44 ms\n\nThe last arm is this change running as the default rather than a forced\ncount. It resolves to 16 chunks and a byte-identical 48,844,800-byte\nbuffer, so it and the \"16\" arm are a same-config repeat: their 1.38%\nspread is the measured run-to-run floor for this grid. The three large\nforced arms span 0.19%, below that floor and so indistinguishable, which\nputs 48 MiB inside the plateau rather than on its edge. Taking the\npessimistic member of the repeat pair, the change is worth +5.20%.\nExternal hit rate is 81.0-81.2% in every arm above 2 (79.7% at 2), so\nthe gain is not \"reads less, therefore faster\". Resident staging HBM\nstays bounded at (load workers + save workers) x 48 MiB per rank.\n\nGLM-5.2 is hybrid KV -- 78 sparse-MLA layers at 576 B/token plus 21 DSA\nindexer layers at 132 B/token -- but the DSV4 codec reports one fused\nbytes_per_block covering both (47,700 B/token), so the rule resolves\nonce per rank, not once per layer group.\n\nThe count is clamped above because the buffer is allocated at full size,\nso a geometry with a very small chunk must not turn the byte target into\nan unbounded chunk count; 64 is 4x past the measured plateau.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* Remove the transfer-timing instrument this branch no longer needs\n\nOFFLOAD_TRANSFER_PROFILE was scaffolding for one question -- how a staged\ntransfer splits between GPU work, wall-clock span, and launch overhead --\nand that question has been answered. It is the only knob this branch adds\nthat carries neither documentation nor a test, and the code it guards is\nthe largest single block of the diff: 210 of the 272 added lines in\n_block_gpu_connector.py exist only to feed it.\n\nTwo of the numbers it reports cannot be believed anyway, and its own\ndocstring says so: with a model resident, the pair of Event.record calls\nthat bracket a launch cost 20.4 ms to take while the launch they measure\nruns 5.2 ms, so gpu_span_ms and the issue_*_ms family measure the\ninstrument. The two that were sound, pack_ms and copy_ms, come from GPU\ntimestamps the ordinary stats path already collects.\n\nRemoved: the _TransferProfile / _TimedStage classes and their thread-local\nwindow, the timed variant of the staged pipeline (the untimed call it\nshadowed is restored verbatim), the prepare/from_gpu probes in\nbatched_from_gpu, the _TRANSFER_WINDOW_TOTALS fold in _offload_common, and\nthe six extra fields the dense connector's PROF line carried for them.\ntokens_to_tensor stays -- it is a real saving, not a probe.\n\nThe tree now adds no perf_counter call anywhere: the counts per file match\nmain exactly, and the full unit suite is unchanged against the branch head\n(17 failed, 6362 passed, 101 skipped, 4 errors on both -- the failures are\npre-existing).\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* Address review on the LMCache offload path: five fixes\n\nFive review findings on #2231, each verified against the code they name and\neach landed with a test that goes red when the fix is reverted.\n\n1. Bound the plugin adapter's deferred-free wait (P1).\n   `atom/plugin/vllm/kv_transfer/connector.py` deferred a request's free until\n   every rank reported its save, with no upper bound. One lost report -- a\n   worker that died mid-store, a rank whose `store()` parked inside LMCache and\n   neither returned nor raised -- left `should_defer_free` true for the life of\n   the server: vLLM kept that request's blocks, this adapter kept its SeqView,\n   and `has_pending_push_work` kept the engine stepping over a request that\n   could never finish. `_reconcile_stale_saves` now mirrors the request half of\n   the native engine's reconcile (`model_engine/scheduler.py`), on the same\n   5 s cadence and the same window (`offload_save_abandon_timeout_s`, i.e.\n   LMCache's own pin timeout plus a margin -- past it the copy the deferral\n   protected is provably not running). It runs before `_collect_releases` so an\n   abandoned save is released on the same step.\n\n   Only the request half is mirrored: the lease half is not merely inert on\n   this path but unimplementable. `reclaim_stale_leases` reclaims *block ids*,\n   which the native engine hands to `BlockManager.free_leased_blocks`; a vLLM\n   connector has no such channel -- it can only name request ids in\n   `finished_sending`. Consistently, nothing under `atom/plugin/` ever calls\n   `activate_block_leases`, so no lease exists to reclaim. `abandon_save` is\n   keyed by request id, which is the unit vLLM frees, and clears exactly the\n   state `should_defer_free` reads.\n\n2. Refuse OFFLOAD_LOAD_WORKERS on DSV4 instead of honouring it (P1).\n   `start_load_kv` hands every SLOT load in a worker batch the same\n   `_SlotLoadBatchReservation` -- one staging row, shared -- which is sound only\n   because the load executor runs them in submission order. A second load\n   thread would drive two loads through one staging row at once and corrupt\n   both. The DSV4 connector now pins `load_workers=1` and logs a warning naming\n   the ignored value, rather than silently accepting a knob that reads as\n   \"measured, no effect\".\n\n3. Cap the save frontier in virtual blocks, not physical ones (P2).\n   `build_connector_meta` priced the block table in `kv_cache_block_size`, but\n   under decode context parallelism one scheduler block id covers\n   `kv_cache_block_size * decode_context_parallel_size` tokens -- the unit the\n   rest of the offload stack indexes that same table in\n   (`chunked_scheduler.virtual_block_size`). Priced physically, coverage was\n   under-reported by the DCP factor, clamping away the tail of every prompt on\n   a DCP deployment. Identity when DCP=1.\n\n4. Export `suppressed_load_retries` from `get_statistics()` (P3).\n   The counter was maintained but never reported. A suppressed retry is a\n   silent hit-rate loss -- the request serves correctly, from HBM, having\n   skipped the tier -- so the statistics dict is the only way to see it in a\n   running server.\n\n5. Create `--out-dir` up front in `tools/kv_offload_twopass_check.py` (P3).\n   A bad `--out-dir` used to fail after both passes and the flood had already\n   run; it now fails in 0 s.\n\nTesting: `.github/scripts/run_unit_tests.sh` on Python 3.12, compared item by\nitem against the same command on the base tree: identical failure sets (21\npre-existing failures/errors from this host's aiter build, zero difference in\neither direction). Plugin offload suite: 54 passed.\n\nNote for reviewers: `run_unit_tests.sh` ignores `tests/plugin/`, so CI does not\ncover fixes 1 and 3 -- their tests (four of the five added here) were run\nmanually under Python 3.12 with vLLM installed.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Claude Opus 5 <noreply@anthropic.com>",
          "timestamp": "2026-09-17T14:15:17Z",
          "url": "https://github.com/ROCm/ATOM/commit/b6e2a39433d73b586c366ca90e661f098eb463e3"
        },
        "date": 1789665359694,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35245887981 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609171455 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9484 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9409,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35245887981 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609171455 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9409 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.08,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35245887981 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609171455 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9409 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.95,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8923,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35245887981 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609171455 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1691 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lin Sun",
            "username": "linsun12",
            "email": "linsun12@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "d07089373a6d6020e6455dc3baed884416062b19",
          "message": "fix the cudagraph crash by not assignning state slots for warmup batches (#2273)",
          "timestamp": "2026-09-19T14:05:48Z",
          "url": "https://github.com/ROCm/ATOM/commit/d07089373a6d6020e6455dc3baed884416062b19"
        },
        "date": 1789838094027,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9424,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35454416832 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609191458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9356 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9424,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35454416832 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609191458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.14,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35454416832 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609191458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8976,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35454416832 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609191458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1766 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Satya K Jandhyala",
            "username": "sajandhy",
            "email": "satya.jandhyala@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "bd892e5a3f7d47f07bf117db85bd2b161bb67c47",
          "message": "feat(k3): Kimi-K3 vLLM plugin vision + DSpark draft support (#1910)\n\n* feat(k3): reapply remaining K3 DSpark/vision delta on main\n\nKeep main's later K3/DSpark/core fixes; overlay only the still-unique\nplugin vision, DSpark draft, MLA/metadata, and recipe changes.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Added changes required due to other changes on main.\n\n* Fix Black and Ruff warnings.\n\n* fix(k3): restore vision imports dropped during rebase\n\nThe multimodal plugin classes in kimi_k3.py referenced symbols without\nimporting them, which made Ruff fail in pre-checks CI.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* Removed unnecessary files.\n\n* Addressed PR reviews.\n\n---------\n\nCo-authored-by: whx-sjtu <xiaowang990929@gmail.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-09-20T17:04:26Z",
          "url": "https://github.com/ROCm/ATOM/commit/bd892e5a3f7d47f07bf117db85bd2b161bb67c47"
        },
        "date": 1789924296663,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9454,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35522210327 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609191458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35522210327 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609191458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.15,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35522210327 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609191458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8901,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35522210327 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609191458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1721 | fewshot: 3 | Model: openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "ZhangLirong",
            "username": "ZhangLirong-amd",
            "email": "lirzhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "52a6a96fd27a4812ec69c81f3edeb2d5bfb1c827",
          "message": "fix(moe): use AITER default padding for direct MXFP4 calls (#2336)",
          "timestamp": "2026-09-21T14:19:47Z",
          "url": "https://github.com/ROCm/ATOM/commit/52a6a96fd27a4812ec69c81f3edeb2d5bfb1c827"
        },
        "date": 1790012205760,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35624886706 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609211553 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35624886706 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609211553 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.05,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35624886706 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609211553 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8954,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35624886706 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609211553 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1372 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "d9f0720e2f99168f6f4e5dd07d674cba5b68d610",
          "message": "fix(linear): decide the native group32 path per layer, not per model (#2356)\n\nMiniMax-M3-MXFP8 is an fp8 (1, 32) checkpoint launched with\n--online_quant_config, so every one of its attention and dense linears\nmatched the native group32 source shape while the model-wide online_quant\nflag was set, and LinearBase raised at construction. All 14 nightly\nMiniMax-M3-MXFP8 jobs have failed since #2314; run 35522504237 is the last\ngreen one.\n\nThe flag says the run was launched with online quant, not that this layer\nis affected -- an excluded layer keeps its checkpoint weight. Ask per layer\nvia will_online_requant(), and let a (1, 32) source that online quant will\noverwrite drop the native layout for the generic per_1x32 path, whose\nscale geometry it already matches. A (32, 32) source has no such twin and\nkeeps the error, as does every other rejection the gate made.\n\nshould_stream_online_quant was already computing this predicate inline\nalongside its streaming preconditions; it now calls the named one.",
          "timestamp": "2026-09-22T15:02:27Z",
          "url": "https://github.com/ROCm/ATOM/commit/d9f0720e2f99168f6f4e5dd07d674cba5b68d610"
        },
        "date": 1790096793394,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35753291530 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609221508 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35753291530 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609221508 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.95 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.09,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35753291530 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609221508 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.95 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8976,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35753291530 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609221508 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1956 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "cfe2d38f5af44eb9c778869a10320ce0bb0da5d7",
          "message": "fix(offload): one tier lookup per waiting request, not one per step (#2305)\n\n`get_num_new_matched_tokens` runs before allocation and is gated only on\n`num_computed_tokens == 0`, so a request that fails to allocate goes back\nto the head of the waiting queue and is asked the identical question next\nstep. On a full KV cache that turns one lookup into one lookup per\nscheduler step: a prompt copy, ~5k chunk hashes and a blocking round trip\nto the tier worker, all on the scheduler thread.\n\nMemoize the one expensive input -- the tier `hit` -- and re-derive the\nanswer from it on every call. The frontier is not part of the question:\nhow much of the prompt the tier holds is a property of the prompt, and the\nfrontier only decides how much of that hit is still worth transferring.\nNothing tells the connector when the tier's answer changes, so the memo is\na bounded optimisation rather than a cache: a hit is replayed at most\n`OFFLOAD_LOOKUP_MEMO_STEPS` times and a non-answer backs off for\n`OFFLOAD_LOOKUP_RETRY_STEPS` (both default 32).\n\nA memo-served answer carries no pin, and an answer needs none -- the\nrequest only waits. A transfer does. `build_connector_meta`'s load-emit\nloop is the single choke point where a retrieve reaches the worker on both\nthe native and the plugin path, so the pin is re-taken there, confirm-only:\nthe tier is asked again and the load is dropped as `tier_lost_prefix` if it\nno longer holds what the spec promised. That is one lookup per load\nactually dispatched.\n\nThe MP client's `lookup` now returns `None` on deadline expiry instead of\n0: \"the worker did not answer in time\" is not a hit of zero and must not be\nremembered as one.\n\nApplied to both `ChunkedOffloadSchedulerBase` and `DSV4OffloadScheduler`.\nThe latter releases its pins each step, so it always answers\n`_ensure_lookup_pin` with a fresh lookup.\n\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Claude Opus 5 <noreply@anthropic.com>",
          "timestamp": "2026-09-23T14:57:48Z",
          "url": "https://github.com/ROCm/ATOM/commit/cfe2d38f5af44eb9c778869a10320ce0bb0da5d7"
        },
        "date": 1790184594189,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35888053644 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609231534 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9424 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.956,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35888053644 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609231534 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.91,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35888053644 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609231534 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8878,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/35888053644 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609231534 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.166 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "RzH",
            "username": "NidhoggD1",
            "email": "80086062+NidhoggD1@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "68e0df5e7cc0e9eff9b5f8155ddb99bdcb43b32e",
          "message": "fix(offload): fence dense LMCache saves (#2339)\n\n* fix(offload): fence dense LMCache saves\n\n* fix(lmcache): bind dense save event through guard\n\n* fix(lmcache): harden dense save fence dispatch\n\n* fix(lmcache): safely recover dense save fence failures\n\nTreat a save whose every source group is source-safe on every rank as\nquiescent: no rank still reads its source, so a store failure that arrives\nafter teardown leased nothing may retry or retire at once instead of being\nparked in `_save_retry_blocked` with no reclaim path.\n\nCo-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>\n\n* fix(lmcache): make the dense save fence observable and ordered first\n\nFollow-ups from review:\n\n- `batched_from_gpu` enqueues the producer wait before the block-ID upload,\n  so no pack-stream work of a transfer precedes the dependency, and records\n  `producer_fenced=1` in the transfer stats. `[OFFLOAD-SAVE-PROF]` prints it,\n  so a store that reaches the connector without the event is visible instead\n  of silently unfenced.\n- `producer_event` is keyword-only; a wrapper passing extra positionals can no\n  longer bind one to it.\n- A staging state without a pack stream now raises instead of spinning on\n  `Event.synchronize()`; the fused staging pipeline already rejects that\n  device.\n- `OffloadWorkerMixin._guard` forwards keyword arguments, replacing the\n  `functools.partial` that hid `fn.__name__` from the failure log.\n- The fence comment names the scheduler frontier invariant it rests on\n  (metadata is dispatched before the forward; the save frontier covers only\n  already-forwarded chunks), and the chunked scheduler warns under PP, where\n  `advance_on_schedule` breaks that invariant.\n- Tests now falsify the one-event-per-step and wait-before-upload claims,\n  cover the keyword-only and no-pack-stream paths, and check `_guard`'s\n  kwargs and log name. README and the connector module docstring describe\n  the fence and its LMCache-kwargs dependency.\n\nCo-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Fable 5.1 <noreply@anthropic.com>",
          "timestamp": "2026-09-25T11:01:05Z",
          "url": "https://github.com/ROCm/ATOM/commit/68e0df5e7cc0e9eff9b5f8155ddb99bdcb43b32e"
        },
        "date": 1790441408761,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36254963974 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609261501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.99,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36254963974 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609261501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8992,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36254963974 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609261501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.2191 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "RzH",
            "username": "NidhoggD1",
            "email": "80086062+NidhoggD1@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "68e0df5e7cc0e9eff9b5f8155ddb99bdcb43b32e",
          "message": "fix(offload): fence dense LMCache saves (#2339)\n\n* fix(offload): fence dense LMCache saves\n\n* fix(lmcache): bind dense save event through guard\n\n* fix(lmcache): harden dense save fence dispatch\n\n* fix(lmcache): safely recover dense save fence failures\n\nTreat a save whose every source group is source-safe on every rank as\nquiescent: no rank still reads its source, so a store failure that arrives\nafter teardown leased nothing may retry or retire at once instead of being\nparked in `_save_retry_blocked` with no reclaim path.\n\nCo-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>\n\n* fix(lmcache): make the dense save fence observable and ordered first\n\nFollow-ups from review:\n\n- `batched_from_gpu` enqueues the producer wait before the block-ID upload,\n  so no pack-stream work of a transfer precedes the dependency, and records\n  `producer_fenced=1` in the transfer stats. `[OFFLOAD-SAVE-PROF]` prints it,\n  so a store that reaches the connector without the event is visible instead\n  of silently unfenced.\n- `producer_event` is keyword-only; a wrapper passing extra positionals can no\n  longer bind one to it.\n- A staging state without a pack stream now raises instead of spinning on\n  `Event.synchronize()`; the fused staging pipeline already rejects that\n  device.\n- `OffloadWorkerMixin._guard` forwards keyword arguments, replacing the\n  `functools.partial` that hid `fn.__name__` from the failure log.\n- The fence comment names the scheduler frontier invariant it rests on\n  (metadata is dispatched before the forward; the save frontier covers only\n  already-forwarded chunks), and the chunked scheduler warns under PP, where\n  `advance_on_schedule` breaks that invariant.\n- Tests now falsify the one-event-per-step and wait-before-upload claims,\n  cover the keyword-only and no-pack-stream paths, and check `_guard`'s\n  kwargs and log name. README and the connector module docstring describe\n  the fence and its LMCache-kwargs dependency.\n\nCo-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Fable 5.1 <noreply@anthropic.com>",
          "timestamp": "2026-09-25T11:01:05Z",
          "url": "https://github.com/ROCm/ATOM/commit/68e0df5e7cc0e9eff9b5f8155ddb99bdcb43b32e"
        },
        "date": 1790528457557,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9454,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36332738398 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609271453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9424 | fewshot: 3 | Model: deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36332738398 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609271453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.09,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36332738398 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609271453 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Morpheus Guo",
            "username": "Yuechguo",
            "email": "yuechao.guo@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "aa0c5c3a131d98124726b41ab62342bb8cafb207",
          "message": "feat(mesh): add Envoy ext-proc inference ingress (#2350)\n\n* feat(mesh): add Envoy ext-proc inference ingress\n\nAdd an optional ext-proc gRPC service that shares Atomesh worker state\nand placement policies. Keep HTTP management APIs available while\ndisabling direct HTTP inference routes when ext-proc is enabled.\n\n* fix(mesh): resolve lint and formatting issues in proto vendor script\n\n* ix(mesh): make ext-proc opt-in and harden Envoy ingress\n\n- Gate ext-proc code, protobuf generation, CLI options and tests behind\n  a non-default Cargo feature\n- Support explicit feature selection in pip and Docker builds\n- Prevent duplicate Authorization headers in PD requests by prioritizing\n  worker API keys and preserving client auth when no worker key is set\n- Validate protocol configuration on the first Envoy message, reject\n  unsupported modes immediately and enforce consistency within the stream\n- Preserve Envoy local replies and cancel pending routing decisions\n- Handle body/trailer completion correctly and leave HTTP framing to Envoy\n- Validate Envoy configuration before smoke-test startup and fix\n  overlapping port substitutions\n- Expand authentication and protocol regression tests and update docs\n\n* fix(mesh): harden ext-proc lifecycle and unify ingress execution\n\n- Share admission control and leases between HTTP and ext-proc,\n  returning tokens and concurrency slots on cancellation\n- Bound request buffering and parsing, and handle early replies,\n  backpressure, disconnects and shutdown consistently\n- Unify PD execution around reserved worker pairs, removing\n  external_placement and duplicate selection, rank mapping and retry paths\n- Add reservation deadlines and per-worker outcome tracking\n- Share typed request metadata, candidate filtering, error envelopes,\n  SSE parsing, TLS loading and request metrics without double counting\n- Fix empty subsets, listener collisions, Health Watch cleanup,\n  repeated runtime waits and policy capability forwarding\n- Pin vendored proto revisions and add checksums, path validation,\n  download limits and staged installation with rollback\n- Eliminate ephemeral-port races in CLI and Envoy tests\n- Simplify the ext-proc README and document Docker image builds\n\n* test(mesh): remove hardcoded credential fixtures\n\n* fix(mesh): preserve optional model semantics in ext-proc\n\n- Preserve omitted and null models in /generate as None through planning\n  and PD execution\n- Use the planner's default policy for requests without a model while\n  retaining explicit model, health, and endpoint subset filtering\n- Keep the original model field unchanged in forwarded request bodies\n- Support model-less input_ids with token-based routing policies\n- Extend protocol and real Envoy tests for optional-model requests\n- Fix lint and formatting issues in the proto vendoring script\n- Bump atomesh version to 0.2.0\n\n* fix(mocker): remove obsolete concurrency_queue_tx field\n\n* fix(ext-proc): align request IDs and header forwarding with HTTP ingress\n\n- Share request ID header priorities and fallback generation across HTTP,\n  ext-proc, and mocker\n- Preserve the selected ID through upstream requests, normal responses,\n  processing errors, and Envoy local replies\n- Apply the HTTP forwarding allowlist to request headers and trailers,\n  retaining required protocol headers\n- Preserve header removals when adding PD execution IDs\n- Update the Envoy template for request ID ownership and header mutations\n- Add protocol and real Envoy regression coverage\n\n---------\n\nCo-authored-by: yuechguo <yuechguo@amd.com>",
          "timestamp": "2026-09-28T14:34:09Z",
          "url": "https://github.com/ROCm/ATOM/commit/aa0c5c3a131d98124726b41ab62342bb8cafb207"
        },
        "date": 1790615786914,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36450504580 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609281543 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36450504580 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609281543 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.96,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36450504580 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609281543 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8976,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36450504580 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202609281543 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1547 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "jasen",
            "username": "Jasen2201",
            "email": "yajizhan@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "74fd942b0a2240a99bbb8a737133dfd6e036e40c",
          "message": "fix(mtp): install the draft work plan when warming draft graphs (#2367)\n\n* fix(mtp): install the draft work plan when warming draft graphs\n\n`warmup_draft_graphs` builds its context from the target's capture builder,\nat the target's verify width (max_seqlen_q = mtp_k + 1). `_step_warmup_inputs`\nthen replays `_enter_decode_metadata` to drop that context to one row per\nsequence, but not the `prepare_mtp_decode` call `propose` makes right after\nit, so the target's persistent MLA work plan stayed installed.\n\nOnly persistent-mode MLA reads that plan, and only DPA runs persistent mode,\nso GLM-5.2 with --enable-dp-attention plus MTP walked a plan sized for\nmtp_k + 1 query rows per sequence over a one-row query while warming the\ndraft graphs: a memory access fault in\naiter::mla_a8w8_qh16_qseqlen4_gqaratio16_v3_ps on every rank, under both FULL\nand PIECEWISE cudagraph modes. TP and DCP use non-persistent kernels or\nrebuild the plan themselves, which is why they were unaffected.\n\nMake the warmup follow the rewrite with the same `prepare_mtp_decode` call,\nunder the same only_update rule as `propose`, and install the plan it returns.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* test(mtp): skip the draft warmup test where the drafter cannot import\n\nThe drafter imports aiter at module load and the non-GPU CI runner has no\naiter, so importing EagleProposer failed test collection. Import it through\npytest.importorskip on the module, as tests/test_dspark.py does.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* fix(mtp): replay the full draft metadata advance at warmup, per size\n\nThe warmup called prepare_mtp_decode by hand, which left three gaps:\n\n- It copied only part of what propose does before a mid-step. propose also\n  bumps max_seqlen_k, context_lens and positions, and republishes the fp4\n  indexer schedule. Move that whole sequence into _advance_decode_metadata\n  and call it from both propose and _step_warmup_inputs.\n- kv_indptr and context_lens are bumped in place, and nothing resets them\n  between capture sizes. At page size 1 the MLA capture builder leaves\n  kv_indptr alone, so the bumps pile up across sizes: after sizes 1, 2, 4,\n  kv_indptr is [0, 3, 4, 3, 4], and that negative length goes into the\n  MLA work-plan build. EagleProposer.warmup_draft_graphs now restores both\n  buffers before each size and once after the loop.\n- The warmup passed max_seqlen_k = 0, so kv_indices_generate_triton\n  launched an empty grid and wrote nothing. The shared advance raises it\n  to 1, so the index is written for the one token kv_indptr now holds.\n\nBackends that recompute the draft's slot_mapping (MHA, QSA) undid the\nblanking capture relies on. The warmup now sets those slots back to\nPAD_SLOT_ID so the warmup forward does not write KV.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: yajizhan@amd.com <yajizhan@amd.com@pit2-p03-g53.pit2.tensorwave.lan>\nCo-authored-by: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nCo-authored-by: yajizhan@amd.com <yajizhan@amd.com@pit2-vm-amd-xl-02.amd.pit2.tensorwave.lan>",
          "timestamp": "2026-09-29T08:38:25Z",
          "url": "https://github.com/ROCm/ATOM/commit/74fd942b0a2240a99bbb8a737133dfd6e036e40c"
        },
        "date": 1790701961121,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36597124077 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609291501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36597124077 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609291501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.15,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36597124077 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609291501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "922b3519628a002ae9dbdd4d30683e17d372ff00",
          "message": "build(docker): pin LMCache 0.5.6.dev139+gf22dec28.rocm7.2.4.torch2.10.git3d3aa833.cxx11abi1 wheel (#2438)\n\nBuilt from LMCache/LMCache@f22dec2832124ea4ffeb464553b819a6369d4a30 by https://github.com/ROCm/ATOM/actions/runs/36677914131.\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-09-30T08:50:03Z",
          "url": "https://github.com/ROCm/ATOM/commit/922b3519628a002ae9dbdd4d30683e17d372ff00"
        },
        "date": 1790787334986,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9454,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36743638020 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202609301507 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9416 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36743638020 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609301507 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.06,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36743638020 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202609301507 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9553 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "922b3519628a002ae9dbdd4d30683e17d372ff00",
          "message": "build(docker): pin LMCache 0.5.6.dev139+gf22dec28.rocm7.2.4.torch2.10.git3d3aa833.cxx11abi1 wheel (#2438)\n\nBuilt from LMCache/LMCache@f22dec2832124ea4ffeb464553b819a6369d4a30 by https://github.com/ROCm/ATOM/actions/runs/36677914131.\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-09-30T08:50:03Z",
          "url": "https://github.com/ROCm/ATOM/commit/922b3519628a002ae9dbdd4d30683e17d372ff00"
        },
        "date": 1790873750782,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9522,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36891136399 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610011450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.06,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36891136399 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610011450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/36891136399 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610011450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1403 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "922b3519628a002ae9dbdd4d30683e17d372ff00",
          "message": "build(docker): pin LMCache 0.5.6.dev139+gf22dec28.rocm7.2.4.torch2.10.git3d3aa833.cxx11abi1 wheel (#2438)\n\nBuilt from LMCache/LMCache@f22dec2832124ea4ffeb464553b819a6369d4a30 by https://github.com/ROCm/ATOM/actions/runs/36677914131.\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-09-30T08:50:03Z",
          "url": "https://github.com/ROCm/ATOM/commit/922b3519628a002ae9dbdd4d30683e17d372ff00"
        },
        "date": 1790960276812,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37033186139 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610021511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37033186139 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610021511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.89,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37033186139 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610021511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.9014,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37033186139 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610021511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.213 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "honglie",
            "username": "yhl-amd",
            "email": "hyi@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "868cb029cc154038fb748c24397afb35e7c2bc57",
          "message": "[DSV4] Tuned ASM FP8 decode with split plans; HCA on aiter's persistent V4-NM kernel (#2462)\n\n* perf(dsv4): adapt tuned AITER ASM FP8 decode\n\n* style: use functools cache for device arch\n\n* perf(dsv4): steer AITER decode split pick with kv_len_hint\n\nAITER's V4 NM wrapper can now pick num_kv_splits from a latency model when\ntold the per-token KV length to plan for (`kv_len_hint`). ATOM's decode\nkv_indices buffers are capacity-sized, so AITER cannot derive that length\nitself; the builder publishes the worst case per layer type and the decode\ncall forwards it:\n\n- CSA: window + index_topk\n- HCA: window + max_model_len // 128\n\nBoth depend only on config, so the pick stays fixed across CUDA graph\ncapture and replay. With an AITER build that predates `kv_len_hint`\n(detected from the wrapper signature), CSA keeps the batch split table and\nHCA keeps AITER's own auto pick.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* perf(dsv4): pass AITER decode split plans through attention metadata\n\nReplace kv_len_hint with an explicit split plan. The V4 metadata builder\ncalls AITER's get_mla_v4_nm_split_plan once per decode step for each sparse\nlayer type and stores (num_kv_splits, split_indptr) on the attention\nmetadata; the fp8 ASM decode forwards both to mla_decode_fwd_v4_nm.\n\n- Plans are sized for the padded row count and the longest kv_len of the\n  layer type (SWA: window, CSA: window + index_topk, HCA: window +\n  max_model_len // 128), so capture and replay agree.\n- split_indptr lives in persistent forward_vars buffers (per ubatch prefix)\n  that the builder rewrites in place before each forward; graphs of\n  different sizes share them.\n- MTP draft steps clear the SWA plan (it is sized for the verify rows) and\n  fall back to AITER's own pick.\n- AITER builds without get_mla_v4_nm_split_plan keep the CSA batch table.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* refactor(dsv4): one split-plan path, owned by whoever builds the decode CSR\n\n- v4_decode_split_plan (paged_decode) is the single place that knows about\n  aiter's get_mla_v4_nm_split_plan; it returns None on older aiter, which\n  leaves the split pick to aiter.\n- Each owner of a decode CSR builds its plan next to it, in its own\n  persistent split_indptr buffer: the V4 metadata builder (SWA/CSA/HCA for\n  verify, SWA for the MTP draft) and DSpark's DSparkIndexBuffers (built with\n  the CSR at stage 0, read by every stage).\n- sparse_attn_v4_paged_decode takes one split_plan argument; the model picks\n  it in the same ratio branch as kv_indices / kv_indptr.\n- Drop the legacy CSA batch table and the query_group / kv_kind parameters\n  it needed.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* [DSV4] Run HCA fp8 decode through aiter's persistent V4-NM kernel\n\nHCA (compress_ratio 128) decode calls now use\naiter.mla.mla_decode_fwd_v4_nm_ps: one launch that plans the KV split on\nthe GPU from kv_indptr and merges the partials in-kernel, so no host-side\nsplit plan and no stage-2 merge.\n\n- atom/model_ops/v4_kernels/hca_persist.py: gates, per-device workspace\n  (get_mla_v4_nm_ps_workspace) and the call. Taken only for fp8 KV, 128\n  local heads, gfx950, row-dense KV pools and\n  ATOM_V4_HCA_PERSIST_MIN_ROWS <= rows <= 32768; everything else stays on\n  the decode ASM + split plan. An aiter without the kernel stays on the\n  ASM path and logs once.\n- The V4 metadata builder allocates the workspace at init, before warmup,\n  KV sizing and graph capture. All HCA decode calls run on the forward's\n  compute stream, so one workspace per device is enough.\n- sparse_attn_v4_paged_decode takes the caller's compress_ratio (passed\n  from DeepseekV4Attention's decode call site).\n- ATOM_V4_HCA_PERSIST (default 1) and ATOM_V4_HCA_PERSIST_MIN_ROWS\n  (default 15), documented in docs/environment_variables.md.\n- Tests: mocked dispatch rules, and a gfx950 test against the ASM path\n  and the torch reference, including padded rows, an offset kv_indptr and\n  CUDA-graph replay with changing KV lengths.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* [DSV4] Allocate the persistent HCA workspace at model load on every path\n\nOnly the native V4 metadata builder called hca_persist.prepare(). The vLLM\nand SGLang plugins reach the same persistent HCA decode branch without that\nbuilder, so their workspace was allocated lazily on the first qualifying\ncall: after KV sizing, and as a hard failure if that call was being\ncaptured into a CUDA graph.\n\n- Every HCA DeepseekV4Attention layer now calls\n  hca_persist.prepare_if_usable() at construction (switch on, fp8 KV,\n  128 local heads, gfx950), so model load allocates the workspace in native\n  ATOM and in both plugins, before KV sizing and graph capture. The native\n  builder call stays (idempotent) and shares the eligibility check.\n- The dispatch gate asks hca_persist.workspace_ready(): a call that finds\n  no workspace allocates it when eager, and stays on the ASM path under\n  capture instead of raising.\n- Tests: CPU dispatch tests for the capture fallback and the layer-init\n  hook; GPU test capturing a graph with no workspace (ASM result checked\n  against the reference).\n\nSigned-off-by: yihonglie <hyi@amd.com>\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* [DSV4] Satisfy ruff in the persistent HCA changes\n\nFold hca_persist into the existing v4_kernels import, drop the E402 noqa\ndirectives ruff no longer enables, use dict literals in the GPU test, and\nunderscore an unused unpacked tensor. No behaviour change.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* [DSV4] Fix the non-GPU unit tests for the split-plan and HCA imports\n\ntest_deepseek_v4_transfer_regions loads the real deepseek_v4_attn against a\nfixed set of import stubs, which did not cover what the decode changes added:\naiter.dist.parallel_state.get_tensor_model_parallel_world_size,\nv4_kernels.v4_decode_split_plan and v4_kernels.hca_persist. Under the CPU\nrunner the module then failed to import (41 errors); with test_pp collected\nfirst, its narrower parallel_state stub was picked up instead. Supply the\nthree in the test's own stub set (hca_persist reports itself unusable, as it\nis without aiter), and use a dict literal in the prefill dispatch test.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* [DSV4] Skip the HCA split plan where the persistent kernel runs; review fixes\n\n- The metadata builder no longer builds the HCA split plan for forwards whose\n  HCA decode the persistent kernel takes (it plans on the GPU from the real\n  kv_indptr). The decision uses only init-time state (workspace allocated\n  before any capture) and the row gate shared with dispatch\n  (hca_persist.rows_ok), so capture and every replay agree; a call the kernel\n  then declines gets aiter's own split pick.\n- _prepare_hca_persist delegates to hca_persist.prepare_if_usable and returns\n  whether HCA can take the kernel.\n- DeepseekV4Attention passes its own kv_fp8 flag to prepare_if_usable.\n- Docs: the workspace is allocated at model load, not by the builder; the\n  split-plan helper reference points at ROCm/aiter#6126.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* [DSV4] Build decode split plans on the host from one constant table\n\nEvery fp8 decode split plan is now (s, split_table[s - 1]): aiter's host-only\nsplit count (get_mla_v4_nm_num_kv_splits) and a row of a [16, T + 1]\nuniform split_indptr table built once at init (v4_uniform_split_table).\nNo forward writes a split_indptr any more, and CUDA graphs of every size\nread constant memory, so a graph can no longer see another size's plan.\n\n- The builder's per-layer-type, per-ubatch and MTP-draft split_indptr\n  buffers are replaced by the one shared table; DSparkIndexBuffers keeps its\n  own table sized for its draft rows.\n- With planning free, the HCA plan is built again for every forward (the\n  persistent kernel ignores it), so the builder no longer tracks whether HCA\n  takes that kernel.\n- A split count beyond the table, or rows beyond it, leaves the pick to aiter.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n* [DSV4] Describe split plans as plain tuples in the docstrings\n\naiter no longer has MlaV4NmSplitPlan; ATOM's plans were already\n(num_kv_splits, split_indptr) tuples from v4_decode_split_plan.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nSigned-off-by: yihonglie <hyi@amd.com>\n\n---------\n\nSigned-off-by: yihonglie <hyi@amd.com>\nCo-authored-by: Claude Opus 5.5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-10-04T15:20:15Z",
          "url": "https://github.com/ROCm/ATOM/commit/868cb029cc154038fb748c24397afb35e7c2bc57"
        },
        "date": 1791137649492,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37220817574 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610041628 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9454 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37220817574 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610041628 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.01,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37220817574 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610041628 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.887,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37220817574 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610041628 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.21 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "97359d6df46c59736468168b7be8bc50b482a1a9",
          "message": "ci: locate Pre Checkin run by commit; add concurrency 1 to benchmark grid (#2480)\n\n* ci: locate the Pre Checkin run by commit in check_signal.sh\n\nThe gate listed Pre Checkin runs with server-side --branch/--event\nfilters and then matched the SHA locally. Those filtered listings\nintermittently return stale pages: on 2026-10-06 the newest run they\nreturned was from 2026-09-29, so \"Check Pre Checkin Signal\" in run\n37479756946 retried 20 times and failed, although the Pre Checkin run\nfor the same commit (37479757234) had already succeeded at 14:39.\n\nQuery by --commit (the head_sha filter) instead, and apply the branch\nand event conditions in the jq select. Matching semantics are unchanged:\nschedule and workflow_call still skip the event condition.\n\n* ci(benchmark): add concurrency 1 to the native benchmark grid\n\nThe lowest concurrency in both default scenarios (nightly 8k/1k, weekly\n1k/1k) was 4. Add 1 to both lists, and lower conc_min from 4 to 1 on the\neight speculative-decoding variants (MTP3, DSpark, EAGLE3) so they run it\ntoo: concurrency 1 is where speculative decoding pays off the most. The\nlegacy matrix had excluded MTP3 at 1 and 2 only to save CI time.\n\nEach cadence gains 21 GPU jobs (13 base + 8 speculative variants):\nnightly 169 -> 190, weekly 164 -> 185. The first-level matrix size is\nunchanged (28 / 26 configs).\n\ntest_benchmark_catalog: drop (\"-mtp3\", 1) and (\"-mtp3\", 2) from the\nexpected exclusions, and add (\"-dpa\", 1) since DPA keeps conc_min 64 and\nthe grid now contains 1. README example updated to match.",
          "timestamp": "2026-10-06T15:20:36Z",
          "url": "https://github.com/ROCm/ATOM/commit/97359d6df46c59736468168b7be8bc50b482a1a9"
        },
        "date": 1791306646351,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9553,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37495102243 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610061600 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9522,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37495102243 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610061600 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.19,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37495102243 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610061600 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.99,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8855,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37495102243 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610061600 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1706 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f502a786a1360aa3f20f5d1a2371e03b37b4171e",
          "message": "plugin/vllm: upgrade the ATOM vLLM plugin to 0.31.0 (#2236)\n\n* plugin/vllm: upgrade the ATOM vLLM plugin to 0.29.0\n\nvLLM 0.29 reworked the KV cache layout contract (#51718): a backend now\ndeclares the layouts it supports and customizes its own spec, every layer is\nhanded its cache through bind_kv_cache(), and each layer's logical view is a\n4D [B, H, N, C] tensor. This adapts the plugin to that contract and to the\nsmaller API moves around it.\n\nKey changes:\n\n- pin one layout (LBHNC) for the whole plugin, and ask customize_spec for two\n  head slots so K and V share a page (\"doubled page\"); the metadata builder\n  re-indexes block tables and slot mappings into that half-page space\n- teach M3's sparse kernels a block_page_stride, since consecutive logical\n  blocks sit 16 physical 16-pages apart once K and V overlap half a block\n- size the fp8 KV scales in bind_kv_cache() rather than on the first forward:\n  0.29 captures cudagraphs against a throwaway profiling KV cache before the\n  real one is sized, so a first-forward allocation is both stale and taken\n  from the graph pool\n- follow the API moves: KVCacheTensor strides/offsets, MLADCPManager's new\n  module, initialize_kv_cache()'s extra keyword, and WeightsMapper.\n  get_rename_mapper() replacing get_unstacked_mapper()\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* [ATOM Plugin CI] Cover M3 under fp8 KV + EAGLE3 in the vLLM accuracy matrix\n\nThe M3 cell ran with --kv-cache-dtype auto and no speculative config, so it\nexercised neither fix in this PR: the index cache never reached the fp8 label\npath, and the decode segment was uniform by construction.\n\nReplace it with the combination that did break -- fp8 KV cache plus an EAGLE3\ndraft (Inferact/MiniMax-M3-EAGLE3-GQA, num_speculative_tokens=3). Everything\nelse about the cell is unchanged.\n\nMeasured on 4x MI355X TP4 with MiniMax-M3-MXFP8 and the same draft, gsm8k\n5-shot chat over the full 1319 questions: 0.9530 flexible-extract with a mean\nacceptance length of 3.27, against 0.9484 for the same build without spec\ndecode. The threshold stays 0.93; the native accuracy catalog lists 0.9469 for\nMXFP4 + EAGLE3 at the same threshold.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* Map vLLM 0.29's DeepseekV32MTPModel draft arch onto ATOM's MTP\n\nvLLM 0.29 renamed the MTP draft architecture of DSA-family targets.\n``SpeculativeConfig.hf_config_override`` now computes\n\n    use_v32_mtp = hf_config.model_type in (\"deepseek_v32\", \"glm_moe_dsa\")\n\nand writes ``[\"DeepseekV32MTPModel\" if use_v32_mtp else \"DeepSeekMTPModel\"]``\ninto the draft config; 0.28 always wrote ``DeepSeekMTPModel``. The plugin's\nregistry override table only knew the old name, so the GLM-5.2 draft fell\nthrough to vLLM's native ``DeepseekV32MTP`` instead of ATOM's wrapper.\n\nThe native path then mis-built layer 78: the checkpoint excludes\n``model.layers.78.mlp.shared_experts.*`` from quantization, but vLLM prefixes\nthe draft block with ``mtp_block.``, so the exclude entry no longer matches and\nthe shared experts were created as MXFP4 packed parameters. Loading the bf16\nweight into them failed:\n\n    param (1024, 3072) PackedvLLMParameter vs loaded (2048, 6144) bf16\n    AssertionError in load_merged_column_weight\n\nRegister ``DeepseekV32MTPModel`` alongside ``DeepSeekMTPModel`` everywhere the\nold name appears -- the registry override, the ATOM model class table, and the\ntwo ``model_arch`` checks in ``ATOMMoEForCausalLM.forward`` -- and extend the\ninput-mask contract test to cover it.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* Expose get_mtp_target_hidden_states only on DeepSeek-V4 MTP targets\n\nvLLM's runner lets an MTP target override the hidden state handed to the\ndrafter. The old runner asked for it defensively:\n\n    alt = getattr(self.get_model(), \"get_mtp_target_hidden_states\",\n                  lambda: None)()\n    if alt is not None:\n        hidden_states = alt\n\nThe new ``vllm/v1/worker/gpu/model_runner.py`` -- which 0.29 uses for this\nconfiguration where 0.28 still used ``gpu_model_runner.py`` -- drops the None\ncheck and subscripts the result directly, in both ``_dummy_run`` and\n``execute_model``:\n\n    if hasattr(self.model, \"get_mtp_target_hidden_states\"):\n        pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()\n        spec_hidden_states = pre_hc_hidden_states[: hidden_states.shape[0]]\n\nThe attribute is now a promise to return a tensor. ATOM exposed it on every\nMTP target, but only the DeepSeek-V4 forward branch ever fills the residual\nbuffer it reads, so GLM-5.2-MXFP4-MTP returned None and died in profile_run:\n\n    TypeError: 'NoneType' object is not subscriptable\n\nGate the attribute on the V4 architectures that can actually answer it.\nDeepSeek-V4-Flash is unaffected -- its buffer is non-None -- and no other\ntarget advertises the hook any more.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* plugin/vllm: drop the doubled-page KV debug instrumentation\n\n_debug_kv_bounds and _debug_pack were scaffolding for bringing up the\n0.29 doubled-page KV rebase. They printed one bounds report per\npadding/real slot regime and raised on out-of-bounds addressing, which\nwas how the rebase got pinned down -- but the rebase is settled now and\nthe helpers cost an os.environ lookup on every attention forward.\n\nRemoving them also drops the `import os` each file only had for the\ngate.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* plugin/vllm: survive extend segments that have no preceding KV\n\nvLLM 0.29 profiles cudagraph capture memory before the KV cache exists\n(`profile_cudagraph_memory` -> `prepare_inputs_to_capture`), which builds\nattention metadata from `InputBatch.make_dummy`. Those dummy requests get\n`seq_len == query_len`, and when `num_tokens` does not divide `num_reqs`\ntheir query lengths disagree, so the MHA builder's gluon-decode widening\nmoves the whole segment into the extend path. `computed_kv_lens` is then\nall zeros and `num_chunks` is 0, which used to blow up two ways:\n\n  metadata.py: `cu_seq_lens_cpu[:, -1].max()` over an empty tensor\n    RuntimeError: max(): Expected reduction dim to be specified for\n    input.numel() == 0\n  layer_mha.py: `chunked_output` stays None and is handed to\n    `merge_attn_states` as `prefix_output`\n\nZero chunks is a meaningful state, not a bug to paper over: no request in\nthe segment has any KV before its queries, so the causal varlen pass over\nthe new tokens is already the complete answer. Keep `num_chunks` at 0 and\nteach both sides to mean it.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* plugin/vllm: give aiter's MLA cache store the 3D page it asserts on\n\n0.28 handed MLA layers a [num_blocks, block_size, kv_lora_rank + pe_dim]\npage. Under 0.29's [B, H, N, C] per-layer view the same cache is four\ndimensional -- (98304, 1, 1, 576) at K3's shape -- and\naiter.concat_and_cache_mla reads the latent width off axis 2:\n\n    AITER_CHECK(kv_cache.size(2) == kv_lora_rank + pe_dim);\n\n1 != 576, so every rank aborts the first time the kernel runs.\n\nOnly the DCP fallback reached it. AttentionForVllmMLA.forward prefers\nvLLM's own concat_and_cache_mla_rope_fused, which is 0.29-aware, and\ndrops to the aiter kernel only when dcp_world_size > 1. The two\nfused_qk_rope_concat_and_cache_mla call sites in this file already fold\n[H, N] with the same view; this one did not.\n\nIt surfaced at startup rather than at the first real forward because\n0.29's profile_cudagraph_memory() allocates a real minimal KV cache\nbefore capture, so the store executes during determine_available_memory().\nThrough 0.28 the profile run saw kv_cache.numel() == 0 and skipped it.\nSame class as the num_chunks == 0 crash of section 14.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* plugin/vllm: squeeze 0.29's MLA head slot at the bind point\n\nvLLM 0.29 views every layer's KV cache as [B, H, N, C] and upstream's\nMLAAttention.bind_kv_cache squeezes H once so consumers keep seeing the\n0.28 page. AttentionForVllmMLA inherits AttentionLayerBase's default,\nwhich binds the view as-is, and _get_layer_context hands layer.kv_cache\nto the custom op verbatim -- so the extra dimension reached every\nconsumer, on the forward path and off it.\n\nFour read the rank. aiter.concat_and_cache_mla asserts size(2) and\naborted case 04 during profiling; its non-DCP sibling\nops.concat_and_cache_mla_rope_fused checks dim() == 3 and would abort\nany dense non-DCP MLA model on first prefill, which no cell in the\nsuite is; the DSpark drafter's context-row write hits the same aiter\nassert at the first draft step, and before that silently turns off the\nfused context-KV kernel, which gates on dim() == 3; and the chunked-\ncontext gathers read size(1) as the block size with no rank check,\nwhich is correct only because K3's kernel block size is 1.\n\nOverride bind_kv_cache instead of patching the call sites, matching\nwhat the MHA layer, M3's index cache and the V3.2 indexer already do.\nGuarded on dim() == 4 and shape[1] == 1, so a 0.28-shaped page and a\ntwo-head-slot spec both pass through untouched.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* plugin/vllm: say in the MLA bind docstring what the guard is for\n\nUpstream squeezes the head slot twice, not once -- `MLAAttention` and its own\nK3 MLA layer carry the same body word for word -- so three dimensions is\nupstream's contract for an MLA layer and this override is parity.\n\nThe fused store checks `size(2)` before `dim()`, so a four-dimensional page\naborts on the size and prints nearly what aiter's check prints; only the file\nname separates them. Say so before someone debugs the wrong kernel.\n\n`get_supported_kernel_block_sizes()` returns `[1]` for the dense MLA backend,\nso `N == 1` there is structural rather than a chosen default -- the gather's\ncoincidence cannot be configured away, and only sparse (`[1, 64]`) has a block\nsize above 1.\n\nAlso state what the `dim() == 4` guard is for: both upstream copies squeeze\nunconditionally, which would flatten a 0.28-shaped `[B, N=1, C]` page to\n`[B, C]`. And note that re-lighting `use_fused` makes the first booting arm\nalso the first to run the fused context-KV kernel under 0.29 -- two moving\nparts, not one.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* plugin/vllm: state the fold's head-slot precondition in the guard\n\nNarrow `write_context_kv_latent`'s fold to `shape[1] == 1` so it states\nthe same head-slot precondition as `bind_kv_cache` instead of a looser\none. A page with more than one published head slot now falls through\nfour-dimensional and fails in `model_ops` rather than being folded into\ninterleaved rows.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* test(plugin): skip vLLM tests when the platform probe raises, not just ImportError\n\n`pytest.importorskip(\"vllm\")` only converts ImportError into a skip. On a host\nwith no GPU, importing vllm raises RuntimeError from vllm/platforms/rocm.py's\n`_get_gcn_arch()`, so these modules ERROR at collection instead of skipping.\n\nReplace it with an explicit try/except over both exception types. Applied to all\nthree files carrying the pattern, including the pre-existing\ntest_vllm_mha_backend.py.\n\nNote these modules are not collected by CI at all -- run_unit_tests.sh passes\n--ignore=tests/plugin -- so this only affects a full `pytest tests/` run as\ndocumented in CLAUDE.md.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* test(plugin): cover the MLA bind-point guard, where CI can run it and where it cannot\n\nde5ce82a1 shipped the bind_kv_cache override with no test, and the accuracy\nsuite has no dense non-DCP MLA cell, so it had coverage from neither direction.\nIts guard is also the one most likely to be \"simplified\" into upstream's\nunconditional squeeze(1), which would eat the block dimension of a 0.28-shaped\n[B, N=1, C] page instead of a head slot.\n\ntests/plugin/test_vllm_mla_bind_kv_cache.py binds three shapes through the real\nmethod and asserts shape plus view-not-copy. It only runs where vLLM imports,\nwhich is not CI: run_unit_tests.sh passes --ignore=tests/plugin.\n\ntests/test_vllm_mla_bind_guard_contract.py reads layer_mla.py with ast and\nasserts every squeeze in bind_kv_cache is conditioned on both the rank and the\nhead-axis size. Narrower, but it runs in the job where a regression would land,\nfollowing the precedent set by tests/test_kv_pool_contract.py.\n\nBoth were mutation-checked: replacing the guard with `if True` fails each.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* test(plugin): evaluate the MLA bind guard instead of pattern-matching it\n\nThe CI-collected half of the bind-point cover asserted that the squeeze sat\nunder an `if` mentioning `dim` and `shape`. That is a check on the shape of the\ncode, and it behaves the way such checks do: a second squeeze under the same\ncorrect guard turned it red, while rewriting the guard to\n`dim() == 3 and shape[1] == 7` left it green.\n\nLift the guard expression and the squeeze call out of the AST and evaluate them\nagainst real tensors instead -- `pre-checks.yaml` installs CPU torch, and 73\ntests under `tests/` already import it. What is asserted is now the decision the\ntwo lines make, so an equivalent rewrite (`size(1) == 1`, reordered conjuncts)\npasses and a wrong axis, a wrong rank or a hoisted squeeze does not.\n\nMeasured on ten mutants, all matching the intended verdict. Relaxing\n`shape[1] == 1` to `>= 1` stays green on purpose: `squeeze(dim)` is a no-op when\nthat dimension is not 1, so the mutant cannot change the output for any input.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* test(vllm): cover the MLA fold point, not just the bind point\n\n`AttentionForVllmMLA` spells `dim() == 4 and shape[1] == 1` twice --\nonce in `bind_kv_cache`, once in `write_context_kv_latent` -- and only\nthe first was covered. The two are not equally forgiving. `squeeze(dim)`\nis a no-op when that dimension is not 1, so relaxing `== 1` to `>= 1` at\nthe bind point is an equivalent mutant; `view` has no such rule, so the\nsame edit at the fold turns a two-head-slot page into twice as many\nblock rows, head-major, with the second slot's rows reading as block\nindices past the end of the first. `grep -rln write_context_kv_latent\ntests/` returned nothing.\n\nBoth tests in `test_vllm_mla_bind_guard_contract.py` are now\nparametrised over both points, which also asserts what the two\ndocstrings claim -- that they read as one rule -- by owing the same four\nanswers. Evaluating the guard is blind to anything outside the two\nexpressions, so a second, narrowly syntactic test checks that the\nnormalised page is assigned back and reaches the method's exit; it\nasserts that the value flows, not how the guard is written.\n\nMeasured green against 20 mutants, 10 per point, including the pair that\nmotivated this: `>= 1` green at the bind point and red at the fold.\n\nAlso corrects the `write_context_kv_latent` docstring, which said a\ntwo-slot page would \"fold into alternating rows\". Measured, the fold on\na contiguous `[B, H, N, C]` page is head-major (`0,0,0,1,1,1`);\nalternating rows are what a `[B, N, H, C]` layout would give.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* fix(vllm): route all four MLA page crossings through one guarded fold\n\n`write_context_kv_latent` guarded its fold; sweeping for the same\nexpression found three more that did not -- `forward_impl` twice and\n`forward_impl_sparse` once. All three receive `layer.kv_cache`\n(`ops.py:16`), the page `bind_kv_cache` has already normalised, so the\nfold is an identity on everything the system can produce today. For a\nspec publishing K and V as two head slots it is not: `view` has none of\n`squeeze`'s no-op rule, so those three would concatenate head-major and\nthe second slot's rows would read as block indices past the end of the\nfirst -- silently, while the one guarded site correctly passed such a\npage through four-dimensional.\n\nThe four folds collapse into `_as_atom_page`. Measured bit-identical to\nthe old inline fold on every reachable page: 0.28 `[B, N, C]` including\n`N == 1`, 0.29 `[B, 1, N, C]` including `N == 1`, and a uint8 fp8 page.\nThe only input whose result changes is the two-head-slot page, which now\ncrosses four-dimensional into the kernels' own rank assertions.\n\nThis also corrects how an old green was read: the sparse cells passed\nbefore de5ce82a1 because an unconditional fold is accidentally right for\n`H == 1`, not because this rule had ever been exercised.\n\nThe contract test is parametrised over `bind_kv_cache` and\n`_as_atom_page`, and a third test asserts no fifth inline fold exists so\nthe sweep does not have to be redone by hand. 24 mutants, all as\nexpected -- including `shape[1] >= 1`, green at the bind point where it\nis equivalent and red at the fold where it is a defect.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* Tighten _as_atom_page to the strictest of the four guards it merged\n\n873eef239 replaced four inline folds with one helper. Three of those sites\nfolded unconditionally and the fourth guarded with\n`dim() == 4 and shape[1] == 1`; the helper took `dim() != 4 or shape[1] == 1`,\nwhich is neither -- it is the union, and it admits strictly more than the site\nthat had a guard.\n\nMerging crossings into one helper is where the admission set gets decided, and\nthe trade was not visible in that commit's message. On every page the system\ncan produce the two forms are not merely equal but the same tensor: the two\nrank-3 pages fold to a view of the same storage, so the fold is a no-op, and\n`data_ptr` is identical. They diverge only on pages that are malformed rather\nthan differently shaped, and there the union is the worse of the two:\n\n  input               strict (this commit)    union (873eef239)\n  (8, 576)            (8, 576)                (8, 1, 576)\n  (8, 1, 1, 16, 576)  (8, 1, 1, 16, 576)      (8, 16, 576)\n  (8, 16, 1152)       (8, 16, 1152)           (8, 32, 576)\n\nAll three stop tripping a check they used to trip. `(8, 16, 1152)` is the sharp\none: a page with the wrong entry width used to cross rank-3 and fail aiter's\n`size(2) == kv_lora_rank + qk_rope_head_dim` assertion, and under the union it\nis silently reshaped into satisfying it -- `[B, N, 2C]` arriving as `[B, 2N, C]`\nis the same head-major concatenation this guard exists to prevent, one axis\nover. None of the three is reachable today, so this is not a live bug; it is\nthe failure class the guard exists to remove, reintroduced silently.\n\nThe condition is now word for word the one `bind_kv_cache` uses.\n\n873eef239's message also carried an unscoped claim -- \"the only input whose\nresult changes is the two-head-slot page\" -- which is true against the three\nunguarded sites and false against the guarded one. The scoped claim in the same\nmessage (\"bit-identical on every reachable page\") was correct.\n\nThe contract test's four CASES were exactly the four reachable shapes, so it\nhad no discriminating power here: both forms passed. Three rows are added for\nthe shapes above, and both normalisation points owe the same answer for all of\nthem. Verified: the union form now fails the `_as_atom_page` parametrisation.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* fix(minimax-m3): give the unfused emit path the block stride it takes\n\n`_emit_sparse_block_table_row` takes `block_page_stride` on this branch, and\nthe fused path passes it, but `_emit_sparse_block_table_kernel` neither\ndeclared it nor passed it on. Its call supplied 11 arguments to a 12-parameter\ndevice function, so `NUM_KV_HEADS` bound to `block_page_stride`, `BLOCK_SIZE_T`\nbound to `NUM_KV_HEADS`, and `BLOCK_SIZE_T` had nothing left to bind. That\nkernel is reached by M3 sparse attention on the aiter-selector path with\nemission on, and nothing in the non-GPU suite compiles it, so CI stayed green.\n\nThe stride cannot be folded into `pages_per_block` here. Under vLLM 0.29 a\nlogical block spans two head slots, so consecutive logical blocks sit 16\nphysical pages apart while each fills only 8; hard-coding both to\nPAGES_PER_SPARSE_BLOCK would emit a block table off by half a block per\nlogical block, on this path alone.\n\nThe three lines restored here were the resolution of a merge that the rebase\nonto main linearised away. Verified by replaying every line the pre-rebase\nbranch added across all 23 touched files: the only ones now absent are the\nfour doc pointers removed on purpose.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* benchmark: give Qwen3.5-397B-MXFP4 TP4 an explicit lm-eval budget\n\nThis cell carried no client_command, so atom_oot_test.sh fell through to its\ndefault lm-eval invocation, which passes no max_gen_toks and therefore takes\nlm-eval's own default of 256 (lm_eval/models/api_models.py). That truncates\nthis reasoning model mid-generation and costs roughly ten points.\n\nMeasured on this branch with TP4 as the only server flag, gsm8k 3-shot,\nexact_match flexible-extract over all 1319 samples:\n\n  max_gen_toks=256   0.8506 / 0.8522\n  max_gen_toks=2048  0.9439 / 0.9500 / 0.9568\n\nThe added client_command is the default invocation plus max_gen_toks=2048,\nso nothing else about how this cell is evaluated changes. gpt-oss-120b TP1 /\nTP2 / TP8 already carry the same budget for the same reason.\n\naccuracy_test_threshold and accuracy_baseline are deliberately left at the\nQwen3-235B proxy values: the runs above did not use this entry's own\nextra_args (no fp8 KV cache, no async scheduling, no FULL_AND_PIECEWISE\ncudagraph), so they cannot set a gate for a configuration they did not\nmeasure. _baseline_note now records what was measured and what still is not.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* ci(k3): raise the DSpark DCP8 cell's memory cap to fit 0.29's cudagraph reservation\n\n0.29 subtracts an estimated cudagraph-capture reservation from the KV budget\ninside determine_available_memory(), before the cache is sized. 0.28 sized the\ncache first and charged capture to whatever was left on the card, so this cell\nran at --gpu-memory-utilization 0.75 while actually using ~237 of 288 GiB --\n0.28's own accounting line reported the 12.29 GiB over-commit and started\nanyway.\n\nUnder 0.29 the same config resolves to \"Available KV cache memory: -35.89 GiB\"\nand EngineCore stops at ValueError(\"No available memory for the cache blocks\"),\nso the cell never reaches the accuracy run.\n\nvLLM prints the utilisation that restores the 0.28 cache size, once per rank;\non this cell the eight ranks spread 0.9059-0.9071. Take the maximum, not TP0's\nline: kv_cache_utils.py re-plans every rank from the smallest rank's byte\nbudget, so a value copied from the middle of the spread leaves six ranks short.\n0.91 clears all eight with a little margin and keeps the reservation enabled,\nwhich is the point -- VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 would reach\nthe same cache size by removing the guard that caught the over-commit instead\nof satisfying it.\n\nThe spread tracks capture size and moves with the ATOM patch level, so re-read\nit from the run at hand (\"CUDA graph pool memory: N GiB (actual), M GiB\n(estimated)\") rather than treating 0.91 as a constant. Erring high is the safe\ndirection here: with the reservation on, reaching this cell's physical cap\nwould take utilisation 1.0268, so every value <= 1 fits.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* plugin/vllm: upgrade the ATOM vLLM plugin to 0.31.0\n\nPin v0.31.0 (db9527a46873454610df6dbedf79a36d6bf1a7f6) and carry the three\nsource changes two releases of upstream drift make mandatory.\n\n- 0.31 passes the layer's KVCacheSpec into\n  AttentionBackend.get_supported_kernel_block_sizes() positionally (see\n  vllm/model_executor/layers/attention/attention.py and\n  vllm/v1/attention/backends/composite.py), so every ATOM backend that\n  declared it zero-arg raised TypeError on the selection path.\n- 0.31 deletes CommonAttentionMetadata._num_computed_tokens_cpu, which 0.29\n  had deprecated. The V4 attention-state classifier read it through getattr,\n  so the removal was SILENT: every prefix-prefill batch would have been\n  classified PREFILL_NATIVE. Derive num_computed = seq_len - query_len on the\n  host instead, off the same CPU mirrors _build_dsv4_metadata already prefers.\n- 0.31 drops get_kv_cache_shard_count() from vllm/v1/worker/cp_utils.py\n  (nothing upstream called it any more). Keep the import and fall back to the\n  DCP group's world size, which is what the helper returned.\n\nrequirements/common.txt hard-pins xgrammar == 0.2.7 on 0.31 (0.29 allowed\n>=0.2.1,<1.0.0), so the dockerfile's --no-deps install pins the same version.\ndocker/patches/vllm-torch210-compat.patch applies to v0.31.0 unchanged.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* plugin/vllm: answer 0.31's multi-backend block-size negotiation\n\n0.29 chose the KV page by asking ONE attention backend for\nget_preferred_block_size(). 0.31 negotiates across every backend a model\nuses, in Platform._preferred_block_size_for_backends: it asks each one\nsupports_block_size(16) and, on a no, searches the LCMs of their declared\nkernel sizes. Duck-typed ATOM backends never had supports_block_size, so any\nmodel with two or more of them died before the workers came up:\n\n  AttributeError: type object 'AiterSparseMlaBackendForVllm'\n                  has no attribute 'supports_block_size'\n\nobserved on all four TP ranks of the GLM-5.2-MXFP4-MTP CI cell (main MLA plus\na DSA indexer) on the 0.31 image.\n\nThe default added to _VllmAttentionBackendCompat answers from\nget_preferred_block_size, not from get_supported_kernel_block_sizes. That is\nthe part that matters: the sparse MLA backends declare [1, 64] but prefer 64,\nbecause 64 is what takes the indexer's preshuffled path. Under vLLM's own\nrule -- block_size % supported == 0 against every declared size -- the 1 makes\nthe 16-token default acceptable, the negotiation's first branch returns 16,\nand the preference is dropped with no error and no log line. Keying on the\npreference instead reproduces what 0.29 actually selected.\n\nBackends that already constrain the page themselves (AiterMhaBackendForVllm,\nMiniMaxM3SparseAttentionBackend) keep their own overrides, and\nAtomDeepseekV4ProxyBackend subclasses vLLM's real AttentionBackend, whose base\nrule over its single declared size [128] already agrees with its preference.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* plugin/vllm: let the harmony parser patch forward unknown keywords\n\nvLLM 0.31 added tool_strict_level to ParserManager.get_parser, and both\nOpenAI server call sites (chat_completion/serving.py and responses/serving.py)\npass it unconditionally, for every model, not only harmony ones. ATOM's patch\nreplaced the method with a wrapper that enumerated 0.29's parameter list\nexactly, so the new keyword landed on the wrapper and raised:\n\n  TypeError: get_parser() got an unexpected keyword argument 'tool_strict_level'\n\nThis fired after the model had fully loaded -- the DeepSeek-V4-Flash CI cell\nspent its whole weight load before dying on it -- and it would have taken\nevery other cell with it for the same reason.\n\nThe wrapper only reads is_harmony, so everything else now passes through\n**kwargs and the next parameter upstream adds will not break the patch.\n\nSwept the rest of the plugin for the same shape: 21 wrappers assign a function\nonto a vLLM class or module while enumerating parameters without **kwargs.\nComparing every one of those targets' signatures across v0.29.0 and v0.31.0,\nget_parser is the only one that moved. (vllm/v1/worker/utils.py:bind_kv_cache\nalso gained a parameter, but ATOM overrides the per-layer\nAttentionLayerBase.bind_kv_cache, which is unchanged, and neither calls nor\npatches the module-level helper.)\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* model_ops: name RMSNormGated's gate activation for 0.31's Qwen GDN warmup\n\nvLLM 0.31 builds its Qwen GDN Triton warmup config by reading the bound norm\nmodule: qwen_triton_warmup.py:132 takes norm.norm_before_gate and\nnorm.activation. 0.29 hard-coded activation=\"silu\" and never asked the\nmodule. ATOM substitutes its own RMSNormGated (atom/models/qwen3_next.py:567\nbinds atom.model_ops.layernorm.RMSNormGated), which carries norm_before_gate\nbut had no activation attribute, so compile_or_warm_up_model died on every TP\nrank of the Qwen3.5-397B-A17B-MXFP4 cell:\n\n  File \"vllm/model_executor/warmup/qwen_triton_warmup.py\", line 132\n  AttributeError: 'RMSNormGated' object has no attribute 'activation'\n\n\"silu\" describes this class rather than placating the caller: both forward\npaths apply silu to the gate unconditionally -- out = norm(x) * silu(z) when\nnorm_before_gate, else norm(x * silu(z)) -- and no setting changes it. It is\nalso the value 0.29 assumed, so the warmup compiles the same kernel config it\ncompiled before.\n\nNote the 'aiter' object has no attribute 'free_meta_buffer' lines in the same\nlog are not a second defect: they are 'Exception ignored' destructor failures\non the abnormal-teardown path, after the aiter op registry is gone. The three\ncells that passed in the same round log zero of them; the cell that crashed\nlogs eight.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* style: black the cp_utils fallback's blank lines\n\nPure formatting. The try/except added for vLLM 0.31's removal of\ncp_utils.get_kv_cache_shard_count needed a blank line before it and one\nfewer after the nested def; Pre Checkin runs psf/black@stable over the\nrepo and would have failed on it.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* fix(v4): take num_computed from the first token's position, not a subtraction\n\nReview found that _batch_has_computed_context, added earlier in this PR for\nvLLM 0.31's removal of CommonAttentionMetadata._num_computed_tokens_cpu, was\nwrong in two compounding ways.\n\nFirst, its fallback chain is dead on this pin. It preferred the exact\n_seq_lens_cpu, but 0.29 deprecated and 0.31 removed that field along with the\nrest of the deprecated CPU mirrors, so getattr always returned None and every\ncall silently fell through to seq_lens_cpu_upper_bound.\n\nSecond, the subtraction it then performed is one this very file forbids.\n_build_dsv4_metadata's \"Exact per-seq chunk start\" block already records that\non a speculative-decode (MTP) mixed prefill+verify batch the upper bound\nOVERESTIMATES seq_len, so seq_len - query_len exceeds a verify token's true\nposition -- there it makes prefix_swa_count exceed the window and leaves a\npaged offset uninitialized. The classifier ran the same subtraction and only\ncollapsed it to a boolean.\n\nThe commit that introduced it argued the overestimate was safe because it can\nonly pick PREFILL_PREFIX where PREFILL_NATIVE would also have worked. That was\nreasoning, not evidence, and it is the wrong direction: it routes a batch with\nno committed KV onto the prefix path. The V4-Flash gsm8k cell never mixes a\nshort prefill with verify rows, so the misclassification is untested by the\naccuracy matrix -- which is why the fix comes with a test rather than a rerun.\n\nnum_computed is, by definition, the global position of a sequence's first token\nthis forward. Read it from positions, which is exact and is what\n_build_dsv4_metadata already uses for chunk_start. Cudagraph-padded requests\ncontribute no tokens and are dropped before indexing; with no positions at all\nthe helper reports no committed context, matching the builder's own arange\nsubstitute.\n\ntests/test_v4_computed_context_contract.py covers it CPU-only, in tests/ rather\nthan tests/plugin/ so CI's unit-test job can run it (that job lacks vLLM and\npasses --ignore=tests/plugin). Following test_vllm_mla_bind_guard_contract.py,\nthe function is lifted from the source and evaluated rather than imported. The\noverstating-bound case carries a negative control asserting the rejected\nimplementation really would answer True on that input, so the test cannot pass\nvacuously.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* refactor(m3): move the packed-plane stride to the cache it describes\n\nBLOCK_PAGE_STRIDE was defined in atom/model_ops/minimax_m3/sparse_attn.py,\nshared code, although nothing outside atom/plugin/vllm/ ever reads it. Its\ncomment there named a vLLM release and pointed at a plugin class by name\n(MiniMaxM3SparseAttention._page16_shuffle_cache_for_sparse_kernel), so the\nshared kernel layer was documenting itself in terms of one caller's cache.\n\nThe constant now lives beside that cache, in\natom/plugin/vllm/attention/minimax_m3_attnetion.py, with the explanation of why\nthe planes overlap -- which is a statement about the vLLM page view, not about\nthe kernels. The kernels keep block_page_stride as a parameter and the shared\ndocstrings describe its value domain without naming a caller: it defaults to\nPAGES_PER_SPARSE_BLOCK, correct for a cache whose blocks are back to back, and\na caller packing N planes into one block passes N * PAGES_PER_SPARSE_BLOCK.\n\nNo behaviour change. The six entry points keep PAGES_PER_SPARSE_BLOCK as their\ndefault, ATOM's native engine (atom/model_ops/attention_mha.py) and the sglang\nplugin still never mention block_page_stride, and the four vLLM call sites pass\nthe same 16 they passed before.\n\nAlso documents, rather than removes, the duplicated PAGES_PER_SPARSE_BLOCK in\nindex_topk.py: sparse_attn imports index_topk (build_n_valid_column_per_row),\nso importing the constant back would close a cycle. That is why it is a literal\nthere, which the previous \"must match\" comment did not say.\n\ntests/test_minimax_m3_page_geometry.py turns the comments into assertions. It\npins the two definitions equal and pins the derived one to\nSPARSE_BLOCK_SIZE // ASM_PAGE_SIZE, so the literal cannot win by both drifting;\nit pins every entry point's default to the back-to-back value, which is the\nwhole of the native and sglang contract since neither passes the argument; and\nit pins the packed stride to twice that, in the plugin, asserting the shared\nfile no longer names it.\n\nLike test_vllm_mla_bind_guard_contract.py it reads the sources with ast instead\nof importing the modules: they import triton, which CI's non-GPU unit job does\nnot have, and a test that skips there would give no protection in the one job\nwhere this regression would otherwise land unnoticed.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* docs(weight_names): say who calls get_rename_mapper, and pin it\n\nReview asked \"no user?\" on WeightsMapper.get_rename_mapper. The observation is\ncorrect and the answer was not visible from inside the repo: a grep finds no\nATOM caller at all, only the method itself and tests/test_weight_name_rewrite.py.\n\nIt is not dead code. vLLM duck-types this method on whatever a model class\npublishes as `hf_to_vllm_mapper`, and ATOM's vLLM plugin models publish their\nown WeightsMapper under that name (atom/plugin/vllm/models/qwen3_5.py:139 and\n:340, `hf_to_vllm_mapper = hf_to_atom_mapper`). Three vLLM 0.31 call sites then\nland here: model_loader/utils.py:332 and models/interfaces.py:1249, both\n`quant_config.apply_vllm_mapper(hf_to_vllm_mapper.get_rename_mapper())`, and\nlora/worker_manager.py:137 for LoRA name parsing. The rename from\nget_unstacked_mapper followed vLLM's own rename, so the name is part of that\nexternal contract rather than ours to pick.\n\nThe docstring now says this, which turns it into a pointer that can rot, so the\nATOM half of the contract is pinned in the test file: some class in\natom/plugin/vllm/models/qwen3_5.py must publish hf_to_vllm_mapper, and each\npublication must alias a WeightsMapper attribute rather than a bare dict --\nvLLM calls .get_rename_mapper() on the published object, and a dict there would\nraise at load time. The vLLM half cannot be pinned from CI's non-GPU unit job,\nwhich has no vLLM, so the check reads the source with ast rather than importing.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* fix(m3): bind block_page_stride at the two indexer-CP call sites it missed\n\nReview found two callers left mis-bound when block_page_stride was added.\nBoth are on the opt-in M3 indexer context-parallel path, which\ntests/model_ops/test_indexer_cp_parity.py covers but which needs a GPU, so CI\nnever saw either.\n\n- indexer_candidate_exchange.py passed eleven positional arguments to\n  _emit_sparse_block_table_row, which now takes twelve. The new parameter was\n  inserted between pages_per_block and NUM_KV_HEADS, so NUM_KV_HEADS bound to\n  block_page_stride, BLOCK_SIZE_T bound to NUM_KV_HEADS, and the last constexpr\n  was missing.\n- indexer_context_parallel.py called _launch_select with sixteen arguments\n  while block_page_stride is a required seventeenth, so select_global_blocks\n  raised TypeError on its first call.\n\nBoth paths keep their blocks back to back, so both now pass\nPAGES_PER_SPARSE_BLOCK -- the kernels' own default, i.e. no behaviour change\nonce they bind at all.\n\nPassed by KEYWORD, at every call site including the two already-correct ones\ninside index_topk.py. pages_per_block, block_page_stride, NUM_KV_HEADS and\nBLOCK_SIZE_T sit in a row, so a positional call that is one argument short does\nnot raise: the rest shift up and bind silently, and on this helper they are all\ntl.constexpr, so the result is a wrong stride and head count rather than a type\nerror. Naming the stride makes that shift inexpressible.\n\ntests/test_minimax_m3_stride_call_sites.py checks argument binding, which needs\nno GPU: it builds a Signature from the source and binds every call site found\nin atom/model_ops/minimax_m3/, so this class of mistake is caught in the\nnon-GPU job where it escaped. It also asserts the stride is named rather than\npositional at every site, which is what makes the silent-shift case impossible.\n\nThis is the sweep I claimed to have done and had not: the earlier pass covered\nwrappers that enumerate a vLLM function's parameters, not existing callers of\nan ATOM function I had added a parameter to.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n* docs(vllm): record where model runner V2 diverges from two V1-only hooks\n\nReview established that vLLM 0.31 makes model runner V2 the ROCm default for\nevery architecture outside ROCM_DEFAULT_MRV1_ARCHITECTURES\n(DeepseekV32ForCausalLM, DeepseekV4ForCausalLM, GlmMoeDsaForCausalLM), and that\ntwo plugin hooks were written against V1 only. Both verified here; neither is\nblind-fixed, and the reasons differ.\n\n1. cudagraph_memory_profiler_patch wraps\n   vllm.v1.worker.gpu_model_runner.GPUModelRunner.profile_cudagraph_memory.\n   V2's runner (vllm/v1/worker/gpu/model_runner.py) is a separate class with\n   its own profile_cudagraph_memory, not a subclass, so the patch is a silent\n   no-op there. Confirmed against this PR's own accuracy logs: the MiniMax-M3,\n   Kimi-K3 and Qwen3.5 cells show V2, the DeepSeek-V4-Flash and GLM-5.2 cells\n   do not -- exactly the ROCM_DEFAULT_MRV1_ARCHITECTURES split.\n\n   Not extended to V2, because all three V2 cells pass while doing the\n   temporary capture the patch exists to avoid, and `wrapped` returns 0:\n   extending it also removes the cudagraph reservation from vLLM's KV budget,\n   and the K3 cell's --gpu-memory-utilization 0.91 was derived with that\n   reservation in place. That is a measured round, not a docstring. Until then\n   the patch logs the gap at apply time instead of leaving it silent, which is\n   the part that was actually wrong: a monkeypatch landing on a class nobody\n   instantiates raises nothing and changes nothing.\n\n2. model_wrapper binds get_mtp_target_hidden_states to the INSTANCE, while V2\n   decides whether to widen the drafter's hidden buffer by hc_mult from the\n   CLASS, before the target exists (_target_feeds_hc_residual does\n   hasattr(get_model_cls(...), ...)). The class test is False, the buffer is\n   sized for `hidden`, and the V2 runner then finds the method on the instance\n   and feeds it the (T, hc_mult * hidden) pre-hc residual.\n\n   Latent today: DeepSeek-V4 is in ROCM_DEFAULT_MRV1_ARCHITECTURES and runs V1\n   on ROCm. It would fire under VLLM_USE_V2_MODEL_RUNNER=1. Making the two\n   agree means exposing the method on the registered class for the V4\n   architectures only -- the binding condition is per-instance, and a wider\n   exposure is precisely the profile_run crash the existing comment opens with.\n   No CI cell runs V4 under V2, so a fix would ship unmeasured; the divergence\n   is written down at the binding site instead.\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Claude Opus 5 <noreply@anthropic.com>",
          "timestamp": "2026-10-09T15:01:31Z",
          "url": "https://github.com/ROCm/ATOM/commit/f502a786a1360aa3f20f5d1a2371e03b37b4171e"
        },
        "date": 1791568794923,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37958241540 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610081455 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.9014,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/37958241540 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610081455 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1835 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "srinivamd",
            "username": "srinivamd",
            "email": "52507740+srinivamd@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1948adf4f131f6f8b45ea63c6f45bee5bf1320",
          "message": "fix: escape literal % as %% in argparse help strings for Python 3.14 (#2524)\n\nPython 3.14 validates argparse help strings at add_argument() time\nby calling formatter._expand_help(action), which interprets % as\nformat specifiers. Unescaped 47%, 2.8%, 85.2% in\n--state-checkpoint-demand help cause TypeError/ValueError.\n\n%% is backward-compatible with Python 3.12 (argparse has always\nsupported %% as escaped %).\n\nFixes #2523",
          "timestamp": "2026-10-10T15:37:54Z",
          "url": "https://github.com/ROCm/ATOM/commit/4a1948adf4f131f6f8b45ea63c6f45bee5bf1320"
        },
        "date": 1791651111447,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38067143991 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610101503 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9416 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38067143991 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610101503 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.8,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38067143991 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610101503 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.97,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8893,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38067143991 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610101503 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1501 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "wanzhenchn",
            "username": "wanzhenchn",
            "email": "wanzhenchn@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "2479251d31f4c745b43d64213cd2657f60fa7856",
          "message": "ci(atomesh): Add aggregated-service CI, AgentX runtime fixes and Kimi-K3 2P1D/agg cells (#2528)\n\n* feat(ci-mesh) support aggregated service CI with pd pipeline\n\n* feat(ci-mesh) add kimi-k3 2p1d cases\n\n* fix(ci-mesh) let Slurm pick idle nodes on atomesh-cicd\n\n* fix(ci-mesh): K3 AgentX cells — FP8 prefill attention and capture from bs=1 (#2417)\n\n* fix(ci-mesh): align Kimi-K3 AgentX cells with the recipe (#2382)\n\nSync the K3 P/D nightly cells with recipes/Agentic-Kimi-K3.md as of\nd8cdd4e2:\n\n- ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=1 on every band\n- PrefillDelayer (ATOM_PREFILL_DECODE_INTERVAL=4,\n  ATOM_PREFILL_DELAYER_MAX_QUEUE_MS=5000) from CONC 16 up\n- `cudagraph: auto` captures the dense range from bs=1 instead of 2\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* fix(ci-mesh): drop PrefillDelayer env from K3 P/D cells\n\nIts benefit was measured on the aggregated recipe server; on the P/D\nsplit the decode instance never installs it and the prefill instance\nhas no decode batch to protect, so keep the cells unchanged there.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: ganyi <ygan@amd.com>\nCo-authored-by: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* feat(ci-mesh): capture torch profiler traces inside the AgentX profiling phase\n\n* feat(ci-mesh): choose the image's ATOM or the mounted checkout per dispatch\n\n* ci(atomesh): add P90 Interactivity to benchmark summary\n\n- Rename the agentic column to \"P90 E2E Normalized Interactivity\" (1/p90(ITL + TTFT/OSL)).\n- Add a \"P90 Interactivity\" column (1/p90(ITL)) from interactivity_p90_itl; \"--\" for fixed ISL/OSL rows.\n- Dashboard: parse old and new headers, read the new column, and use both names in axis, popup and table labels.\n\n* ci(atomesh): compute agentic throughput the InferenceX way\n- Compute input/output/total tok/s as the summed ISL/OSL of the successful\n  profiling records over the span from the first request start to the last\n  request end, as InferenceX's compute_throughput_stats does. AIPerf's\n  time-sliced *_token_throughput reads lower on agentic runs\n\n* ci(atomesh): enable PrefillDelayer on Kimi-K3 agg C72 to match InferenceX\n\n* ci(atomesh): reuse the image's AOT FlyDSL kernels instead of JIT-compiling at runtime\n\n* ci(atomesh): link the image's prebuilt aiter modules into the per-worker AITER_JIT_DIR\n\nWith AITER_JIT_DIR set, aiter imports modules only from that dir, so the\nempty per-worker dir made every worker JIT-rebuild modules the image already\nships (e.g. a 300 s stall at the first CUDA-graph capture), and any module\nfirst needed mid-benchmark stalled the engine. Unsetting the override is not\nan option: for a non-root uid aiter then copies the whole 7.3 GB jit dir into\nHOME and fails on the root-only FlyDSL cache files. Symlink the image's .so\nfiles into the writable dir instead; modules it lacks still build there.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci(atomesh): rework the Kimi-K3 cases and sync their list\n\nAdd a 1P1D C88 cell (max_num_seqs 176, 192 GiB CPU tier, as from C56 up).\nDrop the 1P1D C40 and 2P1D C64 cells; the 2P1D anchor moves to C72, so\nC72/C128/C256 resolve unchanged.\n\nThe case_names help also listed K3 C12, C14 and C80, which no suite\ndefines, and omitted the agg C72 cell. ATOM_WARMUP_GEMM_M_BUCKETS on that\ncell has no reader on main.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: gbyu-amd <Guanbao.Yu@amd.com>\nCo-authored-by: ganyi <ygan@amd.com>\nCo-authored-by: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-10-11T10:55:44Z",
          "url": "https://github.com/ROCm/ATOM/commit/2479251d31f4c745b43d64213cd2657f60fa7856"
        },
        "date": 1791737642093,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38154964906 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610111450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38154964906 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610111450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.08,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38154964906 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610111450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8961,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38154964906 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610111450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1736 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Chao",
            "username": "i-chaochen",
            "email": "cchen104@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "a0527c9dbfb801e22cd29882454df6f6d21cdd91",
          "message": "[Lumen-RL] Generic collective_rpc across all DP and TP ranks, with capability discovery (#2297)\n\n* feat(rollout): generic collective_rpc across all DP and TP ranks\n\nThere was no way to invoke an arbitrary ModelRunner method on every rank.\n`call_func` broadcasts to all TP ranks but returns only rank 0's value, and\n`_UTILITY_HANDLERS` is a closed registry, so a consumer outside the engine\ncould not reach a worker method at all.\n\nThe generic path:\n\n- `RpcPayload`/`RpcResult` in a new `collective_rpc` module, kept free of\n  heavy imports so the dispatch and negotiation layers stay importable\n  without an AITER build -- which is also how the non-GPU runner sees them.\n- `AsyncIOProc` recognises a lone `RpcPayload` and answers on every path. A\n  missing method, a raising target and an unpicklable return each used to\n  strand the caller in an untimed queue get; all three now come back as an\n  `RpcResult` carrying `error`.\n- A reply channel per rank, so \"every rank finished\" is observable instead\n  of inferred from rank 0.\n- `AsyncIOProcManager.collective_rpc` collects one reply per rank against a\n  deadline, probing liveness so a dead rank is named promptly rather than at\n  the timeout.\n- `CoreManager.collective_rpc` fans out across DP engines and correlates\n  replies by request id. `broadcast_utility_command_sync` matches by queue\n  position, so two overlapping callers take each other's replies; every\n  other utility command keeps that legacy path untouched.\n- `AsyncLLMEngine.collective_rpc`, mirroring vLLM's signature.\n\nAlso fixes three pre-existing hangs of one shape -- a command that produced\nno `UTILITY_RESPONSE` left `broadcast_utility_command_sync` blocked for its\nfull 300s and then reported a timeout naming the command but not the cause.\nAn unrecognised command was logged and dropped; `update_weights` never\nanswered; `abort_request` never answered, including on its early returns.\n\nCapability discovery rides the same path: a worker reports its protocol\nversion, position, methods and features, and the engine intersects features\nacross ranks. Intersection rather than union is load-bearing, because a\nfeature present on only some ranks cannot be driven by a collective -- the\nranks that had it would block in one collective while the rest went\nelsewhere, deadlocking the group with no error.\n\nMethods are advertised from a fixed list rather than a dir() sweep, so a\nrefactor is not a capability change and private helpers are not offered.\n\n75 new CPU-only tests. Full suite 5637 -> 5712 passed, with failures, skips\nand errors unchanged.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): answer every sync caller, and never a fire-and-forget one\n\nReview follow-ups on the generic collective_rpc.\n\nA DP engine that is missing or fails now contributes one failed RpcResult\nper TP rank rather than a single tp_rank=-1 placeholder. The result list is\nalways DP x TP long, so a position still identifies a rank.\n\nabort_request is fire-and-forget again. Making it always answer left\nreplies nobody reads on CoreManager's shared response queue, and\nbroadcast_utility_command_sync, which matches replies by position, takes\nthem as its own. The sync path now refuses fire-and-forget commands up\nfront instead, so waiting on one fails at once rather than after 300s.\n\nA utility handler that raises now sends an error reply before the\nexception propagates, and broadcast_utility_command_sync raises with that\ncause. update_weights answered only on success, so a rejected tensor left\nthe caller waiting out its timeout for an engine that was already gone.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): keep collective_rpc clear of main's block-table codec\n\nmain now ships a forward's block tables as appends to rows each worker\ncaches (#2383). Every message a worker dequeues passes that decoder, and a\ngeneric call comes through it untouched. The one way to break it is\ncollective_rpc(\"forward\", ...): that goes around the encoder, which has to\nsee every forward, while each worker's decoder still resets its rows and\nfails the next scheduled forward on a missing prefix. collective_rpc now\nrefuses that name.\n\nThe per-engine rank count is read with defaults, since main's new\ndistributed-store tests build CoreManager from a bare stand-in config.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): refuse collective_rpc when engines are not DP ranks\n\nReplies are reported per DP rank, DP-major then TP. Under pipeline\nparallelism CoreManager runs one engine per stage instead, each holding a\nslice of the layers, so every stage came back labelled as another DP rank\nwith nothing to say which stage a result was from. DisaggCoreManager's two\nengines, the prefill and decode halves of one replica, were mislabelled the\nsame way.\n\nNeither has a caller today -- RDMA weight sync and capability discovery\nboth assume a DP x TP grid -- so the call is refused up front with the\nreason, rather than extended with a pipeline rank that nothing would read.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): refuse a non-string collective_rpc method name\n\nA truthy but non-string method passed the handler's check and reached\ngetattr on every TP worker. getattr's default covers AttributeError only,\nso the TypeError escaped _run_generic_rpc and ended the worker's loop: one\nmalformed call cost the engine its workers.\n\nThe handler now requires a string before it broadcasts, and the worker's\nlookup sits inside error handling of its own, so a name that cannot be\nresolved comes back as an RpcResult error either way.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): release a barrier call's survivors when a rank dies\n\nWith barrier=True every rank waits for all the others before answering.\nOne that died never arrives, so the survivors sat in Barrier.wait() with\nno timeout and never replied. The manager waited on them one rank at a\ntime until the deadline and then reported timeouts -- for the dead rank\ntoo, whose turn came after the budget was spent and so never reached the\nliveness check.\n\nWhile waiting on a barrier call, the manager now breaks the barrier as\nsoon as any rank is found dead, and each survivor answers with that\ninstead of waiting. A dead rank is named even once the deadline has\npassed. A rank that is only slow is left to the deadline: it can still\narrive, and a broken barrier stays broken for every later call.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): claim FP8 weight updates only for FP8 weights\n\nThe feature was advertised whenever _is_fp8_param existed, and every\nRLHFModelRunner inherits that from WeightUpdaterMixin, so BF16 runners\nclaimed FP8 weight updates too. It is now derived from the loaded\nparameters through the same helper, so the report agrees with what a\nweight update would actually do.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* style(rollout): mark abort_request's broad except as deliberate\n\nPre-existing code, but the collective_rpc change sits right below it, so\nreviewdog's diff-context filter reports it on this PR and fails the ruff\ncheck. The catch is intended: abort_request runs from client-disconnect\nhandlers, which must not raise.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): release the barrier before giving up on any call\n\nThe dead-rank check ran only on a poll that was about to keep waiting,\nso the deadline and died branches returned first. A rank found dead on\nthe last poll -- or one whose turn came after the budget was spent --\nleft the others waiting at the barrier after the call had already given\nup on them, and every later call to them hung.\n\nThe check now comes first in the empty-poll branch, ahead of both\nreturns, and runs on every call rather than only barrier ones: a barrier\ncall that timed out on a slow rank leaves the rest waiting, and if that\nrank dies afterwards, only a later call is there to notice. It is still\na no-op until some rank has actually died.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): never route a collective_rpc reply on an unusable id\n\nThe handler checked the request id only for truthiness, so an unhashable\none -- a list, say -- was broadcast, echoed back by every worker, and then\nraised inside RpcResponseRouter.route() on the manager's output thread.\nNothing catches it there, so the thread ended and that engine's outputs\nwent unread from then on. The handler's own error reply echoed the same\nid, so refusing it there alone was not enough; and an id-less\ncollective_rpc reply fell through to the shared queue, where the next\nsynchronous caller would have taken it as its own.\n\nThe handler now requires a non-empty string id before it broadcasts, and\nthe manager drops any collective_rpc reply without one instead of routing\nor queueing it.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): reserve the names the engine's own protocol owns\n\ncollective_rpc refused forward but not exit, so a caller could run\nModelRunner.exit() on every TP worker -- tearing down its NCCL groups, KV\nconnector and CUDA graphs -- after which busy_loop's own \"exit\" check\nended each worker's loop, behind a reply that read as success. The same\npath also reached async_proc_aggregation, which drains the KV connector's\nfinished transfers into a reply the KV aggregator never sees, so the\nrequests waiting on them would stall.\n\nThese are now one reserved set, built from the worker loop's own KV names\nso a new one cannot be missed, and refused before anything is enqueued.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): serialize TP collective_rpc calls; advertise the RDMA lifecycle\n\nThe TP-level collective_rpc said request ids let several calls be\noutstanding, but every caller reads the same per-rank reply queues, so two\nconcurrent calls took each other's replies, dropped them as stale and\ntimed out. Its one caller is the engine busy loop, one call at a time, so\ncalls are now serialized under a lock, and the docstring says what the id\nis actually for: recognising a late reply from a call that already gave\nup.\n\nCapability discovery reported rdma_weight_receive with none of the methods\nthat drive it. The advertised list now names the RDMA lifecycle and the\nweight-update status an orchestrator reads, each still listed only where\nthe runner has it.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* test(rollout): pin that a queued reply outlives another rank's timeout\n\nReplies are collected rank by rank against one deadline, so a silent rank\ncan spend the whole budget before the next rank's turn. That rank's reply\nis not lost meanwhile: each rank has its own queue, its output thread\nfills it as replies land, and a poll with no time left still takes what\nis already there. Pinned, so a change that returns at the deadline before\nlooking cannot report a rank that answered as one that timed out.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): answer a direct weight update for every TP rank\n\nupdate_weights, update_weights_shm and update_weights_ipc ran through\ncall_func(..., wait_out=True), which returns rank 0's result alone: a rank\nthat rejected a tensor while rank 0 succeeded reported success, and the\ncaller went on with a partly updated model -- when that rank's raise had\nnot ended its worker loop outright. All three now go through the generic\ncollective_rpc path, where every rank answers on its own channel and a\nfailure is caught where it happens; the reply is rank 0's count only if\nevery rank succeeded, and otherwise names each rank that failed.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* test(shutdown): give the runner manager fake the RPC reply threads its exit joins\n\nAsyncIOProcManager.exit also joins the per-rank collective_rpc reply threads,\nso a manager built without __init__ needs the list it walks.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): stay asleep after a failed sync; keep the SHM/IPC barrier; refuse disagreeing ranks\n\n- A failed weight update is answered now rather than fatal, so process_queue\n  went on to wake the engine after a failed last bucket and scheduled onto\n  weights that were part old and part new. It wakes only on a last bucket\n  applied on every rank.\n- The SHM and IPC updates keep the worker barrier _BARRIER_FUNCS gave them on\n  the call_func path.\n- Every rank is sent the same tensors, so ranks that updated different numbers\n  of parameters are an error rather than rank 0's count.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): refuse a timeout no deadline comes from; name a dead rank across teardown\n\n- A NaN timeout built a deadline nothing ever reaches, so both managers'\n  collective_rpc waited forever on a silent rank, and infinity did the same.\n  Both now refuse a timeout that is not a finite number of seconds, before\n  anything is sent; the utility handler answers that as an error.\n- A worker's death makes the monitor run exit(), which emptied self.procs and\n  closed every process while a call was still waiting. The dead rank could no\n  longer be found, so it and every rank left were reported as timeouts at the\n  deadline, or is_alive() raised on a closed process. The monitor now records\n  the dead rank and its exit code before tearing down, each call keeps its own\n  copy of the processes, a closed process counts as dead, and once teardown has\n  begun the ranks still owed a reply are reported as shut down at once.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* refactor(rollout): build a failed RPC reply in one place\n\nThe worker's generic call path spelled out RpcResult(payload.request_id,\nself.rank, error=...) five times; _failure() now builds this rank's failed\nreply. The manager's reply wait picks an error string on every path and\nconstructs the failed RpcResult once. No change in behaviour.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): make surviving weight workers transactional; correlate every utility reply\n\nThe generic RPC deliberately keeps a worker alive when its method raises. Make\nall the state around that choice survive safely too:\n\n- a failed direct, SHM or IPC bucket drops IPC, packed-weight and expert-relayout\n  scratch on every TP rank, not only the one that raised; EngineCore marks the\n  weights inconsistent and schedules nothing (across DP too) until a complete\n  sync succeeds; wake_up cannot clear that fence\n- every synchronous utility command carries a request id, every answer is\n  stamped with it, and CoreManager routes it to that caller; unasked-for and\n  late replies are dropped rather than becoming the next caller's answer\n- engines get a shorter inner deadline, leaving time for their per-rank\n  diagnosis to reach the caller\n- worker methods whose utility handlers own EngineCore state are refused by\n  collective_rpc and omitted from capability discovery\n- malformed payloads answer rather than ending EngineCore; unreadable worker\n  replies fail one call without ending its socket thread; a broken TP barrier\n  requires a runner restart rather than unsafe reuse/reset\n- report PP from Config and report PCP explicitly; remove not-yet-defined RDMA\n  methods from the base PR's capability list\n- document the request-id-correlated per-worker RPC architecture and clarify\n  that ATOM's API is synchronous and RpcResult-valued, unlike vLLM's coroutine\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): preserve legacy barriers; clean failed syncs across DP\n\n- Restore the name-based SHM/IPC barrier for legacy call_func users while the\n  generic path keeps its explicit payload flag.\n- Split the TP transport into a public collective_rpc that refuses methods\n  owned by EngineUtilityHandler and an internal utility_rpc that lets those\n  handlers fan their normal calls out to every rank.\n- When any DP engine fails or times out in a weight update, broadcast cleanup\n  to every engine, so locally successful engines cannot carry IPC mappings,\n  packed shards, or expert-relayout scratch into the next sync.\n- Keep the RDMA lifecycle as optional capability candidates: #2297 advertises\n  none because it defines none, while a runner with the #2298 mixin advertises\n  both the actual methods and rdma_weight_receive.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): finish weight sync only after every DP engine succeeds\n\nEvery engine now fences itself before applying any direct, SHM, or IPC bucket.\nA locally successful final bucket stays fenced: CoreManager sends a separate\nfinish command only after every DP engine reports success. If any engine fails,\ntimes out, or the finish phase fails, cleanup is broadcast to every engine; the\ncleanup command both drops per-worker scratch and fences the EngineCore. A\nlater globally successful complete sync is the only transition that clears it.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): make the weight-sync fence owned, bounded, and diagnosable\n\n- Separate memory offload from the serving fence. A refused resume now returns\n  an error, and get_weight_sync_status reports whether a sync is fenced, active,\n  or failed.\n- Built-in SHM/IPC senders abort in finally after any non-final bucket, while\n  asynchronous weight-update sends are refused because they have no owner to\n  finish or abort them.\n- Preserve expert-relayout recovery entries across abort; discard only IPC and\n  packed-shard scratch.\n- Send absolute engine deadlines, bound local cleanup to one second, and give\n  the global finish phase its own 30-second budget.\n- Reject private worker methods, preserve request IDs outside pickled reply\n  bodies, serialize RPC results once, and document the cross-DP restriction.\n- Report TP x PCP workers per engine explicitly; leave RDMA capability wiring\n  to the stacked receiver PR where its transaction can join the fence protocol.\n- Run release, resume and KV clear over the all-rank utility transport so a\n  nonzero TP rank's failure is visible.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* refactor(rollout): remove dead legacy barrier and share sync command names\n\nAll SHM/IPC updates now carry RpcPayload.barrier through utility_rpc, so remove\nthe unreachable call_func name-based barrier path. Put the finish/discard sync\ncommand names beside the RPC protocol constants and use them everywhere rather\nthan repeating string literals.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* style(rollout): satisfy current Ruff import and annotation rules\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): serialize weight-sync sessions and fence partial release\n\nHold a reentrant CoreManager lock across every bucket plus the finish/abort\nphase of a built-in SHM or IPC update. Individual raw synchronous update calls\nalso take the same lock, so concurrent sessions cannot order their buckets or\nstate transitions differently across DP engines.\n\nIf releasing weights succeeds on only some TP ranks, conservatively mark the\nEngineCore offloaded and stop scheduling. A later successful all-rank resume\nrestores service; the original caller still receives the per-rank failure.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): keep weight broadcasts behind the session owner\n\nReplace the caller-controlled request-id exception with an identity-only\nCoreManager dispatch token. Public broadcast_utility_command now rejects every\nweight update, including one carrying a forged request id; only the synchronous\nowner path supplies the private token after taking the session lock.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): let only a sync's owner finish or abort it\n\nFINISH and DISCARD join the weight updates as session-owned commands.\nbroadcast_utility_command and send_utility_command refuse all of them\nwithout the private dispatch token; broadcast_utility_command_sync sends\nFINISH only after every DP engine applied the complete update, and accepts\nDISCARD only from inside the owning weight_sync_session(). FINISH now names\nthat update's request id, and EngineCore commits it only if this engine\napplied that complete update itself, so a FINISH from any other route\nleaves the fence up.\n\nA weight update whose send fails partway (a later control socket closed\nafter earlier ranks accepted it) now discards before re-raising, instead of\nleaving the engines that took it fenced with the sync's scratch. Every\ncleanup site shares one discard that tries each rank and never raises, so\none unreachable engine cannot keep its peers from the abort.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): give the weight-sync lock no public bypass\n\nbroadcast_utility_command_sync took a `_weight_sync_locked` parameter that\ntold it the caller already held the session lock. Any caller could pass it\nand run an update, with its FINISH, between another session's buckets.\n\nThe flag is gone. A weight update always takes the lock, which is\nre-entrant, so the weight_sync_session() a bucket belongs to just takes it\nagain. The round trip moves into a private _broadcast_and_wait, which also\nsends the internal FINISH, so the public method no longer takes a dispatch\ntoken either and refuses FINISH from every caller.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): recover from a failed sync; give every sync an identity\n\nA failed sync could not be recovered without a restart. The fence refused\nresume_memory(tags=[\"weights\"]), but after sleep(level=2) only that resume\nre-allocates a released parameter, so no later sync had storage to write\ninto. Weights now resume while fenced; the fence, not residency, keeps\nserving off until a complete sync commits.\n\nNothing marked where a sync began, so after a failed and discarded bucket a\nlast bucket that succeeded still committed, serving a model without the\nfailed bucket's weights. Every weight update now carries its sync's id:\n\n- CoreManager gives a weight_sync_session() one sync id until that sync\n  finishes, closes it on any failure so none of the rest of a failed sync\n  can be sent, and gives each update outside a session an id of its own.\n- EngineCore starts a sync on a new id, first clearing the scratch of one\n  abandoned between buckets, refuses later updates of a failed or discarded\n  sync, and commits a FINISH only for its current, unfailed sync.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): clear the pending-utility flag before draining, not after\n\nThe input thread enqueues a command and then sets _has_pending_utility.\nprocess_queue cleared the flag only after its get found the queue empty, so\na command arriving between that get and the clear lost its flag and waited\nfor the next command. A stranded FINISH left a sync that had succeeded\neverywhere fenced until CoreManager's timeout discarded it. The flag is now\ncleared first; a command arriving during the drain is either taken by it or\nsets the flag again for the next pass.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): send no worker RPC whose deadline has already passed\n\nWith its budget spent -- a command that waited out its deadline in the\nEngineCore queue arrives with none left -- _collective_rpc still enqueued\nthe call. Every rank ran it while the reply wait gave up at once and the\nlate replies were dropped, so the caller was told the call failed when it\nhad taken effect: a resume_memory restored the weights while the engine kept\nthem marked offloaded, and a retry ran a non-idempotent call twice. Such a\ncall is now answered on every rank without being sent.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): carry only plain data in RPC replies; survive an undecodable one\n\ncollective_rpc returned whatever the worker method returned, and that reply\nis unpickled in EngineCore and again in the API server. A class only the\nworker imports raised in CoreManager's output thread, which had no guard and\nended, hanging every request on that DP rank. A CUDA tensor was rebuilt on\nits device in both processes, creating a HIP context in each.\n\nThe worker now replies with an error for any return that is not builtin data\n(None, bool, int, float, str and bytes, in lists, tuples and dicts; exact\ntypes, since a subclass needs its own import too). The output thread logs and\ndrops a message it cannot decode instead of ending.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(rollout): open collective_rpc to an allowlist, not everything off a blocklist\n\nThe public collective_rpc refused protocol names, utility-managed methods and\nunderscore names, and ran anything else on the runner: start_profiler,\ndummy_execution, capture_cudagraph, allocate_kv_cache, even the model\nattribute. Each has engine state around it that the direct call bypasses,\nand under DP a dummy forward on one engine waits on peers that never join it.\n\nIt now runs only COLLECTIVE_RPC_METHODS -- configure_hidden_states and\nget_worker_capabilities -- which is also the list a capability report\nadvertises, so what is offered and what is callable cannot drift apart. The\nutility handler's own transport still refuses only the wire protocol.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: Chen <cchen104@crsuse2-slog-007.us-east2-a.compute.internal>\nCo-authored-by: Cursor <cursoragent@cursor.com>\nCo-authored-by: Chen <cchen104@crsuse2-slog-006.us-east2-a.compute.internal>",
          "timestamp": "2026-10-12T15:07:45Z",
          "url": "https://github.com/ROCm/ATOM/commit/a0527c9dbfb801e22cd29882454df6f6d21cdd91"
        },
        "date": 1791828634845,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9538,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38276632862 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610121516 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38276632862 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610121516 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.07,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38276632862 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610121516 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8931,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38276632862 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610121516 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1903 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "ZhangLirong",
            "username": "ZhangLirong-amd",
            "email": "lirzhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "661ef7661eef0d804d2b52d81ed41d80aeaf9fdb",
          "message": "fix(v4): FP4 decode bounds drop the DP-padded empty tail (#2556)\n\n#2543 publishes fixed-capacity FP4 row-group boundaries per token\nbucket and raised when cu_seqlens_q had more sequences than the bucket\nhas rows. Under DP attention that is a normal step: while a peer is\nprefilling, running_bs stays the group's batch but running_tokens is\nthis rank's own (ForwardMode.running_tokens is not unified), so an idle\nrank's one-row dummy decode carries running_bs+1 boundaries against a\none-row bucket. V4-Pro DEP accuracy failed on the first gsm8k requests\nwith 'FP4 sequence boundaries exceed the decode bucket' and the group\nhung.\n\nThose trailing sequences are padding published empty, and every\nnonempty sequence holds a row, so they fit the bucket: drop the empty\ntail. A nonempty sequence at or past the capacity still raises.\n\nTests: an idle rank's dummy against a 16-request peer and a decoding\nrank with fewer rows than the group's batch (both fail on main), plus\nthe rejection case.\n\nCo-authored-by: ZhangLirong <219599949+ZhangLirong-amd@users.noreply.github.com>",
          "timestamp": "2026-10-13T14:30:56Z",
          "url": "https://github.com/ROCm/ATOM/commit/661ef7661eef0d804d2b52d81ed41d80aeaf9fdb"
        },
        "date": 1791917173698,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9507,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38429714525 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610131505 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9454 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.956,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38429714525 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610131505 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.956 | fewshot: 3 | Model: deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.66,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38429714525 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610131505 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.956 | fewshot: 3 | Model: deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.97,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8992,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38429714525 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610131505 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1842 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "amd-ruitang3",
            "username": "amd-ruitang3",
            "email": "145657428+amd-ruitang3@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "6e9b3e1c5b50b9e6a3b2f8bcf651a9b0229d3ac0",
          "message": "feat(openai): accept an OpenAI-spec token-array `prompt` on /v1/completions (#2578)\n\nThe OpenAI completions API lets `prompt` be a string, an array of strings,\nan array of token ids, or an array of token arrays. We only accepted a\nstring, so any client sending the token-array form was rejected by pydantic\nwith \"Input should be a valid string\" (HTTP 422) before reaching the engine.\n\nATOM already supports a pre-tokenized prompt, but only under the\nnon-standard `prompt_token_ids` field, which spec-conforming clients do not\nsend. This was found while bringing up the MLCommons Endpoints benchmark\nclient (mlcommons/endpoints) against ATOM serve: its `openai_completions`\nadapter sends the token-array form, and every request in the DeepSeek-R1\nrun failed validation. That dataset is pre-tokenized on purpose -- the\nprompt must reach the model byte-identical to MLPerf's, bypassing the\nserver-side chat template -- so the token path is the only correct one\nthere.\n\nWiden `prompt` to `str | list[int]` and route the list form through the\nexisting pre-tokenized path in `get_prompt_or_tokens()`, so it behaves\nexactly like `prompt_token_ids`. An empty array is rejected explicitly\nrather than reaching the engine as an empty prompt.\n\nThe nested array-of-token-arrays (batch) form is still unsupported; it\ncarries separate batching semantics and is out of scope here.\n\nCo-authored-by: hwang <hwang@amd.com>\nCo-authored-by: Claude Opus 5 <noreply@anthropic.com>\nCo-authored-by: Lingpeng Jin <103567126+valarLip@users.noreply.github.com>",
          "timestamp": "2026-10-14T15:28:21Z",
          "url": "https://github.com/ROCm/ATOM/commit/6e9b3e1c5b50b9e6a3b2f8bcf651a9b0229d3ac0"
        },
        "date": 1791997604548,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38597007157 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610141459 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38597007157 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610141459 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.11,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38597007157 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610141459 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8984,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38597007157 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610141459 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.2206 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "yifehuan-amd",
            "username": "yifehuan",
            "email": "Yifeng.Huang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "67c54da4e0cb55954a69382f20c1f747604f29d3",
          "message": "[ATOM] Enable DPA comm-fused MoE reduce-scatter with compact ragged gathers (#2429)\n\n* feat(comm-fused-moe): enable DPA reduce-scatter\n\nIntegrate DPA comm-fused reduce-scatter with model dispatch and tests. Pad gathered inputs inside each rank shard so bucket slack cannot cross reduce-scatter rank boundaries.\n\n* feat(comm-fused-moe): gather compact DPA inputs\n\nUse grouped all-gatherv for compact ragged inputs and enable the Direct path when the DPA input-gather phase proves prior partial reuse is synchronized. Reuse Aiter runtime bucket selection and expose explicit backend capability contracts.\n\n* fix(comm-fused-moe): use row-aware Stage2 callback\n\n* fix(comm-fused-moe): harden runtime integration\n\n* fix(comm-fused-moe): gate unsupported gfx950 hardware\n\n* fix(v41): align comm-fused Stage2 callbacks\n\n* fix(comm-fused-moe): defer device gating to aiter",
          "timestamp": "2026-10-15T15:53:46Z",
          "url": "https://github.com/ROCm/ATOM/commit/67c54da4e0cb55954a69382f20c1f747604f29d3"
        },
        "date": 1792086493491,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38767909404 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610151507 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9522,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38767909404 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610151507 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.01,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38767909404 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610151507 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8923,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38767909404 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610151507 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1547 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Zhiwei",
            "username": "ZhiweiYan-96",
            "email": "yanzhw5@mail3.sysu.edu.cn"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "df86c48298f926c98ee71972ace8bda237bc9958",
          "message": "[Qwen 3.5] Midstep GDN state checkpoints; write and allocate the MTP draft's KV where it belongs (#2591)\n\n* [ATOM] pack Qwen GDN state images from segment addresses\n\nThe in-process state store built one tensor view per PAGE unit and MHA\nregion, which held the GIL for tens of milliseconds per checkpoint.\nPublish the same byte stream as addresses trimmed to the image, cache the\nsize-derived gather metadata, and keep the per-view path for backends that\ndo not offer segments.\n\n* Import gdn_attn only in the tests that need it\n\nThe module imported gdn_attn, and with it aiter, at collection, so the CPU\nrunner (no aiter) failed to collect the whole file. The geometry tests do\nnot need the builder; only TestWhoCopies and TestTheLayoutId skip there now.\n\n* Write the GDN MTP draft's KV at its own token slot, not at a PAGE id\n\n`GDNAttentionMetadataBuilder.prepare_mtp_decode` returned no\n`slot_mapping`, so `EagleProposer.propose` took its MLA fallback for every\ndraft mid-step: `kv_indices[kv_indptr[1:] - 1]`. At page size 1 that is the\nlast token's slot; at the GDN hybrids' block size 16 it is the row's last\nPAGE id, which the MTP layer's cache write then used as a token slot. Each\nmid-step therefore wrote one token of draft K/V into block `id // 16`,\noffset `id % 16` -- for a pool at ~55k used blocks, somewhere in the lowest\n~3.4k block ids, owned by whoever holds them.\n\nInto a request's KV block that only touches the MTP layer's region (the\ndraft's own context). Into the units of a PAGE state checkpoint it\noverwrites ~520 B of the GDN state image per hit. With midstep\ncheckpoints (ATOM_GDN_STATE_MIDSTEP=1, the next commit) the first prefill\nbatches' images are reserved right after those batches' KV, at block ids\n~1.4k-3.3k, which is where the first decode steps' stray writes land:\nmulti-turn GSM8K (112 conv x 4 turns) lost 1-4 conversations in 4 of 5\nruns, every resumed turn answering in 1-5 tokens.\n\nLocated with debug-only checksums (not committed): the scratch slot equals\nthe forward's snapshot at store time in every case; the image read back\nfrom its units changes during draft mid-step 1 of the first decode step\n(steps 36-37), only in MTP-layer regions 15/31/47/63 of 1-8 units; the\ntarget's slot_mapping and block tables never name those units, while the\nslot buffer before draft step 1 does.\n\nThe builder now returns the slot the target's own mapping gives the newest\ntoken, `block_tables[row, (ctx - 1) // B] * B + (ctx - 1) % B`, through the\nMHA builder's existing one-launch kernel, -1 for pad rows and dummy runs.\ntests/test_gdn_draft_kv_slots.py fails on the old builder (page ids come\nback as slots) and passes now.\n\nNot midstep-specific: every Qwen3.5 / Qwen3-Next MTP run wrote its\nmid-step draft KV to the wrong place, so this can also move draft\nacceptance.\n\n* Take Qwen GDN state checkpoints inside a PAGE prefill forward (midstep)\n\nBehind ATOM_GDN_STATE_MIDSTEP=1 (default off), a Qwen3-Next / Qwen3.5\nprefill forward writes its GDN state checkpoints out of the chunk kernel's\nper-64-token interior states `h` instead of the scheduler cutting the\nprefill into several forwards that end on each checkpoint position. A\nprompt that fits one batch then needs one prefill forward instead of\n2-3, removing the small \"tail\" forward (~70-140 ms of CPU launch each,\nstalling every decoder).\n\nRoute B: the PAGE checkpoint path (and so the LMCache state tier) is\nkept. `PagedStateCheckpointCoordinator` gains real reserve/publish/\ncancel_midstep: a scratch slot is borrowed from the state pool before the\nforward, the runner copies the interior state into it, publish only queues\n(hash, scratch), the next `take_checkpoint_ops` begins the store (bounded\nby the staging budget, 2 * max_num_seqs minus stores and restores already\nin the batch), and the scratch slot is released at the following\n`complete_previous_batch`. Beginning the store at publish would mark the\nimage READY one batch before its copy ran.\n\nThe four blockers that kept midstep off in production are fixed:\n\n1. Silent skipped writes. One predicate, `midstep_target_ok`, is shared by\n   the scheduler (filters positions before reserving) and the runner\n   (`midstep_checkpoint_targets` raises). Out-of-range slots, missing\n   `gdn_metadata` with reservations, and `h is None` now raise instead of\n   skipping, so a published hash never points at unwritten bytes.\n2. Index scope. `ScheduledBatch.state_rows[j]` maps the j-th state-holding\n   sequence to its batch row; token counts and kernel rows are taken by\n   row, runtime slots and saves by j.\n3. The 64-token grid is relative to the forward's start. Positions are\n   snapped to `start + 64*floor((p - start)/64)` and dropped (counted in\n   `midstep_positions_unreadable`) unless still block-aligned; `p == end`\n   reads the runtime slot. `align_midstep_chunk` keeps non-final chunk\n   ends on the 16-token block grid (gives back <= 15 tokens of budget) so\n   the next chunk's grid stays block-aligned. A snapped anchor is ranked\n   as the anchor via `Sequence.midstep_anchor_pos`.\n4. Conv window. The prefill conv kernel reads/writes slots [0, k-1); the\n   checkpoint now writes exactly `conv_kernel - 1 = 3` entries there,\n   not the 6-wide pool width.\n\nStateTransfer carries `midstep_grid` / `midstep_min_offset` (also on the\nwire). Cost: a resume from a snapped checkpoint recomputes up to 48 more\ntokens, folded into a forward that runs anyway.\n\ntests/test_swa_replay_start.py: the block-manager stub gains an identity\n`align_midstep_chunk`, which an uncut prefill chunk now passes through.\n\nValidation:\n- tests/test_gdn_midstep_checkpoints.py: 31 new CPU tests pass.\n- Full CPU suite with GPUs hidden: failure + collection-error set\n  identical to 51cbd0f0b (168 pre-existing V4/MXFP4 no-GPU failures).\n- GPU: varlen resume (3 seqs, non-zero initial state) matches a forward\n  stopped at each readable position bit for bit; the conv checkpoint\n  matches `causal_conv1d_fn` stopped there for offsets 3..130. Both tests\n  fail when the old 6-wide window or shared chunk base is reinjected.\n- Server smoke: prefill goes from 2-3 forwards to 1 per request\n  (GSM8K A/B, 256 reqs: off 249x2 + 7x3 steps, on 253x1 + 3x2); a second\n  turn resumed from the on-grid anchor.\n- GSM8K 3-shot limit 256: on 0.7617 / off 0.7578 (flexible).\n\n- Multi-turn GSM8K (112 conversations x 4 turns, 344 resumed requests,\n  including prompts over 16384 tokens): every follow-up resumed, none off\n  the 64 grid; with the previous commit's draft KV fix, turn>=1 accuracy\n  matches the no-prefix-cache reference (McNemar p 0.5-1.0, 3 runs).\n\n* Sort test imports and drop unused noqa in the midstep tests\n\nRuff I001 and RUF100 in the Pre Checkin style check.\n\n* Allocate the MTP draft round's KV positions before the forward\n\nA forward writes the target's tokens and then the draft round's.\n`EagleProposer.propose` runs `k - 1` mid-steps after draft step 0, each\nbumping `context_lens` and writing one token at `context_lens - 1`, so a\nforward whose target context ends at `C` writes draft KV through `C + k - 2`.\n`C` is the chunk end on prefill and `len(seq) - num_rejected` on decode\n(the scheduler's placeholders assume full acceptance), so the draft reaches\n`k - 1` positions past `len(seq)`.\n\nNothing allocated them. `can_append` sized the pool on `len(seq) + 1 + k`,\nbut `may_append` only allocates through `len(seq) - 1`, and admission only\nthrough the prompt. A draft position past the row's last block reads 0 from\nthe zeroed block-table tail, so its KV write lands in physical block 0:\nanother request's KV, or the units of a PAGE state checkpoint. Driving the\nreal Scheduler through prefill and decode (deferred output, block 16/64/128,\nk 2/3/5, full accept, full reject, mixed) finds an unallocated draft write in\nevery configuration with k >= 2 -- after any prefill whose end is within\n`k - 1` of a block boundary, and after any decode step following a verify\nthat rejected fewer than `k - 1` drafts.\n\nNot new with the GDN slot fix: the MHA builder (`AiterBackend`) has\ncomputed the draft's slot the same way all along, so every MHA MTP model\nwith block size > 1 writes into block 0 at those steps on main. The GDN\nbuilder wrote at a PAGE id instead; the previous commit gives it the MHA\narithmetic, and with it this hole.\n\n`draft_kv_lookahead(k) = k - 1` is now the one definition. The scheduler\nallocates it before every forward: `may_append(..., lookahead=)` on decode\n(including the P/D first decode, which skips the step's own blocks but not\nthese), and right after `allocate` on prefill admission, which\n`can_allocate` charges for in the same units check (`max_pool_tokens` and\nthe prompt-fits check follow). A P/D remote prefill is skipped at admission\nbecause its transfer pairs the table block for block with the producer's.\nEvery batch is checked before it leaves the scheduler: a row whose blocks do\nnot reach `len(seq) + lookahead` raises instead of writing block 0.\n\nA decode table can now hold a block past its last token, so the one-token\ndecode slot (MHA and MLA builders) indexes the last position's block rather\nthan `block_table[-1]`.\n\ntests/test_mtp_draft_kv_allocation.py: the review's probe (length 16, one\nblock, `can_append(4)` true, `may_append(4)` keeps one block); every prompt\nlength over two blocks x block 16/64/128 x k 1/2/3/5 x full accept / full\nreject / mixed, checking each forward's target and draft positions against\nthe table it runs with; admission charging the lookahead block; the guard.\n35 of the 50 fail on main.\n\n* Read the PAGE checkpoint copy budget from one definition\n\n`BlockManager` handed the midstep coordinator `2 * max_num_seqs` as the\nnumber of checkpoint copies one batch may begin, and the runner sized its\npinned descriptor staging as `2 * max_num_seqs` on its own. The first\nnumber is only safe because it equals the second: a coordinator that began\nmore stores than the staging holds makes `build()` raise mid-serving, and\nnothing tied the two together.\n\n`checkpoint_copy_ops_per_batch(max_num_seqs)` in page_unit_checkpoint.py\nnow owns it -- one store and one restore per sequence -- and both the\ncoordinator (`attach_midstep_scratch`) and\n`AttentionMetadataBuilder._checkpoint_staging` call it. Two tests pin that\neach side reads the function rather than its own copy.\n\n---------\n\nCo-authored-by: ZLkanyo009 <407120045@qq.com>",
          "timestamp": "2026-10-16T15:22:12Z",
          "url": "https://github.com/ROCm/ATOM/commit/df86c48298f926c98ee71972ace8bda237bc9958"
        },
        "date": 1792171472505,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38930918502 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610161458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9522,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38930918502 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610161458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.14,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38930918502 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610161458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9515 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8923,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/38930918502 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610161458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1683 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Zhiwei",
            "username": "ZhiweiYan-96",
            "email": "yanzhw5@mail3.sysu.edu.cn"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "df86c48298f926c98ee71972ace8bda237bc9958",
          "message": "[Qwen 3.5] Midstep GDN state checkpoints; write and allocate the MTP draft's KV where it belongs (#2591)\n\n* [ATOM] pack Qwen GDN state images from segment addresses\n\nThe in-process state store built one tensor view per PAGE unit and MHA\nregion, which held the GIL for tens of milliseconds per checkpoint.\nPublish the same byte stream as addresses trimmed to the image, cache the\nsize-derived gather metadata, and keep the per-view path for backends that\ndo not offer segments.\n\n* Import gdn_attn only in the tests that need it\n\nThe module imported gdn_attn, and with it aiter, at collection, so the CPU\nrunner (no aiter) failed to collect the whole file. The geometry tests do\nnot need the builder; only TestWhoCopies and TestTheLayoutId skip there now.\n\n* Write the GDN MTP draft's KV at its own token slot, not at a PAGE id\n\n`GDNAttentionMetadataBuilder.prepare_mtp_decode` returned no\n`slot_mapping`, so `EagleProposer.propose` took its MLA fallback for every\ndraft mid-step: `kv_indices[kv_indptr[1:] - 1]`. At page size 1 that is the\nlast token's slot; at the GDN hybrids' block size 16 it is the row's last\nPAGE id, which the MTP layer's cache write then used as a token slot. Each\nmid-step therefore wrote one token of draft K/V into block `id // 16`,\noffset `id % 16` -- for a pool at ~55k used blocks, somewhere in the lowest\n~3.4k block ids, owned by whoever holds them.\n\nInto a request's KV block that only touches the MTP layer's region (the\ndraft's own context). Into the units of a PAGE state checkpoint it\noverwrites ~520 B of the GDN state image per hit. With midstep\ncheckpoints (ATOM_GDN_STATE_MIDSTEP=1, the next commit) the first prefill\nbatches' images are reserved right after those batches' KV, at block ids\n~1.4k-3.3k, which is where the first decode steps' stray writes land:\nmulti-turn GSM8K (112 conv x 4 turns) lost 1-4 conversations in 4 of 5\nruns, every resumed turn answering in 1-5 tokens.\n\nLocated with debug-only checksums (not committed): the scratch slot equals\nthe forward's snapshot at store time in every case; the image read back\nfrom its units changes during draft mid-step 1 of the first decode step\n(steps 36-37), only in MTP-layer regions 15/31/47/63 of 1-8 units; the\ntarget's slot_mapping and block tables never name those units, while the\nslot buffer before draft step 1 does.\n\nThe builder now returns the slot the target's own mapping gives the newest\ntoken, `block_tables[row, (ctx - 1) // B] * B + (ctx - 1) % B`, through the\nMHA builder's existing one-launch kernel, -1 for pad rows and dummy runs.\ntests/test_gdn_draft_kv_slots.py fails on the old builder (page ids come\nback as slots) and passes now.\n\nNot midstep-specific: every Qwen3.5 / Qwen3-Next MTP run wrote its\nmid-step draft KV to the wrong place, so this can also move draft\nacceptance.\n\n* Take Qwen GDN state checkpoints inside a PAGE prefill forward (midstep)\n\nBehind ATOM_GDN_STATE_MIDSTEP=1 (default off), a Qwen3-Next / Qwen3.5\nprefill forward writes its GDN state checkpoints out of the chunk kernel's\nper-64-token interior states `h` instead of the scheduler cutting the\nprefill into several forwards that end on each checkpoint position. A\nprompt that fits one batch then needs one prefill forward instead of\n2-3, removing the small \"tail\" forward (~70-140 ms of CPU launch each,\nstalling every decoder).\n\nRoute B: the PAGE checkpoint path (and so the LMCache state tier) is\nkept. `PagedStateCheckpointCoordinator` gains real reserve/publish/\ncancel_midstep: a scratch slot is borrowed from the state pool before the\nforward, the runner copies the interior state into it, publish only queues\n(hash, scratch), the next `take_checkpoint_ops` begins the store (bounded\nby the staging budget, 2 * max_num_seqs minus stores and restores already\nin the batch), and the scratch slot is released at the following\n`complete_previous_batch`. Beginning the store at publish would mark the\nimage READY one batch before its copy ran.\n\nThe four blockers that kept midstep off in production are fixed:\n\n1. Silent skipped writes. One predicate, `midstep_target_ok`, is shared by\n   the scheduler (filters positions before reserving) and the runner\n   (`midstep_checkpoint_targets` raises). Out-of-range slots, missing\n   `gdn_metadata` with reservations, and `h is None` now raise instead of\n   skipping, so a published hash never points at unwritten bytes.\n2. Index scope. `ScheduledBatch.state_rows[j]` maps the j-th state-holding\n   sequence to its batch row; token counts and kernel rows are taken by\n   row, runtime slots and saves by j.\n3. The 64-token grid is relative to the forward's start. Positions are\n   snapped to `start + 64*floor((p - start)/64)` and dropped (counted in\n   `midstep_positions_unreadable`) unless still block-aligned; `p == end`\n   reads the runtime slot. `align_midstep_chunk` keeps non-final chunk\n   ends on the 16-token block grid (gives back <= 15 tokens of budget) so\n   the next chunk's grid stays block-aligned. A snapped anchor is ranked\n   as the anchor via `Sequence.midstep_anchor_pos`.\n4. Conv window. The prefill conv kernel reads/writes slots [0, k-1); the\n   checkpoint now writes exactly `conv_kernel - 1 = 3` entries there,\n   not the 6-wide pool width.\n\nStateTransfer carries `midstep_grid` / `midstep_min_offset` (also on the\nwire). Cost: a resume from a snapped checkpoint recomputes up to 48 more\ntokens, folded into a forward that runs anyway.\n\ntests/test_swa_replay_start.py: the block-manager stub gains an identity\n`align_midstep_chunk`, which an uncut prefill chunk now passes through.\n\nValidation:\n- tests/test_gdn_midstep_checkpoints.py: 31 new CPU tests pass.\n- Full CPU suite with GPUs hidden: failure + collection-error set\n  identical to 51cbd0f0b (168 pre-existing V4/MXFP4 no-GPU failures).\n- GPU: varlen resume (3 seqs, non-zero initial state) matches a forward\n  stopped at each readable position bit for bit; the conv checkpoint\n  matches `causal_conv1d_fn` stopped there for offsets 3..130. Both tests\n  fail when the old 6-wide window or shared chunk base is reinjected.\n- Server smoke: prefill goes from 2-3 forwards to 1 per request\n  (GSM8K A/B, 256 reqs: off 249x2 + 7x3 steps, on 253x1 + 3x2); a second\n  turn resumed from the on-grid anchor.\n- GSM8K 3-shot limit 256: on 0.7617 / off 0.7578 (flexible).\n\n- Multi-turn GSM8K (112 conversations x 4 turns, 344 resumed requests,\n  including prompts over 16384 tokens): every follow-up resumed, none off\n  the 64 grid; with the previous commit's draft KV fix, turn>=1 accuracy\n  matches the no-prefix-cache reference (McNemar p 0.5-1.0, 3 runs).\n\n* Sort test imports and drop unused noqa in the midstep tests\n\nRuff I001 and RUF100 in the Pre Checkin style check.\n\n* Allocate the MTP draft round's KV positions before the forward\n\nA forward writes the target's tokens and then the draft round's.\n`EagleProposer.propose` runs `k - 1` mid-steps after draft step 0, each\nbumping `context_lens` and writing one token at `context_lens - 1`, so a\nforward whose target context ends at `C` writes draft KV through `C + k - 2`.\n`C` is the chunk end on prefill and `len(seq) - num_rejected` on decode\n(the scheduler's placeholders assume full acceptance), so the draft reaches\n`k - 1` positions past `len(seq)`.\n\nNothing allocated them. `can_append` sized the pool on `len(seq) + 1 + k`,\nbut `may_append` only allocates through `len(seq) - 1`, and admission only\nthrough the prompt. A draft position past the row's last block reads 0 from\nthe zeroed block-table tail, so its KV write lands in physical block 0:\nanother request's KV, or the units of a PAGE state checkpoint. Driving the\nreal Scheduler through prefill and decode (deferred output, block 16/64/128,\nk 2/3/5, full accept, full reject, mixed) finds an unallocated draft write in\nevery configuration with k >= 2 -- after any prefill whose end is within\n`k - 1` of a block boundary, and after any decode step following a verify\nthat rejected fewer than `k - 1` drafts.\n\nNot new with the GDN slot fix: the MHA builder (`AiterBackend`) has\ncomputed the draft's slot the same way all along, so every MHA MTP model\nwith block size > 1 writes into block 0 at those steps on main. The GDN\nbuilder wrote at a PAGE id instead; the previous commit gives it the MHA\narithmetic, and with it this hole.\n\n`draft_kv_lookahead(k) = k - 1` is now the one definition. The scheduler\nallocates it before every forward: `may_append(..., lookahead=)` on decode\n(including the P/D first decode, which skips the step's own blocks but not\nthese), and right after `allocate` on prefill admission, which\n`can_allocate` charges for in the same units check (`max_pool_tokens` and\nthe prompt-fits check follow). A P/D remote prefill is skipped at admission\nbecause its transfer pairs the table block for block with the producer's.\nEvery batch is checked before it leaves the scheduler: a row whose blocks do\nnot reach `len(seq) + lookahead` raises instead of writing block 0.\n\nA decode table can now hold a block past its last token, so the one-token\ndecode slot (MHA and MLA builders) indexes the last position's block rather\nthan `block_table[-1]`.\n\ntests/test_mtp_draft_kv_allocation.py: the review's probe (length 16, one\nblock, `can_append(4)` true, `may_append(4)` keeps one block); every prompt\nlength over two blocks x block 16/64/128 x k 1/2/3/5 x full accept / full\nreject / mixed, checking each forward's target and draft positions against\nthe table it runs with; admission charging the lookahead block; the guard.\n35 of the 50 fail on main.\n\n* Read the PAGE checkpoint copy budget from one definition\n\n`BlockManager` handed the midstep coordinator `2 * max_num_seqs` as the\nnumber of checkpoint copies one batch may begin, and the runner sized its\npinned descriptor staging as `2 * max_num_seqs` on its own. The first\nnumber is only safe because it equals the second: a coordinator that began\nmore stores than the staging holds makes `build()` raise mid-serving, and\nnothing tied the two together.\n\n`checkpoint_copy_ops_per_batch(max_num_seqs)` in page_unit_checkpoint.py\nnow owns it -- one store and one restore per sequence -- and both the\ncoordinator (`attach_midstep_scratch`) and\n`AttentionMetadataBuilder._checkpoint_staging` call it. Two tests pin that\neach side reads the function rather than its own copy.\n\n---------\n\nCo-authored-by: ZLkanyo009 <407120045@qq.com>",
          "timestamp": "2026-10-16T15:22:12Z",
          "url": "https://github.com/ROCm/ATOM/commit/df86c48298f926c98ee71972ace8bda237bc9958"
        },
        "date": 1792256338911,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39048675269 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610171506 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9454 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39048675269 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610171506 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.94,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39048675269 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610171506 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.953 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39048675269 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610171506 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1372 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Zhiwei",
            "username": "ZhiweiYan-96",
            "email": "yanzhw5@mail3.sysu.edu.cn"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "df86c48298f926c98ee71972ace8bda237bc9958",
          "message": "[Qwen 3.5] Midstep GDN state checkpoints; write and allocate the MTP draft's KV where it belongs (#2591)\n\n* [ATOM] pack Qwen GDN state images from segment addresses\n\nThe in-process state store built one tensor view per PAGE unit and MHA\nregion, which held the GIL for tens of milliseconds per checkpoint.\nPublish the same byte stream as addresses trimmed to the image, cache the\nsize-derived gather metadata, and keep the per-view path for backends that\ndo not offer segments.\n\n* Import gdn_attn only in the tests that need it\n\nThe module imported gdn_attn, and with it aiter, at collection, so the CPU\nrunner (no aiter) failed to collect the whole file. The geometry tests do\nnot need the builder; only TestWhoCopies and TestTheLayoutId skip there now.\n\n* Write the GDN MTP draft's KV at its own token slot, not at a PAGE id\n\n`GDNAttentionMetadataBuilder.prepare_mtp_decode` returned no\n`slot_mapping`, so `EagleProposer.propose` took its MLA fallback for every\ndraft mid-step: `kv_indices[kv_indptr[1:] - 1]`. At page size 1 that is the\nlast token's slot; at the GDN hybrids' block size 16 it is the row's last\nPAGE id, which the MTP layer's cache write then used as a token slot. Each\nmid-step therefore wrote one token of draft K/V into block `id // 16`,\noffset `id % 16` -- for a pool at ~55k used blocks, somewhere in the lowest\n~3.4k block ids, owned by whoever holds them.\n\nInto a request's KV block that only touches the MTP layer's region (the\ndraft's own context). Into the units of a PAGE state checkpoint it\noverwrites ~520 B of the GDN state image per hit. With midstep\ncheckpoints (ATOM_GDN_STATE_MIDSTEP=1, the next commit) the first prefill\nbatches' images are reserved right after those batches' KV, at block ids\n~1.4k-3.3k, which is where the first decode steps' stray writes land:\nmulti-turn GSM8K (112 conv x 4 turns) lost 1-4 conversations in 4 of 5\nruns, every resumed turn answering in 1-5 tokens.\n\nLocated with debug-only checksums (not committed): the scratch slot equals\nthe forward's snapshot at store time in every case; the image read back\nfrom its units changes during draft mid-step 1 of the first decode step\n(steps 36-37), only in MTP-layer regions 15/31/47/63 of 1-8 units; the\ntarget's slot_mapping and block tables never name those units, while the\nslot buffer before draft step 1 does.\n\nThe builder now returns the slot the target's own mapping gives the newest\ntoken, `block_tables[row, (ctx - 1) // B] * B + (ctx - 1) % B`, through the\nMHA builder's existing one-launch kernel, -1 for pad rows and dummy runs.\ntests/test_gdn_draft_kv_slots.py fails on the old builder (page ids come\nback as slots) and passes now.\n\nNot midstep-specific: every Qwen3.5 / Qwen3-Next MTP run wrote its\nmid-step draft KV to the wrong place, so this can also move draft\nacceptance.\n\n* Take Qwen GDN state checkpoints inside a PAGE prefill forward (midstep)\n\nBehind ATOM_GDN_STATE_MIDSTEP=1 (default off), a Qwen3-Next / Qwen3.5\nprefill forward writes its GDN state checkpoints out of the chunk kernel's\nper-64-token interior states `h` instead of the scheduler cutting the\nprefill into several forwards that end on each checkpoint position. A\nprompt that fits one batch then needs one prefill forward instead of\n2-3, removing the small \"tail\" forward (~70-140 ms of CPU launch each,\nstalling every decoder).\n\nRoute B: the PAGE checkpoint path (and so the LMCache state tier) is\nkept. `PagedStateCheckpointCoordinator` gains real reserve/publish/\ncancel_midstep: a scratch slot is borrowed from the state pool before the\nforward, the runner copies the interior state into it, publish only queues\n(hash, scratch), the next `take_checkpoint_ops` begins the store (bounded\nby the staging budget, 2 * max_num_seqs minus stores and restores already\nin the batch), and the scratch slot is released at the following\n`complete_previous_batch`. Beginning the store at publish would mark the\nimage READY one batch before its copy ran.\n\nThe four blockers that kept midstep off in production are fixed:\n\n1. Silent skipped writes. One predicate, `midstep_target_ok`, is shared by\n   the scheduler (filters positions before reserving) and the runner\n   (`midstep_checkpoint_targets` raises). Out-of-range slots, missing\n   `gdn_metadata` with reservations, and `h is None` now raise instead of\n   skipping, so a published hash never points at unwritten bytes.\n2. Index scope. `ScheduledBatch.state_rows[j]` maps the j-th state-holding\n   sequence to its batch row; token counts and kernel rows are taken by\n   row, runtime slots and saves by j.\n3. The 64-token grid is relative to the forward's start. Positions are\n   snapped to `start + 64*floor((p - start)/64)` and dropped (counted in\n   `midstep_positions_unreadable`) unless still block-aligned; `p == end`\n   reads the runtime slot. `align_midstep_chunk` keeps non-final chunk\n   ends on the 16-token block grid (gives back <= 15 tokens of budget) so\n   the next chunk's grid stays block-aligned. A snapped anchor is ranked\n   as the anchor via `Sequence.midstep_anchor_pos`.\n4. Conv window. The prefill conv kernel reads/writes slots [0, k-1); the\n   checkpoint now writes exactly `conv_kernel - 1 = 3` entries there,\n   not the 6-wide pool width.\n\nStateTransfer carries `midstep_grid` / `midstep_min_offset` (also on the\nwire). Cost: a resume from a snapped checkpoint recomputes up to 48 more\ntokens, folded into a forward that runs anyway.\n\ntests/test_swa_replay_start.py: the block-manager stub gains an identity\n`align_midstep_chunk`, which an uncut prefill chunk now passes through.\n\nValidation:\n- tests/test_gdn_midstep_checkpoints.py: 31 new CPU tests pass.\n- Full CPU suite with GPUs hidden: failure + collection-error set\n  identical to 51cbd0f0b (168 pre-existing V4/MXFP4 no-GPU failures).\n- GPU: varlen resume (3 seqs, non-zero initial state) matches a forward\n  stopped at each readable position bit for bit; the conv checkpoint\n  matches `causal_conv1d_fn` stopped there for offsets 3..130. Both tests\n  fail when the old 6-wide window or shared chunk base is reinjected.\n- Server smoke: prefill goes from 2-3 forwards to 1 per request\n  (GSM8K A/B, 256 reqs: off 249x2 + 7x3 steps, on 253x1 + 3x2); a second\n  turn resumed from the on-grid anchor.\n- GSM8K 3-shot limit 256: on 0.7617 / off 0.7578 (flexible).\n\n- Multi-turn GSM8K (112 conversations x 4 turns, 344 resumed requests,\n  including prompts over 16384 tokens): every follow-up resumed, none off\n  the 64 grid; with the previous commit's draft KV fix, turn>=1 accuracy\n  matches the no-prefix-cache reference (McNemar p 0.5-1.0, 3 runs).\n\n* Sort test imports and drop unused noqa in the midstep tests\n\nRuff I001 and RUF100 in the Pre Checkin style check.\n\n* Allocate the MTP draft round's KV positions before the forward\n\nA forward writes the target's tokens and then the draft round's.\n`EagleProposer.propose` runs `k - 1` mid-steps after draft step 0, each\nbumping `context_lens` and writing one token at `context_lens - 1`, so a\nforward whose target context ends at `C` writes draft KV through `C + k - 2`.\n`C` is the chunk end on prefill and `len(seq) - num_rejected` on decode\n(the scheduler's placeholders assume full acceptance), so the draft reaches\n`k - 1` positions past `len(seq)`.\n\nNothing allocated them. `can_append` sized the pool on `len(seq) + 1 + k`,\nbut `may_append` only allocates through `len(seq) - 1`, and admission only\nthrough the prompt. A draft position past the row's last block reads 0 from\nthe zeroed block-table tail, so its KV write lands in physical block 0:\nanother request's KV, or the units of a PAGE state checkpoint. Driving the\nreal Scheduler through prefill and decode (deferred output, block 16/64/128,\nk 2/3/5, full accept, full reject, mixed) finds an unallocated draft write in\nevery configuration with k >= 2 -- after any prefill whose end is within\n`k - 1` of a block boundary, and after any decode step following a verify\nthat rejected fewer than `k - 1` drafts.\n\nNot new with the GDN slot fix: the MHA builder (`AiterBackend`) has\ncomputed the draft's slot the same way all along, so every MHA MTP model\nwith block size > 1 writes into block 0 at those steps on main. The GDN\nbuilder wrote at a PAGE id instead; the previous commit gives it the MHA\narithmetic, and with it this hole.\n\n`draft_kv_lookahead(k) = k - 1` is now the one definition. The scheduler\nallocates it before every forward: `may_append(..., lookahead=)` on decode\n(including the P/D first decode, which skips the step's own blocks but not\nthese), and right after `allocate` on prefill admission, which\n`can_allocate` charges for in the same units check (`max_pool_tokens` and\nthe prompt-fits check follow). A P/D remote prefill is skipped at admission\nbecause its transfer pairs the table block for block with the producer's.\nEvery batch is checked before it leaves the scheduler: a row whose blocks do\nnot reach `len(seq) + lookahead` raises instead of writing block 0.\n\nA decode table can now hold a block past its last token, so the one-token\ndecode slot (MHA and MLA builders) indexes the last position's block rather\nthan `block_table[-1]`.\n\ntests/test_mtp_draft_kv_allocation.py: the review's probe (length 16, one\nblock, `can_append(4)` true, `may_append(4)` keeps one block); every prompt\nlength over two blocks x block 16/64/128 x k 1/2/3/5 x full accept / full\nreject / mixed, checking each forward's target and draft positions against\nthe table it runs with; admission charging the lookahead block; the guard.\n35 of the 50 fail on main.\n\n* Read the PAGE checkpoint copy budget from one definition\n\n`BlockManager` handed the midstep coordinator `2 * max_num_seqs` as the\nnumber of checkpoint copies one batch may begin, and the runner sized its\npinned descriptor staging as `2 * max_num_seqs` on its own. The first\nnumber is only safe because it equals the second: a coordinator that began\nmore stores than the staging holds makes `build()` raise mid-serving, and\nnothing tied the two together.\n\n`checkpoint_copy_ops_per_batch(max_num_seqs)` in page_unit_checkpoint.py\nnow owns it -- one store and one restore per sequence -- and both the\ncoordinator (`attach_midstep_scratch`) and\n`AttentionMetadataBuilder._checkpoint_staging` call it. Two tests pin that\neach side reads the function rather than its own copy.\n\n---------\n\nCo-authored-by: ZLkanyo009 <407120045@qq.com>",
          "timestamp": "2026-10-16T15:22:12Z",
          "url": "https://github.com/ROCm/ATOM/commit/df86c48298f926c98ee71972ace8bda237bc9958"
        },
        "date": 1792343523744,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39144253616 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610181506 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9507 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39144253616 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610181506 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.07,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39144253616 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610181506 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9538 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8923,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39144253616 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610181506 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.185 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "gbyu-amd",
            "username": "gbyu-amd",
            "email": "Guanbao.Yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "53e4fb52403707ab07b69ee909501ea3cc25ca5c",
          "message": "fix(kimi-k3): give the bf16 f_b_proj a real copy of f_a at one token (#2626)\n\n* fix(kimi-k3): give the bf16 f_b_proj a real copy of f_a at one token\n\nf_a is a column slice of the fused in_proj output. `.contiguous()` copies\nit at T >= 2 but returns a one-row view as is, since torch ignores the\nstride of a size-1 dim, so a one-token prefill chunk handed f_b_proj the\nfused row stride (6284 elements at TP8) and a 12312 B offset. With mono on,\nf_b_proj stays bf16 and AITER's gfx950 tuned table sends M=1 to FlyDSL,\nwhose DMA path needs a 16 B aligned pointer and leading stride, so the\nengine raised. Prompt-end anchors split any 128k+1-token prompt into a\none-row tail, so this hit about one request in 128.\n\nCopy into a fresh buffer instead. The quantized path (strided quant) is\nunchanged.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* test(kimi-k3): drop the f_b_proj one-row unit test\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-10-19T08:45:37Z",
          "url": "https://github.com/ROCm/ATOM/commit/53e4fb52403707ab07b69ee909501ea3cc25ca5c"
        },
        "date": 1792430404728,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39284621096 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610191501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39284621096 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610191501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 66.09,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39284621096 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610191501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39284621096 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610191501 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1676 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "junyyang-amd",
            "username": "junyyang-amd",
            "email": "junyyang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "e875ed3e3379b96f08b25589733c2a898d3b2245",
          "message": "ci(atomesh): stabilize MI350 Spur P/D benchmarks (#2648)\n\n* ci(atomesh): use /data/junyyang/models as MI350 model root for debugging\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci(atomesh): only stop stale containers in Spur pre-cleanup\n\nSpur can co-schedule several jobs on one node despite --exclusive. The\nblanket docker stop in pre_cleanup_local killed the workers of jobs that\nstarted earlier on the same node (SIGKILL, rc=137). Stop only this job's\nleftovers and atomesh containers whose job squeue no longer reports.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci(atomesh): drop unreachable fabric-8 from MI350 node lists\n\nfabric-8 does not answer SSH while Spur still reports it IDLE, so workers\ndispatched there never start and the job fails with exit code 127.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci(atomesh): dispatch Spur workers from a single batch copy\n\nSpur sometimes runs the batch script on every allocated node. Each copy\ndispatched its own srun, so two workers per rank raced on the same\ncontainer name: one docker run failed with a name conflict (rc=125) and its\ncleanup killed the other (rc=137). Take an atomic mkdir lock on the shared\nRUN_DIR so only one copy dispatches; the others stay alive and exit with\nthe dispatcher's rc, falling back to the per-rank rc files.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci(atomesh): cap GLM LMCache CPU tier at 210 GiB/rank on MI350\n\nSpur MI350X hosts have 1007 GiB per NUMA node and GPUs 0-3 share NUMA0,\nso four prefill ranks at 256 GiB/rank plus MoE staging buffers exceed the\nnode and the last rank is OOM-killed (exitcode=-9).\n\nAdd env_by_runner to pd_matrix so model/suite env can be overridden per\nslurm submit runner, and set LMCACHE_MAX_LOCAL_CPU_SIZE=210 for GLM-5.2\nprefill on atomesh-cicd-mi350. MI355X keeps 256.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci(atomesh): re-extract corrupt cargo registry sources and retry mesh build\n\nCargo never re-extracts a crate whose .cargo-ok marker exists, so an\nextraction cut short leaves registry/src broken for every later build in\nthat host's mesh cache (fabric-14: foreign-types-0.3.2 has only\nCargo.toml, failing every router build there with 'no targets specified\nin the manifest').\n\nWhen the failed build log points into registry/src, drop it (cargo\nregenerates it from registry/cache) and build once more. Ordinary compile\nerrors still fail after a single attempt.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* ci(atomesh): harden MI350 mesh retry, LMCache 160, and node pool\n\nRun 38693548309 showed the first mesh retry only cleared registry/src;\nthe second pass then failed on stale target/release/build outputs on all\n15 retried hosts. Wipe the profile target dir with registry/src and\nalways retry once.\n\nGLM LMCache at 210 still overflowed NUMA0 because MoE staging alone is\n~360 GiB for cpp4; cap prefill LMCACHE_MAX_LOCAL_CPU_SIZE at 160 on\natomesh-cicd-mi350. Drop fabric-5/15 from the default Spur candidate\npool, and fail Spur workers early when VRAM is already occupied.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* atomesh: register GLM LMCache decode KV on every HCA\n\nSingle-node and packed GLM LMCache cells run prefill on GPUs 0-3 and decode\non GPUs 4-7. Their decode registered KV only on its own rail (ionic_4-7), and\nSpur MI350X rails do not route to each other, so every P->D Mooncake handshake\ntimed out (QP->RTR) and all requests failed. Enable ib_enable_alternate_hca so\nMC_ENABLE_DEST_DEVICE_AFFINITY can land each write on the prefill GPU's rail,\nas the GLM TP4 single-node cell and the Mooncake RDMA smoke test already do.\nThe mooncake_store suite keeps its existing decode config.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* atomesh: preflight Spur GPUs and resubmit away from busy nodes\n\nSpur ignores --exclusive and keeps placing jobs on nodes whose GPUs another\njob holds, while other candidates sit idle. The per-rank VRAM check then\nfailed the cell outright, and in multi-node jobs the healthy rank waited\n90 min for a peer that had already exited.\n\nRun the check as a preflight srun step on every node before any worker\nstarts, after letting stopped containers release VRAM for up to 90 s. Busy\nhosts are recorded in gpu-busy/, and pd_submit.sh resubmits without them,\nor waits and retries the full pool when too few candidates remain (6\nattempts by default).\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* tests: cover the Spur GPU preflight step\n\nThe fake srun allowed one call per job, so the preflight srun broke every\nbatch dispatch test. Record preflight calls separately, and check that the\npreflight spans every node, that a failed preflight starts no worker, and\nthat a busy GPU host is recorded for resubmission.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* atomesh: cap runaway container logs and skip oversized logs in results copy\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* atomesh: one Mooncake QP per endpoint for MI350 GLM cpp4-dcp4 P/D\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* atomesh: wait up to 300 s for VRAM to drain before marking a Spur node busy\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* atomesh: single Mooncake worker per context for MI350 GLM cpp4-dcp4 P/D\n\nOne QP per endpoint alone still hit ionic \"wqe is not posted\" under DCP4\nload. With MC_WORKERS_PER_CTX=1, MC_MAX_WR=64 and PCIe relaxed ordering off\nthe c48 cell runs through warmup and profiling with no CQ errors.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* atomesh: mark cap_log.py executable to match its shebang\n\nRuff EXE001 flags a shebang on a non-executable file; the other\natomesh scripts with a shebang are already 100755.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-10-20T10:37:28Z",
          "url": "https://github.com/ROCm/ATOM/commit/e875ed3e3379b96f08b25589733c2a898d3b2245"
        },
        "date": 1792515016428,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39456445490 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610201520 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9454 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39456445490 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610201520 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.96,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39456445490 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610201520 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9522 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8999,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39456445490 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610201520 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.2017 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "la",
            "username": "junhaha666",
            "email": "junchen2@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "65a199ea82b11a199b11cd141340b16b4fd3df30",
          "message": "fix(mla): migrate Triton decode to maintained aiter API (#2669)",
          "timestamp": "2026-10-21T15:56:33Z",
          "url": "https://github.com/ROCm/ATOM/commit/65a199ea82b11a199b11cd141340b16b4fd3df30"
        },
        "date": 1792602556024,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39633475846 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610211502 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9583,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39633475846 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610211502 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9598 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.86,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39633475846 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610211502 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9598 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8908,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39633475846 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610211502 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1706 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "9a0a5202bc28e9fd092b39199f6698e459d1d77d",
          "message": "refactor: one graph mechanism per region, settled DP step shapes, cheaper V4.1 decode prep (#2688)\n\n* Revert \"feat(dsv4): enable Mono decode by default (#2586)\"\n\nThis reverts commit 2c772a5441f6efa012d53ee2e47d55646ab56f83.\n\n* refactor: one graph mechanism per region, settled DP step shapes, cheaper V4.1 decode prep\n\nGraph regions\n- TokenGraph (token buckets) and ReqGraph (request buckets) in\n  atom/utils/region_graph.py are the runner's two graph mechanisms; decode,\n  the V4.1 prefill decoder (DecoderGraph) and the DSpark draft record and\n  replay through them. Bucket lookups live on the graphs (TokenGraph.bucket,\n  __contains__), not in the forward context.\n- Prefill graph recording is one pass (_record_prefill_graphs); capture\n  boilerplate is shared (_build_capture); dummy prefill and decode share\n  dummy_execution.\n\nDP step shape\n- ForwardMode.decide runs the step's single DP exchange and settles the\n  running tokens per DP rank into a runner-owned numpy buffer in place.\n  DPMetadata holds only that table; gather_running_tokens is the one\n  all-reduce path (skipped at dp=1). set_forward_context takes the table as a\n  required argument; num_tokens names become scheduled/running tokens.\n\nV4.1 decode preparation (64k ISL, conc 4, TP4: prepare_decode 310 -> 176 us,\ndecode step median 3105 -> 2919 us, mean GPU idle per step 169 -> 34 us)\n- Step indptrs are filled by their first reader (PagedAttentionCache.indptrs)\n  and dropped by begin_forward, like unit tiles: a mono step fills none, a\n  graphed forward records the fill.\n- The FP4 score stage's walk plan is laid out on the device in the mono\n  step-meta launch (step_meta._walk_plan); index_plan.fill_walk_plan stays as\n  its host reference, checked against it on random steps. WalkPlanner and the\n  installers' metadata_builder argument are gone.\n- prepare_batch_step finds group members by name instead of scanning every\n  member twice; CompressPlan drops cu_compress_cpu / compress_plan_cpu, which\n  nothing read.\n- The previous step's speculative status is taken after the input ids are\n  staged, published and their fill launched: that wait is the step's one CPU\n  block on the GPU, and only the attention metadata after it reads the status.\n\nCleanup\n- Patch-style branches, duplicate plumbing and dead code removed across the\n  runner, attention builders (shared Fp4LaunchStorages, V4/MLA indexer rows),\n  MoE, plugins and tests; docs updated to match.\n\nValidation: V4.1-Flash TP4 GSM8K 3-shot 0.9242 (CI baseline 0.9224); unit\ntests in the affected areas pass apart from the known environment failures.\n\n* fix: mark region graph live sets ClassVar; skip decoder graph tests without triton\n\n* fix: keep the logits workspace and V4 transfer-region tests importable without aiter\n\n* chore: drop the indexer package's copy of the logits workspace",
          "timestamp": "2026-10-23T16:27:37Z",
          "url": "https://github.com/ROCm/ATOM/commit/9a0a5202bc28e9fd092b39199f6698e459d1d77d"
        },
        "date": 1792774370003,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39985830465 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610231620 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP accuracy (GSM8K)",
            "value": 0.9545,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39985830465 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610231620 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP MTP acceptance (%)",
            "value": 65.97,
            "unit": "%",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/39985830465 | Threshold: 0.94 | Baseline: 0.96 | BaselineModel: deepseek-ai/DeepSeek-V4-Pro | BaselineNote: Same base model as DeepSeek-V4-Pro FP8 (MTP-3). | Docker: rocm/atom-dev:nightly_202610231620 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9545 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-V4-Pro"
          },
          {
            "name": "ATOMesh::DeepSeek-V4-Pro MTP avg toks/fwd (tok/fwd)",
            "value": 2.98,
            "unit": "tok/fwd"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "e893780f46331de3821aa7872b44501c45d890be",
          "message": "feat(moe): route before the rows move; per-pass real row counts; V4.1 FP8 KV (#2725)\n\n* feat(v41): MXFP8 KV cache on the original path and in mono\n\n- Pool geometry takes kv_dtype bf16 / fp4 / fp8. An fp8 row is 512 e4m3\n  (RoPE dims included) then 16 E8M0 codes, 528 B, row-addressed; the\n  window ring is written and read by byte address.\n- Original path: sparse_attn_v41_paged_2src over aiter\n  mla_sparse_prefill_v41, q quantized to MXFP8 by rope_quant_window.\n- Mono: K1 writes the ring row as MXFP8. K2a's QK runs scaled FP8 MFMAs\n  with q quantized once a CTA by the KV row's rule; its PV dequantizes\n  the rows to bf16 and keeps the bf16 MFMAs.\n- Mono PV reads its V tile back with ds_read_tr16_b64 instead of\n  per-element LDS reads and shifts.\n- Mono MoE sums the routed contributions in f32 and rounds once, as the\n  reference MoE.forward does, instead of a bf16 rounding at every add.\n- Check-mode reference, hand-off contract and tests cover the fp8 pool.\n\nRequires aiter #6675 (mla_sparse_prefill_v41).\n\n* feat(moe): route before the rows move; per-pass real row counts\n\nMoE routing now runs on the rank that owns the rows, before any of them\nmove, and the routing kernels route the rows past the pass's real row count\nto expert -1, so padding is neither dispatched nor computed.\n\nRouting:\n- A MoE method splits into select_experts (logical routes), place_experts\n  (the EPLB remap and load record, the shared column in the layer's expert\n  layout) and apply(topk_weights, topk_ids, ..., x_scale). Rows are placed\n  after every gather: a gathered row picks the same EPLB replica on every\n  rank, and the legacy layout's prefilled shared ids are re-marked for the\n  rows' gathered positions (reassign_gathered_shared_ids).\n- The DP gather, the PCP gather (ATOM_PCP_MOE_MERGE, now inside\n  FusedMoE._run_experts) and the comm-fused DPA gather move hidden states\n  with their top-k weights and ids in one grouped all_gatherv, in the\n  method's RoutedRowsWire (MXFP8 where the experts take it, MXFP4 under\n  ATOM_MORI_FP4_DISPATCH), whose scales reach the experts as x_scale.\n- The EPLB remap, load record and shared-column append are one Triton\n  kernel; the forced-remote replica hash mixes in the DP rank for a rank's\n  own rows.\n- The TP Triton path sorts the routed ids through routing_from_dispatched.\n\nReal row counts:\n- forward_vars[\"batch_info\"] publishes each step's scheduled requests,\n  tokens and draft tokens; Context.scheduled_tokens_gpu points at the\n  pass's entry, read on device so a replayed graph follows its own step.\n  Captures stage their synthetic step's counts.\n- Only a consumer of the pass's whole rows gets the count\n  (pass_scheduled_tokens_gpu); a pass over other rows declares its own\n  (ForwardContext.use_pass_rows): V4.1's decoder over a prefill's tails\n  (ReplayPlan.filled_gpu / finishing_gpu). TBO micro-batches take theirs,\n  clamped to their rows.\n- The count reaches every routing kernel (num_valid_rows), fused_moe\n  (num_local_tokens) and the Triton experts (gate_valid).\n- Removes the DP pad-row mask (step_pad_rows, ATOM_MEGA_MASK_PAD_ROWS,\n  zero_pad_rows_); MegaMoE asks its combine to skip -1 slots.\n\nAlso: MoRI v1 decode launch geometry by token count; a PCP + DP-attention\nrefusal reworded; dead code removed (triton_kernel_moe_forward,\npcp_allgather_rankmajor); V4.1 CI and docs on the FP8 KV cache; the\nKimi-K2.7-Code-MXFP4 CI cases removed.\n\n* test: skip the routed-rows gather tests without aiter\n\n* fix(vllm-plugin): port V4.1's FP8-pool attention into the plugin's copy\n\n* fix(dsv4-mono): give the mono DSpark proposer's passes the draft row count",
          "timestamp": "2026-10-26T15:48:46Z",
          "url": "https://github.com/ROCm/ATOM/commit/e893780f46331de3821aa7872b44501c45d890be"
        },
        "date": 1793038118946,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/40358287266 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610261558 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.0 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.9052,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/40358287266 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610261558 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1751 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zhangxinyuanliuhengyu",
            "username": "zhangxinyuanliuhengyu",
            "email": "xinyuazh@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "fbb82673e666e4d5138c2ab622d2b28b5781224b",
          "message": "fix(sglang): avoid HIP segfault in xgrammar json_object bitmask (#2676)\n\n* fix(sglang): avoid HIP segfault in xgrammar json_object bitmask\n\nDefault xgrammar on ROCm applies the vocab mask through sgl_kernel's CUDA bitmask kernel, which kills the server for response_format json_object. Route that HIP binding to a Torch GPU masked_fill.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(sglang): use modern typing for xgrammar HIP bitmask patch\n\nSatisfy Pre Checkin Ruff (UP035/UP045/UP007/UP006) on the new plugin file.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(sglang): address xgrammar HIP bitmask review feedback\n\nMask logits beyond bitmask coverage, rename the disable env to TORCH (keep TRITON alias), and move the unit test under tests/ so Pre Checkin runs it.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* test(sglang): keep xgrammar HIP bitmask tests under tests/plugin\n\nPlugin tests stay in tests/plugin even though Pre Checkin ignores that tree.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(sglang): use the xgrammar Torch bitmask only when sgl_kernel lacks the device arch\n\nThe release image's sgl_kernel is gfx950-only, so MI308X SIGSEGVs. Keep the native kernel when common_ops.so already contains this GPU, and register the disable flag in envs.py.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(sglang): unblock MiniMax refusal and V4 fp4_decode_topk on the plugin metadata\n\nSGLang calls the one-arg _config_refusal from #2479, and it builds the generic AttentionMetaData, which did not have the FP4 decode top-k buffer #2572 reads.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(sglang): set fp4_decode_topk on the V4 plugin metadata\n\nKeep atom/utils/forward_context.py unchanged. The SGLang bridge publishes generic AttentionMetaData, so set the buffer there; None still uses indexer.topk.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(sglang): publish V4 decode split plans on plugin metadata\n\nGeneric AttentionMetaData has no split_plan_swa/csa/hca, so fp8 decode\nraises AttributeError. Fill them in the bridge the way the native\nbuilder does.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* revert(sglang): drop the CI accuracy workarounds from the bitmask fix\n\nMiniMax refusal and DeepSeek-V4 metadata patches were only there to\nturn red accuracy jobs green. Keep the xgrammar HIP bitmask stopgap.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-10-27T15:20:58Z",
          "url": "https://github.com/ROCm/ATOM/commit/fbb82673e666e4d5138c2ab622d2b28b5781224b"
        },
        "date": 1793122294815,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.0008,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/40539094122 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610271459 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.0008 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8984,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/40539094122 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610271459 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1592 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Pleaplusone",
            "username": "ganyi1996ppo",
            "email": "ygan@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "646da00fe322d28cb7971082d2a8af6905c57cd8",
          "message": "[GDN][Perf] Build causal_conv1d program map on GPU with Triton (#2773)\n\n* [GDN][Perf] Build causal_conv1d program map on GPU with Triton\n\ncompute_causal_conv1d_metadata copied query_start_loc to the host, built\nthe (sequence, chunk) map with numpy and a per-chunk Python loop, then\ncopied it back, which also forced a device sync every prefill step. A\nTriton kernel now writes the map on the device.\n\nThe conv grid no longer needs the exact chunk count: callers pass a host\ntoken count and the grid is cdiv(num_tokens, BLOCK_M) + num_seqs, with\nsurplus programs reading PAD_SLOT_ID and exiting. causal_conv1d_fn\nrebuilds the map from x.shape[1] when that bound is short, so an\nunder-reporting caller cannot drop chunks, and its metadata=None path\nuses the same kernel instead of the host loop.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* [GDN] Bound conv1d map stores and exit padded programs on any negative id\n\nA num_tokens bound short of the real chunk count let the map kernel write\npast its rows before causal_conv1d_fn rebuilt the map; stores are now\nmasked by num_programs. Surplus conv programs carry -1, which the conv\nkernel compared against the configurable pad_slot_id; it now exits on\nany negative sequence id, leaving pad_slot_id to cache slots.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* [GDN] Test that a sufficient conv1d map is reused, not rebuilt\n\nThe exact variant built its map for T tokens while x has T + 5 columns,\nso the launcher rebuilt it and the reuse path went untested. It now\nbuilds for x.shape[1] and fails if causal_conv1d_fn rebuilds.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>\nCo-authored-by: gbyu-amd <Guanbao.Yu@amd.com>",
          "timestamp": "2026-10-28T14:42:09Z",
          "url": "https://github.com/ROCm/ATOM/commit/646da00fe322d28cb7971082d2a8af6905c57cd8"
        },
        "date": 1793210789729,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/40724005038 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610281502 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/40724005038 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610281502 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1569 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ce46c7c8dbe1ff3066c09b6dd9958d8856879dfd",
          "message": "fix(plugin): green the vLLM 0.31 plugin CI cells; V4-Flash and GLM-5.2 on Model Runner V2 (#2818)\n\n* fix(plugin): build the reused TP communicator with aiter's own __init__\n\nReusedPyNcclCudaCommunicator copied CudaCommunicator.__init__ by hand to avoid\na second ncclCommInitRank, so every field aiter adds is missing on it. aiter\nnow reads self.gluon_ar_plain in all_reduce, and every vLLM-plugin run dies at\nengine init with AttributeError.\n\nBuild a plain CudaCommunicator instead, handing it vLLM's PyNccl communicator\nin place of the one its __init__ would create. aiter then sets every field it\nreads (Gluon all-reduce, ownership, all2all state) and RCCL still inits no\nduplicate communicator; a check fails loudly if aiter ever builds its own.\n\n* fix(deepseek_v2): set pcp_split only on an installed ATOM context\n\n#2725 writes get_forward_context().context.pcp_split on every forward, but\nthe vLLM plugin installs no ATOM context, so every DeepSeek-V2-family model\non the plugin (GLM-5.2 in CI) dies on its first forward with\n'NoneType' object has no attribute 'pcp_split'. The plugin runs no PCP and\nthe readers short-circuit on PCP being off, so the flag is only needed where\nthe context exists.\n\n* fix(plugin): accept reduce_results in the vLLM GDN subclasses\n\n#2520 made the Qwen3.5 decoder layer pass reduce_results to its\nGatedDeltaNet, so the norm after it can fuse the TP all-reduce. The\nplugin swaps that class for Qwen3_5GatedDeltaNetVllm, whose __init__\nspelled out the old signature, and model construction failed:\n\n    TypeError: Qwen3_5GatedDeltaNetVllm.__init__() got an unexpected\n    keyword argument 'reduce_results'\n\nAccept it and pass it through. allreduce_norm_fusion_enabled() keeps the\nfusion off in plugin mode, so the plugin layer passes True and computes\nwhat it did before #2520. Qwen3NextGatedDeltaNetVllm narrowed its\nparent's signature the same way; the Qwen3-Next layer does not pass the\nargument today, so it is aligned before it does.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(plugin): carry V4.1's MX scale across the capture break as bytes\n\nvLLM's eager_break_during_capture weak-refs every argument of the call it\nbreaks out through torch.ops._C.weak_ref_tensor, a stable-ABI op that\naccepts the fp8 e4m3/e5m2 family but not float8_e8m0fnu. Since the HIP\nMega-MHC norm became the default (#2568) it hands QKV an e8m0 MX scale,\nand graph capture of the V4.1 plugin cell failed:\n\n    Not yet supported ScalarType 44, please file an issue ...\n\n_forward now passes an e8m0 scale as a uint8 view of the same storage,\nwith its dtype as a non-tensor keyword, and _attend_block views it back.\nThe weak ref still points at the caller's buffer on every replay.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(docker): backport vLLM's Kimi-K3 KDA autotune key fix\n\nThe base image moved from Triton 3.7.0 to 3.8.0 between the 10-13 and\n10-25 nightlies. 3.8 checks autotune keys against the kernel's arguments\nat decoration time, and the pinned vLLM (db9527a46) keys\nchunk_kda_fwd_kernel_intra_sub_chunk on NC, which is not one. Importing\nvllm.models.kimi_k3 raised, and model inspection failed for every\nKimi-K3 deployment:\n\n    ValueError: key contains names that are not kernel arguments: NC.\n\nvllm-project/vllm#60446 (fc3931739) drops NC from the key, upstream on\n10-09 but after the pinned commit. Apply it as a patch on top of the\npinned commit. A scan of every @triton.autotune in the image's vLLM finds\nno other key naming a non-argument.\n\nThe PR job reuses the nightly vLLM image unless the vLLM commit or the\nATOM base recipe changes, so a change to the vLLM recipe or its patches\nwas never built by its own PR. Rebuild the vLLM image when either changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(plugin): serve DeepSeek-V4 under vLLM's Model Runner V2\n\nvLLM runs DeepseekV4ForCausalLM on V1 on ROCm; with\nVLLM_USE_V2_MODEL_RUNNER=1 the V4 cell died in V2's kernel warmup:\n\n    RuntimeError: DeepSeek-V4 request(s) resumed at chunk_start [2, 2, ...]\n    into a fresh slot, but no state checkpoint path is bound\n\nThe state-slot hooks were V1's alone. V2 has no _update_states; it drops\nfinished and preempted requests in finish_requests, which execute_model\ncalls first. Hook that method on V2 (the same body as V1's\n_update_states hook) and initialize_kv_cache on every runner class, so\nslots come back and the checkpoint groups get their ids. Without this,\nslots would run out after max_num_seqs requests.\n\nV2's kernel warmup also schedules real-looking requests. Their prefill\nwas built before the forward bound the proxy cache, so it took no slots\nand the following decode found them fresh at chunk_start 2. The metadata\nbuilder now binds from the proxy, as V4.1's does, with the arguments the\nwrapper's forward would pass. V1 is unchanged: its dummy runs carry no\nrequest ids, so they still take throwaway arange slots after the bind.\n\nPrefix caching (state-checkpoint stores run from V1's _model_forward) and\nthe MTP draft (a V1 get_kv_cache_spec hook, and V2 sizing the drafter's\nhidden buffer from the class) still hook V1 alone; under V2 they are\nrefused at model construction instead of served wrong.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* ci(plugin): run the V4-Flash and GLM-5.2 cells on Model Runner V2\n\nvLLM keeps DeepseekV4ForCausalLM and GlmMoeDsaForCausalLM on V1 on ROCm\n(ROCM_DEFAULT_MRV1_ARCHITECTURES) unless VLLM_USE_V2_MODEL_RUNNER is set,\nso no PR cell ran either model on V2; the other four cells already select\nV2 by default. Set it on both cells. GLM-5.2 needs no code change for V2;\nDeepSeek-V4 needs the previous commit.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: XiaobingZhang <xiaobingzhangupc@gmail.com>\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-29T16:43:19Z",
          "url": "https://github.com/ROCm/ATOM/commit/ce46c7c8dbe1ff3066c09b6dd9958d8856879dfd"
        },
        "date": 1793297211311,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/40909647683 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610291449 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.906,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/40909647683 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610291449 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1615 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "jhchouuu",
            "username": "jhchouuu",
            "email": "jiahzhou@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "0e71a52733c6645b4ca4bb4097ae2c9401e43b34",
          "message": "feat(moe): build MegaMoE from an aiter MegaMoERecipe (with the stage1/stage2 switches) (#2765)\n\n* feat(moe): map mega stage1/stage2_fused to aiter, add decode combine quant\n\n* feat(moe): build MegaMoE from an aiter MegaMoERecipe\n\nOn an aiter that has MegaMoERecipe (ROCm/aiter#6430), init_mega_transport\nhands aiter a recipe instead of the stage flags: ATOM still picks the dispatch,\nthe combine and the wires from ATOM_MEGA_STAGE1_FUSED / ATOM_MEGA_STAGE2_FUSED /\nMEGA_DISPATCH_WIRE / ATOM_MEGA_COMBINE_WIRE, the layer supplies the expert\nGEMM, and whether the pairing can run is aiter's to say.\n\n- The shared instance is keyed by (recipe, geometry).\n- The communicator is sized by MegaMoEGfx1250.required_vmm_bytes(recipe,\n  geometry) -- the arena exactly -- plus the granule the DevComm created right\n  after takes.\n- It is built with MegaMoEGfx1250.from_recipe, and the log and the per-layer\n  recipe check read mega.recipe.\n- Each step names its combine as a wire (combine_wire=bf16|fp8|fp4);\n  combine_quant_for_step is now combine_wire_for_step.\n\nAn aiter without MegaMoERecipe keeps the flag path as it was. The Triton\nexperts path still drives MegaMoE's _dispatch/_combine, which aiter keeps.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* refactor(moe): MegaMoE borrows the EP all2all manager's cco communicator\n\naiter's MoriV2All2AllManager (ROCm/aiter#6618) owns the EP group's cco\ncommunicator and lends it through get_or_create_cco_communicator(). MegaMoE\nnow takes it from there instead of creating and caching one of its own:\n\n- make_mori_v2_prepare_finalize hands the all2all manager to\n  MoriV2PrepareAndFinalize, which passes it to init_mega_transport.\n- The capacity is asked for in full before the communicator exists: the\n  arena's required_vmm_bytes() plus the DevComm's granule.\n- The communicator cannot grow, so it serves the first MegaMoE; a second,\n  differently shaped one, or one on an aiter whose manager lends none, gets\n  its own as before (with a warning in the first case).\n- close_mega_transports() closes every MegaMoE; ModelRunner.exit calls it\n  before destroy_dist_env(), so the arenas go before the manager destroys\n  the communicator.\n\nThe recipe is built with aiter's nested ExpertComputeConfig, and the per-layer\nrecipe check and the creation log read it from recipe.compute.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* fix(moe): MegaMoE takes the MoRI v2 manager, closes cleanly; drop the v2 gather path\n\n- ATOM_MORI_V2 asks for the \"mori_v2\" all2all manager before anything reads\n  .all2all_manager, so MegaMoE borrows its cco communicator; an aiter without\n  that manager keeps the default one.\n- Communicators ATOM creates for MegaMoE itself are destroyed after the\n  MegaMoE instances close; every close is attempted, and destroy_dist_env()\n  runs even if one fails.\n- Remove the unreachable v2 gather transport (init_mori_v2_op and its\n  prepare/finalize); fix the stale weight-check message.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* fix(moe): Triton experts branch passes _recv_bound only the arena rows\n\n- MoriV2ModularKernel's triton_experts branch called _recv_bound with\n  (topk_ids, arena_rows) and raised TypeError on its first forward.\n- tests/model_ops/test_mori_v2_triton_experts.py drives that branch with\n  MegaMoE and triton_mega_moe stand-ins, no GPU.\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* fix(moe): MegaMoE review follow-ups\n\n- Layers share one MegaMoE by recipe and geometry; a layer with other Situv2 betas is refused\n- The borrowed communicator is tracked explicitly; each DevComm closes before its communicator, in a documented order\n- Ranks with different MegaMoE settings are refused at the first build\n- Combine-wire support is left to aiter; recipe kinds compare as enum members\n- The MegaMoE tests cover the recipe path and teardown, and run without aiter; the DeepSeek-V4 log example matches the new format\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* fix(moe): MegaMoE communicators, settings check order, exit teardown\n\n- Each MegaMoE that cannot borrow the manager's communicator gets its own\n- The EP-rank settings check now includes the gate mode and runs before the recipe is built\n- ModelRunner.exit releases the dist env, CUDA graphs, KV cache and model even when a MegaMoE close fails\n- Tests cover the production communicator path, the check order and the exit teardown\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* refactor(moe): call the MoRI v2 all2all manager directly\n\n- moe.py asks the EP device communicator for the \"mori_v2\" manager directly; mori_v2_all2all_manager is gone\n- MegaMoE borrows the manager's cco communicator without probing for the method\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n* refactor(moe): drop the pre-recipe aiter path\n\n- MegaMoE is built from a recipe only; the stage-flag path and the per-token VMM fallback are gone\n- The default bf16 combine wire is passed once\n- The Situv2 betas check compares what ATOM built with\n\nCo-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: yanboshao <yashao@amd.com>\nCo-authored-by: Claude Opus 5.5 (1M context) <noreply@anthropic.com>\nCo-authored-by: JiaoliangYu <Jiaoliang.Yu@amd.com>",
          "timestamp": "2026-10-30T15:41:25Z",
          "url": "https://github.com/ROCm/ATOM/commit/0e71a52733c6645b4ca4bb4097ae2c9401e43b34"
        },
        "date": 1793379241111,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41087969083 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610301458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8908,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41087969083 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610301458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1357 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "honglie",
            "username": "yhl-amd",
            "email": "hyi@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "43eed2fde149e0d2e8986964af46fe1a02ff52ca",
          "message": "fix(dp): preserve prefill alignment with capped pending probes (#2727)\n\n* fix(dp): preserve prefill alignment with capped pending probes\n\n* fix(dp): keep the cost gate on; never release an unaligned group on stall\n\nThe regression comes from the stall bound, not the cost gate: under\nclosed-loop concurrency capped pending-token probes stay flat while\ndecoding peers wait for their next request, so stall fired 218 times\nunaligned in CI versus 5 cost releases.\n\nRestore ATOM_PREFILL_DELAYER_COST_GATE=1 as the default and drop the\nstall release from the alignment gate. Unaligned groups now release\nonly on the cost gate or a must-fire bound; aligned groups keep the\nfill/stall behavior.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(dp): keep the prefill-delayer cost gate opt-in\n\nA/B on 8k1k c128 DPA (same node and image): main 2452 tok/s, cost gate\non with the unaligned stall release removed 2578 (26 cost releases),\ncost gate off 2811. The cost releases still fragment prefills, so the\nmeasured policy stays opt-in (ATOM_PREFILL_DELAYER_COST_GATE=1). The\nstall bound still never releases an unaligned group.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(dp): restart the delayer stall count on real work changes\n\nReview follow-up. The stall bound watched the capped pending-token sum,\nwhich stays flat while a decoding peer finishes a request and receives\nits next one. Instead of disabling stall for unaligned groups, restart\nthe count whenever a rank turns (non-)prefillable or a request arrives\nanywhere in the group (new SUM slot for arrived_requests). Unaligned\ngroups with no traffic coming (concurrency below dp_size) release after\nstall_ticks again rather than ttft_max_ticks, and ticks held unaligned\nno longer count toward an aligned stall release.\n\nKV-high now counts any rank with waiting work, so a rank whose head\ncannot allocate KV no longer hides the pressure that keeps the group\nunaligned. Docs state the default unaligned release bounds.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(dp): count KV-blocked ranks as aligned; track stall in decode window\n\nA rank with waiting requests whose head cannot be admitted (no KV,\nmax_num_seqs full, remote KV pending) is no straggler: only its own\ndecode completions free what it needs. Reduce these ranks as their own\ncount (slot 9) and let the alignment gate wait only on ranks that lack\nprefill and could take some (n_prefillable + n_blocked < dp_size).\nkv_high goes back to prefillable ranks only, so a KV-full blocked rank\nno longer releases the group on every tick.\n\nArrivals and work changes inside the decode-protection window now\nrestart the stall count instead of being dropped.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(dp): hold an unaligned group for stragglers that complete in time\n\nAt 8k/1k c128 the stall restart alone still fragments prefills (2402 vs\n2477 tok/s on main): a straggler holding 16 decodes frees a slot only\nevery ~60 ticks, and the group often stays quiet for stall_ticks\nmeanwhile. Each rank without prefill or waiting work now reports\nwhether its soonest decode completion (fewest tokens left to\nmax_tokens, an upper bound on steps) falls past the hold's remaining\nTTFT budget. Stall releases an unaligned group only when such an\nunreachable rank exists (idle ranks at low concurrency, or decodes too\nlong to finish in time); otherwise the group waits for alignment,\nbounded by ttft_max_ticks.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(dp): gate the cost gate on unreachable stragglers; default it on\n\nThe cost gate's c128 loss (2578 vs 2810 tok/s) came from releasing\nwhile a straggler was about to complete a decode. It now judges only a\nwait for a rank that cannot align before the TTFT bound, like the stall\nrelease, and goes back to on by default: at 8k/1k DPA it keeps c128 at\n2904 tok/s (main 2477) and brings c8 / c4 mean TTFT back to main's\n(1209 / 1147 ms vs 1197 / 1118; 1311 / 1250 with the gate off).\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(dp): keep blocked ranks' pending out of the fill; steps under MTP\n\nA blocked rank counts toward alignment but cannot admit its pending\ntokens, so they no longer enter G_pending: otherwise an aligned group\nwith a blocked rank fired `fill` every tick on a tiny forward.\n\nnext_completion_steps divides the fewest tokens left by the tokens a\nstep can accept (1 + mtp_k), so a speculative-decode straggler is not\ntaken for unreachable. Tests cover the scheduler side.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(dp): count draft tokens only where this engine verifies them\n\nUnder PP the engine drafts for handoff and verifies none, so a decode\nadvances one token a step: next_completion_steps divides by\n1 + mtp_k only with spec_decode_local. Drop the max_num_seqs claim from\nthe blocked-rank wording (_can_admit_head_prefill does not check it)\nand qualify the scheduling-guide paragraph the way STALL_TICKS is.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-31T13:44:27Z",
          "url": "https://github.com/ROCm/ATOM/commit/43eed2fde149e0d2e8986964af46fe1a02ff52ca"
        },
        "date": 1793466092818,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41218363316 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202610311450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9484 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8969,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41218363316 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202610311450 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1713 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lingpeng Jin",
            "username": "valarLip",
            "email": "103567126+valarLip@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "99ebf633ac7a327c54282c3b244ea8519f3eef29",
          "message": "feat(mono): shared DSA indexer mono launch; Kimi-K3 mono to 64 rows, plain decode and ReplaySSM (#2871)\n\nShared DSA indexer (atom/mono/dsa_indexer/): one FlyDSL launch per DSA layer\nat decode for wq_b, the index-cache writer (NoPE or the fused RoPE writer),\nFP8 scoring and the exact top-K selection to the MLA's KV slots, with a\ndistributed radix selection over the TP ranks under DCP or without it\n(replicated cache). Models are routed through one opaque op by a wrapper,\nrefused before routing when the kernel cannot serve them. GLM-5.2 is\nregistered; deepseek_v2 folds the indexer's wk / weights_proj into\nfused_qkv_a_proj when the attention is not quantized.\n\nKimi-K3 mono: K1 / K2 up to 64 rows (16-row token groups), plain decode and\nuniform verify, with or without ReplaySSM; the bf16 GEMV moves to\natom/mono/device/gemv.py.\n\nShared runtime: uncached step scratch and peer buffers, lean rebuild of a\nspilled width, shared device helpers. Also: get_dcp_group reuses the TP\ncoordinator when the groups match, one-thread OpenMP teams for loader\nthreads, quant_spec.effective_layer_quant, a dense DSpark draft owns KV rows\nbut no index-key slices.",
          "timestamp": "2026-11-01T15:52:44Z",
          "url": "https://github.com/ROCm/ATOM/commit/99ebf633ac7a327c54282c3b244ea8519f3eef29"
        },
        "date": 1793552837965,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41324946066 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611011456 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8923,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41324946066 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611011456 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1312 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Chaitanya Sri Krishna Lolla",
            "username": "lcskrishna",
            "email": "lollachaitanya@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "974414f16f85a26c0e051344b5093f300f25a59a",
          "message": "[ATOMesh][DI][CI] Enable WideEP with MoRI V1LL with DSV3 & Kimi K2.5 MXFP4 (#2817)\n\n* Enable InternodeV1LL low latency and WideEP tests\n\nSigned-off-by: lcskrishna <lollachaitanya@gmail.com>\n\n* avoid multinode timeout for single node\n\nSigned-off-by: lcskrishna <lollachaitanya@gmail.com>\n\n* Idle ranks past the PD node layout; host proxy only for spanning EP workers\n\npd_server_atom.sh: in the per-worker node layout, a rank past the nodes the layout needs exits 0 as idle, as the aggregated branch does, instead of starting a decode server for a worker that does not exist. MORI_ENABLE_HOST_PROXY defaults to 1 only on a node whose role's worker spans nodes and runs expert parallel; a one-node worker's EP runs IntraNode and keeps MoRI's default. A cell's own setting still wins.\n\nSigned-off-by: lcskrishna <lollachaitanya@gmail.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nSigned-off-by: lcskrishna <lollachaitanya@gmail.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-11-02T12:42:59Z",
          "url": "https://github.com/ROCm/ATOM/commit/974414f16f85a26c0e051344b5093f300f25a59a"
        },
        "date": 1793638684997,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41479235946 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611021458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9484 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8976,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41479235946 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611021458 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1645 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "la",
            "username": "junhaha666",
            "email": "junchen2@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "58ba50180312cc2ba57f8c21d28598352db1a561",
          "message": "fix(dsv41): add 5, 6, 7, 12 to the default decoder request graph sizes (#2951)\n\n* fix(dsv41): record decoder request graphs at every capture size up to 16\n\nA prefill step lays the V4.1 decoder tail out for the step's running_bs,\nand ForwardMode.decide rounds the DP group's batch up the cudagraph\ncapture ladder to get it. The decoder therefore only ever runs at a\ncapture size, but ATOM_DECODER_GRAPH_SIZES defaulted to a fixed\n1,2,3,4,8,16: on the recipes' ladder (1..8, 12, 16, 24, ...) steps that\nsettled on 5, 6, 7 or 12 requests ran the whole decoder eagerly.\n\nUnset, ATOM_DECODER_GRAPH_SIZES now records every capture size up to 16\n(decoder_buckets.decoder_graph_sizes), e.g. 1..8, 12, 16. An explicit\nlist is honored as before, and an empty one still records nothing.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(dsv41): just add 5, 6, 7, 12 to the default decoder graph sizes\n\nDrop the capture-ladder-derived default (and its helper module and tests)\nin favor of the minimal change: ATOM_DECODER_GRAPH_SIZES defaults to\n1,2,3,4,5,6,7,8,12,16, the usual cudagraph capture ladder up to 16.\nForwardMode.decide rounds a step's batch up that ladder, so without 5, 6,\n7 and 12 steps of 5-7 and 9-12 requests ran the decoder eagerly.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-03T16:26:09Z",
          "url": "https://github.com/ROCm/ATOM/commit/58ba50180312cc2ba57f8c21d28598352db1a561"
        },
        "date": 1793729840887,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41671740285 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611031701 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9424 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8931,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41671740285 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611031701 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1061 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Zhu Jiale",
            "username": "zovonoir",
            "email": "69138280+zovonoir@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "083891e93ec6293f0c8f687a86f7b46388f1a423",
          "message": "perf(sglang): aiter FlyDSL QSA sparse attention for Qwen3.8-Flash-Next eager prefill (#2653)\n\n* perf(sglang): run Qwen3.8-Flash-Next eager prefill QSA attention with aiter FlyDSL\n\nBehind ATOM_QSA_FLYDSL_ATTN=1 (default off), SGLang-ATOM eager prefill calls\naiter's qsa_sparse_attention_flydsl (ROCm/aiter#6576) instead of\nqsa_sparse_paged_gqa. The plugin records host query/seq lengths, and for\nprefixed requests the flat cache rows of each full context, which are gathered\ninto contiguous K/V. Selections are padded with -1 to the next width the kernel\naccepts. Decode, verify, draft and graph capture keep the native kernel.\nATOM_QSA_FLYDSL_ATTN_CHECK=1 also runs the native kernel and logs the\nper-layer difference.\n\n* chore(qwen4_exp): drop the ATOM_QSA_FLYDSL_ATTN_CHECK numerics check\n\nThe check mode ran the native QSA kernel next to the FlyDSL one and logged\nthe per-layer difference. It was used to validate the FlyDSL path and is not\nmeant to land; feddb037d keeps it for reference.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(qwen4_exp): keep the native QSA kernel for budgets, FP8 KV and archs FlyDSL cannot serve\n\n- Take the FlyDSL path only for compression ratio 4 and a budget of\n  1024 / 2048 / 3072 / 4096. Padding a selection laid out for another\n  budget moves the causal tail, and the kernel reads it at the wrong column.\n- Fall back when the KV cache is quantized: the prefixed path gathers raw\n  cache rows and the kernel accepts BF16 only.\n- Fall back on anything but gfx942, where aiter's entry raises.\n\nAddresses the review threads on #2653.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(qwen4_exp): fall back before aiter's 2**31-byte selection limit; tighten FlyDSL gate tests\n\n- A padded selection of 2**31 bytes or more (e.g. a 131072-row eager\n  prefill at budget 4096) makes aiter raise; keep the native kernel there.\n- Gate tests no longer reach the real CUDA capture query, exercise padding\n  with a genuinely short selection (width 11 -> 1027, -1 fill checked),\n  and cover the byte limit.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* test(qwen4_exp): cover the FlyDSL prefill context gather and its batch fallbacks\n\n- test_mixed_prefix_batch_gathers_full_contexts: a prefixed / fresh / prefixed\n  batch with unequal lengths on non-consecutive pages crossing page\n  boundaries. _flydsl_prefill_layout must return every request's full context\n  rows in request-major order, and _flydsl_attention must hand the kernel\n  exactly those K/V rows with the per-request query and prefix lengths.\n- tests/plugin/test_sglang_qwen4_exp_graph_padding.py: _flydsl_prefill_layout\n  returns no context rows for an unprefixed batch, and (None, None) for padded\n  tokens, partial batches, missing host lengths and an extend longer than its\n  sequence.\n\n* fix(qwen4_exp): import FlyDSL QSA prefill from aiter.ops.qsa\n\nROCm/aiter#6576 renamed the prefill attention\n(aiter.ops.flydsl.kernels.qsa.attention.qsa_sparse_attention_flydsl ->\naiter.ops.flydsl.qsa_sparse_prefill.flydsl_qsa_sparse_prefill) and added\naiter.ops.qsa.qsa_sparse_prefill as the entry for consumers, same\nsignature. With ATOM_QSA_FLYDSL_ATTN=1 the old import raised\nModuleNotFoundError at the first eager prefill, so a server on aiter with\nthe current #6576 could not start. Import the aiter.ops.qsa entry.\n\n---------\n\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-11-04T15:02:36Z",
          "url": "https://github.com/ROCm/ATOM/commit/083891e93ec6293f0c8f687a86f7b46388f1a423"
        },
        "date": 1793810681309,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9439,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41864849595 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611041513 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9409 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8976,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/41864849595 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611041513 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1721 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "IvanShan177",
            "username": "IvanShan177",
            "email": "ivans@neuro-spark.ai"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "76cd90aa1c74113e09f77c7e3bf09ff1bf815e39",
          "message": "[Kimi-K3] Keep image alpha for processors that fill transparent backgrounds (#3002)\n\n* [Kimi-K3] Keep image alpha for processors that fill transparent backgrounds\n\n`load_image` converted every image to RGB, which composites transparent\npixels on black: dark content on a transparent background (text, diagrams,\nlogos) disappears before the model sees it. The Kimi-K3 processor has its own\ntransparent-background fill (a configured chessboard) but only applies it to\nRGBA input, so it never ran.\n\n`load_image` / `MediaLoader.load_image` take `keep_alpha` (default False), which\nkeeps transparent images (alpha band or palette transparency) as RGBA.\n`prepare_multimodal_inputs` requests it when the model's input builder declares\n`keeps_alpha`; the Kimi-K3 builder does. Every other model and every opaque\nimage is unchanged.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* [Kimi-K3] Address review: one load path, keep alpha only when it is used\n\n- keep_alpha is threaded through load_multimodal_data / MediaLoader.load\n  instead of a second image loop in prepare_multimodal_inputs. It is passed\n  to image loads only when requested, so a loader that overrides `load`\n  without it still serves every other request.\n- An image is kept as RGBA only when some pixel is not fully opaque: an\n  alpha band (or palette transparency) that is all 255 now returns RGB.\n  Tests cover the opaque RGBA case and the threaded flag.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* [Kimi-K3] Address review: the loader keeps the decoded mode, processors convert\n\nload_image no longer converts to RGB; each model's processor owns color\nconversion (DeepSeek-V4.1 converts explicitly, Qwen and MiniMax-M3 through\ndo_convert_rgb, Kimi-K3's processor fills transparent backgrounds itself).\nThis drops keep_alpha, keeps_alpha and the load() shim. The tests move into\ntest_multimodal_inputs.py and compare against the Kimi-K3 checkpoint\nprocessor when ATOM_KIMI_K3_REFERENCE is set.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-05T16:38:57Z",
          "url": "https://github.com/ROCm/ATOM/commit/76cd90aa1c74113e09f77c7e3bf09ff1bf815e39"
        },
        "date": 1793897757616,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/42062283041 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611051503 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8939,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/42062283041 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611051503 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1585 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "honglie",
            "username": "yhl-amd",
            "email": "hyi@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "6d22f7dbfda7d759135cc07e20b3bcbe16cc4515",
          "message": "fix(moe): drop the missing-route clear from comm-fused MoE (#3075)\n\nSince routing moved before the gather, comm-fused MoE passed\n`routes_may_be_missing=True` on every call, so the runtime cleared the\nroute scratch of the whole bucket before every MoE layer of every\nprefill.\n\nThe routes that go missing here are whole rows -- DPA pad rows and rows\npast `scheduled_tokens_gpu`, every top-k slot at expert -1. The runtime\nreduces each row's slots into that row alone and those rows are dropped,\nso their unwritten scratch never reaches a real row. Stop requesting the\nclear.\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-06T15:53:24Z",
          "url": "https://github.com/ROCm/ATOM/commit/6d22f7dbfda7d759135cc07e20b3bcbe16cc4515"
        },
        "date": 1793991466433,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9424,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/42250140200 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611061502 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9401 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/42250140200 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611061502 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1607 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "rdoshi-amd",
            "username": "rdoshi-amd",
            "email": "rohan.doshi@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "5b4fbfdec4b199f64922cae39967d02814e6b858",
          "message": "[DeepSeek-V4.1] High-interactivity monokernel decode for DeepSeek-V4.1-Flash on MI355X (TP4, DSpark) (#3091)\n\n* DeepSeek-V4.1: high-interactivity monokernels, on by default where they serve\n\nA monokernel decode path for DeepSeek-V4.1-Flash on MI355X (gfx950) at\nTP4 with DSpark. Each decoder layer runs as one persistent FlyDSL\nlaunch, and consecutive layers are chained: a layer pushes its MoE\npartials and the next one sums them. The verify head (with sampling),\nthe DSpark draft's context write and its block draft also run on the\npath. The kernels use dual-copy mailboxes per I/O die, uncached scratch\nand symmetric peer memory on atom.mono's HIP wrapper. They run on\nATOM's own storage, in place:\n\n- the KV pool: the compressed KV, the FP4 index keys and the\n  compressor state are read and written where ATOM keeps them, through\n  the step's block table. Every store is masked by its row's liveness,\n  so a padded request or a band's dead slot writes nothing. Only the\n  window rings are imported and exported each step.\n- the weights: packed from ATOM's loaded tensors. The routed experts,\n  their E8M0 scales (aiter's shuffle_scale order) and the plain tensors\n  are read in place.\n- the token embedding: each id's row is read from the rank that holds\n  its shard (exported once at load, checked against ATOM's lookup).\n- RoPE: ATOM's bf16 cos / sin caches.\n\natom/models/deepseek_v41/mono/hi holds the hi runtime:\n- the V4.1 recipe and schedules (frozen MI355X / TP4 tables, the Linear\n  prefetch fits included);\n- the gfx950 blocks and device code;\n- the planner, emitter and runtime.\nIt builds at load, compile-only (no device needed to build), from\nFlyDSL's disk cache. Like the other vendored FlyDSL kernel sources, the\npackage is exempt from ruff / black (pyproject.toml).\natom/mono/runtime/srcloc.py captures FlyDSL's source locations at a\nfraction of FlyDSL's own cost, around a build's trace only.\n\nThe hook (install_mono_decode) is spread over these modules:\n- hi_runner: the layers and a step: the request words, the ring bridge\n  (hi_bridge), the pointers bound to ATOM's storage.\n- hi_draft: the DSpark context write and the block draft.\n- hi_weights: the packs from ATOM's tensors.\n- hi_compose: the programs.\n- round/: the decode-round hooks: the lean host prep, the device-side\n  round advance with its fused prologue, the verdict / Engram commit /\n  DSpark anchors inside the target graph, and the remote embedding\n  reads.\nA decode step the hook does not serve runs on ATOM's K1 / K2, built on\nthe first such step.\n\nATOM_DSV41_MONO_HI:\n- \"auto\" (default): on for exactly the supported deployment, which is\n  - MI355X with every CU, TP4, no DP attention;\n  - bf16 KV with the FP4 index cache, ATOM's 128-token V4.1 KV page;\n  - DSpark with 5 drafts;\n  - ATOM's Engram runtime on UVA host shards with overlap staging;\n  - the packed H2D publications, no KV transfer, FlyDSL.\n  Any other deployment keeps ATOM's mono decode and logs one info line.\n- \"1\": forces it.\n- \"0\": turns it off.\nThe programs' context bucket is 1 Mi tokens; a longer --max-model-len\nkeeps ATOM's mono decode. The decision reads only the settled\nconfiguration and device properties; nothing of the hi path is imported\notherwise. The builds use FlyDSL's disk cache, which also holds the\nLinear fits derived where the frozen table does not apply. hi_contract\nchecks the programs' hand-offs and memory model without a GPU.\n\nEngine hooks: opt-in extension points a model can serve parts of a step\nfrom. A model that offers none runs exactly as before.\n- ModelRunner: a model-side verify head. A speculative verify's ids\n  come from the model's own head instead of logits (greedy, sampled\n  rows it draws itself, forced acceptance), its verdict in one launch,\n  with no TP broadcast of the ids. Steps that read logits keep the\n  logits path.\n- ModelRunner: a model's decode round (decode_round). It is called\n  - in prepare_input_ids;\n  - at the deferred ids fill and at the staging mark;\n  - after the target's launch and after the rejection sampler;\n  - once the H2D publications are set up.\n- DeepseekV41MetadataBuilder.decode_round: a lean step's layout (no\n  compress plans, no step planners), and committed before the\n  speculative commit.\n- PagedAttentionCache.prepare_state: takes a device-round step without\n  its probe.\n- DSparkProposer: skips its context-KV write and its anchor staging\n  when the model did them (anchors_staged).\n- PackedCopy: a host-arena read and a deferred scatter.\n- EngramStaging.lookup_served: a step whose model looks the rows up\n  itself only advances the cursor.\n- V4.1 RoPE: rope_frequencies.\n\nTests are CPU unless noted:\n- the gate on ATOM's own Config of the served command line, and every\n  refusal;\n- the decode-round hooks in forward order;\n- the weights packed from ATOM's tensors against the checkpoint's packs;\n- the programs' contracts (compile-only);\n- the RoPE caches;\n- bands, routing, scratch, and the package's self-containment;\n- the cache bridge and round kernels (test_mono_hi_bridge: Triton\n  interpreter cases, plus GPU cases).\n\n* refactor(deepseek-v4.1): address review of the hi monokernels\n\n- ModelRunner keeps one generic, model-agnostic seam: a model's\n  `verify_head` (before_forward / ids / captured / verdict /\n  ids_identical_on_tp_ranks) beside its `decode_round`. Which verify\n  steps the V4.1 hi head serves (greedy, sampled top-p, forced\n  acceptance; refused with logprobs, structured output, a required\n  channel, relaxed acceptance or context parallelism) moves next to its\n  implementation, `round/verify_head.py` (`HiVerifyHead`). Behaviour is\n  unchanged.\n- The pure-Python logic imports without Triton, AITER or FlyDSL: the\n  layer plan is `hi_plan.py` (out of `hi_bridge`), `hi_compose` no\n  longer imports the bridge, the round package imports its Triton parts\n  lazily, and `rope_args` lives in `hi_weights`. The tests import these\n  directly and skip only where a test needs the dependency; the band\n  plan, program keys, verify-head policy, lean host predicates and RoPE\n  tables now run in a CPU job without them.\n- `set_head_sampling` fills persistent host buffers in place (each\n  request's temperature / top-p on its rows) instead of allocating\n  arrays every sampled step.\n- The hi package docstring names the atom.mono modules it imports.\n- Tuner remnants (`Search`, the `SEARCH` dicts), the DFlash2 conv stage\n  (`blocks/gfx950/conv.py`), unused modules (`stamps`, `lds_dma`,\n  `plan/items`) and unreachable stages, modes and helpers are removed,\n  as is the bridge's compiled-out MXFP8 ring copy (`RING8`). Comments no\n  longer refer to other models, measurements or files outside this\n  repository. The served programs' LLVM IR is unchanged (110 of 110).\n- `srcloc` logs one warning a process when FlyDSL's location capture is\n  not the one it reproduces: the fast capture is skipped and builds take\n  about twice as long; the programs are the same.\n\n* refactor(deepseek-v4.1): one routing decision a step, declared runner hooks\n\n- One declared per-step ownership: AttentionMetaData.served_by_round\n  (RoundService: NONE / FORWARD / LEAN / DEVICE), decided once by the\n  V4.1 metadata builder through the model's decode round\n  (DecodeRound.service: a decode at a served width and bucket, no image\n  rows). The builder, its cache, Engram staging\n  (EngramStep.served_by_round), the DSpark proposer and the hi forward\n  read it; the injected DeepseekV41MetadataBuilder.decode_round,\n  EngramStaging.lookup_served, DSparkProposer.anchors_staged and the\n  context_kv_served / step.device_round sniffing are gone. This fixes two\n  disagreements: Engram staging skipping its lookup on a served-width\n  step whose forward took ATOM's path (image rows, inputs_embeds), and the\n  DSpark context write skipped on a 6-token prefill (the draft read the\n  slot's previous occupant). A routed step whose forward the hi layers\n  cannot run now raises.\n- Declared runner hooks in atom/model_engine/model_hooks.py (VerifyHead,\n  DecodeRound), resolved once at model install into\n  ModelRunner.verify_head / decode_round; verify_token_ids is initialised\n  in __init__; run_model is unsplit, the decode round's after_forward\n  sits right after it in forward; the decode-ids fill is a capability\n  (decode_ids_filler) instead of a bool return.\n- A device-round step's host status is zeros (built as if no draft had\n  been rejected, as its positions are); the ids' TP broadcast is kept on\n  head-served steps.\n- Zero-copy and deferral of packed publications are an explicit opt-in\n  per publication (h2d.HostArenaReader, PublicationGroup.read_host_arena):\n  the hi path opts in only its decode publications, decode steps only,\n  up to 1 MiB. One DeviceAddress / device_address helper on the HIP\n  runtime torch loaded (engram.host_memory), resolved once; the dead\n  device-arena deferral branch is gone; capture state is read once.\n- A lean step skips its compress plans and step planners on\n  served_by_round in begin_step (no {} vs None).\n- \"auto\" falls back instead of failing: hi_gate refuses Triton MoE,\n  two-batch overlap and a geometry other than V4.1-Flash's (vocabulary,\n  norm eps, window, draft taps and stages, Engram n-grams) before\n  anything is built, and a mismatch only the loaded model shows raises\n  MonoUnsupported, which install_mono_decode turns into ATOM's mono\n  decode under \"auto\" (re-raised under \"1\").\n- No lint exemption for the hi package: black and ruff run on it as on\n  the rest of the tree.\n- CLAUDE.md and docs/architecture_guide.md describe the model hooks and\n  the hi path.\n\n* fix(deepseek-v4.1): log the hi path's deployment lines once\n\nThe lines every TP rank would log alike (the gate's and the install\nfallback's \"V4.1 mono hi off\", and the install's own info lines) go\nthrough hi_gate.log_once: rank 0 only. Per-rank lines (the build summary\nwith its rank, the Engram host shard rows and checks, a build that does\nnot fit on one rank) stay per rank.\n\n* refactor(deepseek-v4.1): next ids from the broadcast ids, one HIP loader\n\n- A head-served verify takes each request's next id from the TP-broadcast\n  output ids, as the logits path does: ModelRunner.postprocess gathers\n  them at the head verdict's accepted counts, so the next forward's ids\n  (prev_token_ids) and the drafter's input are rank 0's on every rank.\n  VerifyHead.verdict returns (output ids, verdict); the head's own next\n  ids are gone. The in-graph post-verify no longer stages the DSpark\n  anchors from this rank's picks: the proposer stages them from the\n  broadcast ids on every step (DecodeRound.anchors_staged and its skip\n  in DSparkProposer._stage_anchors are gone). The post-verify keeps the\n  verdict and the Engram cursor commit; committed() now takes the step's\n  in-graph results.\n- Zero-copy decode publications only on steps the hi path serves: the\n  token inputs when the step's requests fit a served width\n  (device_round.may_serve, before the routing decision), the V4.1 step\n  metadata on the routing decision itself (HiRound.service). Decode\n  steps at widths the hi path does not serve copy as before.\n- One HIP loader: atom/utils/hip_runtime.py (the runtime torch loaded,\n  moved from engram.host_memory) is imported by packed_h2d at module\n  level and is hip_ipc.HipRuntime's default library; the hi peer groups\n  and uncached scratch use hip_ipc's module runtime instead of a second\n  HipRuntime.\n- The PackedCopy opt-in tests load packed_h2d under the repo's stubs and\n  run without Triton.\n- hi_gate.log_once logs each line once a process, on rank 0. The\n  checkpoint-shaped refusals in hi_weights (FP8 dense dtype, padding\n  scale code 255, RoPE cache layout) raise MonoUnsupported, so \"auto\"\n  falls back. DecodeRound.service is black-formatted.\n- Tests: the runner test checks the next ids are the broadcast ones; the\n  lean attributes test is behavioural; the old-name scan skips a\n  worktree's .git file; the GPU head-verdict check hands ATOM's\n  rejection sampler logits (it no longer accepts None) and the\n  post-verify check tests the commit's skip, not a removed installer.\n\n* fix(deepseek-v4.1): agreed hi install refusals, device-round slot check\n\n- The hi install's refusals are agreed over the TP group: every check\n  that reads what a rank loaded (hi_runner.check: the geometry and plan,\n  each target layer's and draft stage's FP8 linears, the routed experts'\n  layout and padding codes, the RoPE caches, the verify head, the\n  draft's stages and norms, the token embedding, the Engram host shards\n  and their device read) runs first, before any collective or\n  allocation, and its verdict goes through\n  consensus.tp_uniform_local_validation, so every rank builds or every\n  rank falls back with nothing built, the refusal naming the rank. The\n  checks moved out of the build (HiLayers, _head_tables, bind_draft,\n  use_host_tables, expert_packs -> hi_weights.check_block /\n  check_experts / check_linears). embed_full's checks raise\n  MonoUnsupported; its install runs first in the build, and a read that\n  differs from ATOM's lookup refuses on every rank with the shard moved\n  back into ordinary memory.\n- prepare_device_round_state raises unless the step continues the\n  previous prepared step: the same requests in the same order, none fresh\n  or resuming (a recycled slot fails instead of reading its last\n  tenant's state); it judges the previous step's deferred probe too.\n- tokenIDProcessor holds the decode round (set at install) instead of\n  reading the runner's, so runner doubles need no hook attributes.\n- packed_h2d.device_address serves qwen38's PLE table as well\n  (identity_without_hip keeps its host address where there is no HIP\n  runtime); CLAUDE.md names the hi path's own peer groups and arenas;\n  docstrings point at what exists or drop the reference.\n- Tests: one rank refusing (its own check, another's, any exception)\n  refuses on every rank before anything is built, and through\n  install_mono_decode keeps ATOM's mono path; embed_full.check;\n  check_block refuses each FP8 linear and the padding code; the\n  device-round check in steady state and on recycled, resumed, missing\n  or reordered requests; device_address without a HIP runtime. The\n  EngramStaging source pin of the vLLM copy test moves to round 2's\n  start / join (their served-step skip is not ported: the plugin's runner\n  has no decode round). Test doubles the CI run with AITER found: the\n  V4.1 metadata test's stand-in metadata carries served_by_round, the\n  output-transfer test's runner the runner's hook defaults; the hi\n  routing test stubs ATOM's mono runners only where they are not imported\n  yet (an imported mono.dispatch holds their classes).\n\n* refactor(deepseek-v4.1): two generic runner switches, no model protocol\n\nReview round 5: the runner keeps an in-graph head output and a\ndeferrable status wait, and no model-specific protocol.\n\n- In-graph head output (generalises logits_in_graph): a model's\n  compute_head(hidden_states) gives the forward's logits, or a verify's\n  output ids and verdict. ModelRunner._head_output takes it after an\n  eager forward and records it at the tail of a decode graph's capture,\n  at any TP. _step_head keeps the ids and verdict where they stand for\n  the step (_head_ids_serve), else computes the logits; postprocess\n  branches once on whether the head output carries ids. The ids are\n  still broadcast over TP and the next ids, drafter input and DSpark\n  anchors gathered from the broadcast ones. The hi path supplies its\n  verify head and in-graph post-verify through HiDecodeModel.compute_head;\n  each served step's (T, top_p) rows are published by V4.1's builder\n  with its routing decision. Removed: VerifyHead, _verify_head_ids,\n  verify_token_ids, captured, note_verdict, round/verify_head.py and\n  round/head_verdict.py (a step the in-graph verdict does not stand\n  for reads the logits).\n- Deferrable status wait: AttentionMetadataBuilder.consumes_device_verdict.\n  On such a step the runner builds from zero counts and takes the spec\n  status right after the target's launch. V4.1's builder answers from\n  the device round's decision (DecodeRound.consumes_device_verdict); the\n  verdict reaches it through commit_speculative_state's anchors. Removed:\n  DecodeRound.before_input_ids / spec_status / after_forward. The\n  device-round slot check stays.\n- The prologue fusion and the zero-copy publications are removed\n  (round/prologue.py, decode_ids_filler, host_arena_reader,\n  before_staging_mark, h2d.HostArenaReader, read_host_arena,\n  packed_h2d.DeviceAddress / device_address). h2d.py, packed_h2d.py and\n  hip_ipc.py are back to main's, and atom/utils/hip_runtime.py is gone.\n  device_address now sits in engram.host_memory beside its HIP runtime;\n  the hi path's Engram host shards and Qwen3.8's PLE table use it.\n- The in-place embedding read is removed (round/embed_full.py): the hi\n  begin-step and block draft expand ATOM's own embedding output.\n- model_hooks.py keeps DecodeRound only, what V4.1's builder asks\n  (DeepseekV41MetadataBuilder.use_decode_round).\n\n* style: satisfy ruff 0.17.4 on the V4.1 hi files\n\nCI's ruff job installs the latest ruff (0.17.4), which flags 188 findings\non the lines this PR adds. The safe fixes: dict() calls as literals (C408),\nsorted imports (I001), unused noqa directives (RUF100), functools.cache\n(UP033), a dict comprehension (C402), re.MULTILINE (FURB167), no bare\nreturn None (RET501 / PLR1711). By hand: unused unpacked names\nunderscore-prefixed (RUF059); nested ifs merged where both are host-side,\nkept with a noqa where a traced kernel or Triton nests a compile-time and a\nruntime if (SIM102); the nested with merged (SIM117); fmt: skip moved to\nstatement level (RUF028); check=False made explicit (PLW1510); a broad\nexcept kept with a noqa where any error is a build refusal, the rank's\ninstall refusal or an aiter-free image (BLE001); the ceil-div without\ndouble negation (B002); a bound loop variable (B023); class constants as a\ntuple / ClassVar (RUF012); the exec's noqa on its line (S102); the\nFlyDSL launch default stream noqa'd (B008); a parenthesized implicit\nconcatenation (ISC004). No behaviour change.",
          "timestamp": "2026-11-10T16:30:50Z",
          "url": "https://github.com/ROCm/ATOM/commit/5b4fbfdec4b199f64922cae39967d02814e6b858"
        },
        "date": 1794334698266,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9469,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/42852255267 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611101510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9401 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8863,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/42852255267 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611101510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1372 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "karverma-amd",
            "username": "karverma-amd",
            "email": "karan.verma@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "47e0c707571b0902d885ee19984401363492466f",
          "message": "fix(engram): serialize UVA registration across DP ranks and register in 1 GiB chunks (#2932)\n\n* fix(engram): serialize UVA registration across DP ranks and register in 1 GiB chunks\n\nFour DP-attention ranks registering the shared read-only Engram mapping at\nonce hang in the KFD ioctl, and a single ~92 GiB cudaHostRegister sits\nuninterruptible. Hold a cross-process flock (ATOM_ENGRAM_REG_LOCK) around\nregistration and register each gap in ATOM_ENGRAM_REG_CHUNK_MB pieces\n(default 1024; 0 keeps one registration per gap). ATOM_ENGRAM_MLOCK=1 pins\nthe faulted-in table first so a cold reclaim cannot push registration back\nto disk.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(engram): read registration knobs from envs, log lock waits, lock unregistration\n\n- ATOM_ENGRAM_REG_CHUNK_MB, ATOM_ENGRAM_REG_LOCK and ATOM_ENGRAM_MLOCK move to\n  envs.py with docs rows. The chunk size uses _nonnegative_int_env, so an\n  empty value reads as the default instead of turning chunking off.\n- A lock file that cannot be opened or locked is logged and skipped instead\n  of raising, which read as a refused registration and sent the rank to the\n  copy path.\n- A rank that has to wait for the lock logs the wait and its length.\n- Unregistration takes the same lock, before _PageRuns._lock as registration\n  does. The lock is reentrant within the process for the rollback path.\n- Tests cover the chunk split, a refusal part way through a gap, chunk size 0\n  and empty, an unopenable lock file, and the lock around unregistration.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(engram): munlock with the last reference, state the lock order, log the lock path\n\n- ATOM_ENGRAM_MLOCK pins move into _PageRuns.acquire. Runs record whether\n  they are mlocked once the range holds them, and are munlocked with their\n  last reference; a refused registration unpins the pages no live run covers.\n- The release comment states the actual invariant: every path takes the\n  node-wide lock before _PageRuns._lock, including acquire's rollback.\n- The resolved lock path is logged once per process, and the docs note that\n  /dev/shm is per container unless shared.\n- Tests: munlock on release, and on a refusal part way through a range.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(engram): narrow the registration lock and drop the extra knobs\n\nTake the lock only around shared cudaHostRegister and unregister, pin when RLIMIT_MEMLOCK allows, and keep the 1 GiB chunk size fixed so a refused overlap cannot leak pins.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(engram): release without the lock after a timeout, latch timed-out lock paths\n\nA release whose lock file times out now unregisters anyway, and a path that timed out once fails at once for later tables instead of waiting again.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(engram): time out a silent lock holder, not a slow one\n\nThe holder touches the lock file after every chunk, and a waiter gives up only after 600 s without a touch, so cold-cache ranks behind a slow holder no longer fall back to copying. Document that a timed-out path is never waited on again.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* fix(engram): heartbeat during fault-in; guard the held lock fds\n\n- _populate touches any held registration lock after each faulted-in\n  piece. acquire faults in under the lock what reclaim took back, and on\n  a cold cache that could outlast _REG_LOCK_TIMEOUT_S with no chunk\n  registered, so waiters saw no progress.\n- _held_lock_fds and every touch are under _held_lock_fds_lock: fault-in\n  workers now touch the files while the main thread adds and removes\n  them, and a descriptor leaves the list before it is closed, so a\n  closed or reused descriptor is never touched.\n- Tests: a held lock's mtime moves during _populate, once per piece; a\n  heartbeat waits for the list lock.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: Verma, Karan <Karan.Verma+amdeng@amd.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>\nCo-authored-by: karverma-amd <karverma-amd@users.noreply.github.com>",
          "timestamp": "2026-11-11T15:21:10Z",
          "url": "https://github.com/ROCm/ATOM/commit/47e0c707571b0902d885ee19984401363492466f"
        },
        "date": 1794416078455,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9462,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43055935943 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611111518 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9454 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8992,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43055935943 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611111518 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1456 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "PerryZhang01",
            "username": "PerryZhang01",
            "email": "Perry.Zhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "5b744ee31797fab9023428d693899d19d7167564",
          "message": "ci(vllm): benchmark the PR CI models at the SGLang concurrencies, drop GLM-5.2-MXFP4-MTP (#3230)\n\n* ci(vllm-benchmark): benchmark the PR CI models at the SGLang concurrencies\n\nThe nightly vLLM benchmark ran a model set of its own. It now runs the\nseven cells the vLLM plugin PR CI (atom-vllm-test.yaml) gates on, under\nthe same display names and with the same serve arguments and env:\nDeepSeek-V4-Flash TP4, GLM-5.2-MXFP4-MTP TP4, MiniMax-M3-MXFP4 EAGLE3\nTP4, Kimi-K3 DSpark DCP8 TP8, DeepSeek-V4.1-Flash DSpark TP4,\nGLM-5.3-Flash kpool MTP prefix-cache TP4 and Qwen3.5-397B-A17B-MXFP4 TP4.\n\nWhere a PR CI recipe is sized for GSM8K rather than for the benchmark\nshapes, the catalog widens it: V4.1-Flash and GLM-5.3-Flash take\n--max-model-len 16384 (8192 cannot hold 8192/1024 or 1024/8192), and\nGLM-5.3-Flash takes --max-num-seqs 64 so c=64 is not a queue behind 32\nrunning requests. V4-Flash, V4.1-Flash and GLM-5.3-Flash also list\n--trust-remote-code, which the launcher already passes to vllm serve;\nthe benchmark client reads it from extra_args to load the tokenizer.\n\nConcurrency defaults to 4,8,16,32,64, the SGLang benchmark's default,\nand the matrix no longer adds 128 and 256 to every model.\n\nEAGLE3 and DSpark load a separate draft checkpoint; the catalog names it\nin draft_model_path and the benchmark job downloads it next to the\ntarget, or points the speculative config at its hub id when there is\nno /models mount.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* ci(vllm): drop GLM-5.2-MXFP4-MTP from the PR CI and the benchmark\n\nThe vLLM plugin PR CI no longer runs the GLM-5.2-MXFP4-MTP TP4 cell, and\nthe vLLM benchmark, which runs the PR CI's models, drops it with it: six\nmodels remain in both, and the scheduled benchmark matrix has 85 cells.\n\nThe benchmark catalog keeps the variant, with its env back as it was\nbefore this branch.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: perzhang <perzhang@amd.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-12T12:40:30Z",
          "url": "https://github.com/ROCm/ATOM/commit/5b744ee31797fab9023428d693899d19d7167564"
        },
        "date": 1794531459507,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9454,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43256173744 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611111518 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9424 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8863,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43256173744 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611111518 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1531 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "gbyu-amd",
            "username": "gbyu-amd",
            "email": "Guanbao.Yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ed372e0abd7f274527154226738ae9ea1bf636a9",
          "message": "[fix] Kimi-K3.1 DSpark under PP: share the target's embedding on the last stage (#3023)\n\n* fix: share the target's embedding with the DSpark draft on the last PP stage\n\nKimi-K3.1-DSpark ships no embed_tokens, so under PP the last stage's draft\nloaded nothing into the embedding it built for itself. The target now keeps\nits embedding on the last stage when a drafter runs there, and the draft\nshares it on every stage, as it already did without PP. The `-1` aux tap\nstays first-stage only: the last stage's copy never runs the target forward.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* review: test which PP stages hold the token embedding\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* review: say why a last-stage embedding copy still relays the -1 tap\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* review: decide the -1 tap's residency from layer 0\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* review: re-wrap the relay's module docstring\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* review: build the last stage's embedding only for a declared PP method\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* review: test that the PP draft shares the target's embedding\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* review: read the target vocab off the model so the embedding refusal fires\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* review: drop the draft-owned embedding branch from the shared hook\n\nNo DSpark draft loads its own embedding any more, so share_with_target\nbinds the target's and the drafter's load check refuses a PPMissingLayer.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-13T16:43:59Z",
          "url": "https://github.com/ROCm/ATOM/commit/ed372e0abd7f274527154226738ae9ea1bf636a9"
        },
        "date": 1794601855855,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43460277558 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611131523 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8908,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43460277558 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611131523 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1539 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "wanzhenchn",
            "username": "wanzhenchn",
            "email": "wanzhenchn@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "004f342ab22dedbef6d476713eeabfe9dbdadcbb",
          "message": "feat(sparse-attn): decode-time indexer context parallelism across TP ranks on the MXFP4 index cache (MiniMax-M3.1 first) (#3104)\n\n* minimax_m3: read each indexer-CP shard row in one tile, filtered\n\nThe step's local top-k waited on its longest row, which walked its shard\n512 blocks at a time. Each row now stops at its own shard length and takes\none tile of the narrowest width covering it (512/1024/2048), and a wide\ntile sorts only the keys at or above its group-max bound. Output is\nunchanged; batch 24-60 drops from 8.8-15.8 to 6.0-10.0 us a layer.\n\nmerge_candidate_keys takes the emitted page geometry (pages_per_block,\nblock_page_stride), defaulting to the page-16 SHUFFLE cache's 8 / 8 as\nbefore, so a page-128 KV can be merged into its own block table.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* minimax_m3: run the indexer-CP decode on the MXFP4 index cache\n\nUnder indexer CP each TP rank scores every index head over its 1/W of the\nblocks. With the MXFP4 index cache that scorer is aiter's FlyDSL decode\nscorer, which already takes the shard (cp_world / cp_rank with k_scale):\n\n- IndexScoreBuffers carries the rank's shard; allocate_index_scorers sizes\n  the work map at the shard's bound ceil(blocks / W) over every index head,\n  and the workspace for that as well as for a prefill chunk (which stays\n  TP). Unsharded, every call is the one it was.\n- make_sparse_decode_metadata builds the step's map for the shard.\n- indexer_context_scores_mxfp4 scores into a contiguous view of the shared\n  workspace on that map; _cp_index_topk_decode runs it for the MXFP4 index\n  and merges with the KV's page geometry (1 / 1 for the MXFP4 KV).\n- indexer_cp_unsupported_reason no longer refuses the MXFP4 caches.\n\ntests/test_minimax_m3_mxfp4_indexer_cp.py pins the wiring on CPU, and on\ngfx950 emulates the 4 ranks against minimax_m3_index_topk_decode: the merged\ntop-k, sparse block table and context must equal the TP path's bit for bit,\nfor both page geometries, on a never-filled workspace.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* minimax_m3: check the indexer-CP FlyDSL calls against aiter's signatures\n\nThe MXFP4 CP decode hands aiter's scorer k_scale and the shard (cp_world /\ncp_rank), and its work map and capacity calls the shard. A new GPU-free\ntest runs those three calls and binds each to the installed aiter's\nsignature, so an aiter older than ROCm/aiter#7060 (no k_scale) fails at\ntest time rather than at the first MXFP4 CP decode. It skips where\naiter.ops.flydsl does not import.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* minimax_m3: give the local top-k tile choice without its timings\n\nThe comment on the shard-row tile widths and the full-grid threshold\nquoted per-layer latencies from one deployment. Keep the reasons alone:\none tile of the narrowest covering width, and four warps with an\nunfiltered narrow tile below the threshold, two warps and the filter at\nor above it.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* minimax_m3: leave the indexer-CP shard top-k as on main\n\nThe one-tile rewrite of `_local_topk` also changed the selector the\nBF16/FP8 indexer-CP path runs, and #3116 rewrites the same kernel for the\nsame goal. Restore main's kernel and its tests so the change lands once,\nwith #3116. The MXFP4 wiring does not depend on it: main's selector\nalready masks the lanes past a row's blocks.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* minimax_m3: say what the shard top-k does past a row's blocks\n\n`local_candidate_keys` loads each row up to the shard's block bound and\nmasks the lanes past the row's blocks, but the MXFP4 scorer's docstring\nsaid it read none of them. The test's workspace docstring said the\nworkspace was filled and then never filled; it now says what the junk\nis for.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* minimax_m3: keep the merge's page geometry for the MXFP4 KV\n\n871b053a5 restored main's whole exchange file, and with it main's\n`merge_candidate_keys`, which always emits the page-16 SHUFFLE geometry.\nThe MXFP4 CP decode passes `pages_per_block` / `block_page_stride` (1, 1),\nso it raised a TypeError at its first merge. Bring the two arguments\nback; the shard top-k stays main's.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* recipe(minimax_m3): say what indexer CP measured on the MXFP4 caches\n\nThe CONC >= 15 paragraph and its table are back to main's text: that table\nwas measured with the FP8 KV of the server command and does not carry over.\nA paragraph after it gives the MXFP4 A/B on one aggregated TP4 server (lower\ntok/s/GPU in all six cells, median ITL down only at 128K and CONC 64), says\nthe throughput gain was measured only on 1P2D decode nodes, which need MXFP4\nKV under P/D and are not on main yet, and says to leave CP off on an\naggregated MXFP4 server.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* recipe(minimax_m3): median ITL fell in all three 128K cells\n\nThe MXFP4 paragraph said median ITL fell only at 128K and CONC 64, but\nthe A/B shows it falling in every 128K cell (0.8-4.7%, most at CONC 64)\nand rising at 32K (5.1% at CONC 32, none at 128). The test module's\ndocstring called its kernel-free tests CPU tests; like every test in the\nfile they need aiter installed.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n---------\n\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-11-14T16:23:13Z",
          "url": "https://github.com/ROCm/ATOM/commit/004f342ab22dedbef6d476713eeabfe9dbdadcbb"
        },
        "date": 1794674559756,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43614165007 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611141523 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8939,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43614165007 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611141523 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1759 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "yelkhamra",
            "username": "yelkhamra",
            "email": "yelkhamr@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "0c94a00a92dbad27e05ddcf3f8681e3aae3f2d27",
          "message": "feat(benchmarks): record AITER_AR_1STAGE_MAX_BYTES in benchmark metadata (#3077)\n\nAITER's fused all-reduce one-stage limit now has a byte-named setting,\nAITER_AR_1STAGE_MAX_BYTES, and keeps AITER_AR_1STAGE_MAX_KB as a deprecated\nalias whose integer has always been a byte count (ROCm/aiter#7357).\n\nThe benchmark metadata allowlist recorded only the legacy name, so a run\nconfigured through the new name would not record the limit that selected its\nall-reduce stage. Capture both names: the legacy entry is retained so existing\nrecipes stay identifiable, and the new entry covers recipes that migrate.\n\nCover both names in the metadata regression test.\n\nSigned-off-by: Yaakoub El Khamra <176948988+yelkhamra@users.noreply.github.com>\nCo-authored-by: Yaakoub El Khamra <176948988+yelkhamra@users.noreply.github.com>",
          "timestamp": "2026-11-15T15:15:31Z",
          "url": "https://github.com/ROCm/ATOM/commit/0c94a00a92dbad27e05ddcf3f8681e3aae3f2d27"
        },
        "date": 1794762318062,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43734009738 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611151511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9439 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8954,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43734009738 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611151511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1766 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "ZhangLirong",
            "username": "ZhangLirong-amd",
            "email": "lirzhang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "a37eb3d4cd0f39b62f837aea20f5a87e52401b0c",
          "message": "Strided in-place Store restore; upload block IDs with upload_numpy (split from #3097) (#3324)\n\n* Restore Mooncake Store PAGE slots in place with their padding and reuse block-ID metadata across transfers\n\n* Metadata lease: a failure before any launch frees the lease instead of quarantining it; the reserve ignores unknown layouts\n\n* Restore a prepared-ID lease after a fenced failure and test the strided in-place restore\n\nA failure inside the staged pipeline quarantined the metadata lease even when\nrecovery had fenced both streams, which only a failed fence justifies. Pass\nthe recovery result to finish_prepared_block_id_groups.\n\nAdd a successful strided restore (items_per_chunk > 1, padded slots) to the\nMooncake in-place tests; the in-place branch was never executed before.\n\n* Format the strided restore test and drop an unused unpacked variable\n\n* Free a lease after a failed ID upload, drop the stale loop reference, and add a GPU strided-vs-staged byte test\n\n* Allow the blind except around the failed-upload event record\n\n* Keep a pending metadata lease alive after its worker exits until its event completes\n\n* Drain the orphaned-lease sweep so completed leases behind an incomplete one are released\n\n* Drop the metadata lease pool: upload prepared block IDs with upload_numpy on the preparation stream\n\nThe IDs are read only on their preparation stream, so the caching allocator's stream ordering covers their lifetime without per-thread pools, event bookkeeping or quarantine.\n\n* Pass the PAGE chunk stride as a runtime kernel argument; declare strided restore in the codec protocol\n\n- _scatter_region_items_kernel takes chunk_stride as a runtime argument;\n  only ITEMS_PER_CHUNK stays tl.constexpr. The default PAGE/SLOT scatter no\n  longer compiles once per bytes_per_item, nor the strided path once per\n  slot stride.\n- BlockByteCodec declares supports_strided_restore; the test fake that only\n  calls _copy_in_place no longer needs the attribute.\n  chunk_major_strided_buffer_to_gpu_prepared gets type hints.\n- Docs: the strided unpack skips padding; _take_locked hands a run to\n  contiguous_view or strided_view; the worker comment and the offload README\n  note that the DSV4/M3 PAGE codec restores padded runs in place (load only).\n- _copy_in_place selects the copy with if stride / elif pack / else.\n- Drop the unreachable _static_device_i64 patch from the bulk-ID contract\n  fixture; add CPU tests for the strided gather, geometry and too-small\n  rejects.",
          "timestamp": "2026-11-16T17:11:58Z",
          "url": "https://github.com/ROCm/ATOM/commit/a37eb3d4cd0f39b62f837aea20f5a87e52401b0c"
        },
        "date": 1794853082269,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9515,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43904897081 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611151511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.95 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/43904897081 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611151511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1736 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Felix Li",
            "username": "coderfeli",
            "email": "felix.li@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "8713a5e974d99fdba48835a68fdcbbed07fa6150",
          "message": "[mono] Keep FlyDSL's disk cache on for checked builds; no source locations for serving builds (#3348)\n\n* [mono] Keep FlyDSL's disk cache on for checked builds; no source locations for serving builds\n\nFlyDSL 0.5.0 traces a build before it looks it up in its disk cache (the key\nis the traced module), so a cached build is still traced, recorded and\nchecked. Stop forcing FLYDSL_RUNTIME_ENABLE_CACHE=0 in Qwen3.8's and the V4.1\nhi checked builds and in the V4.1 / MiniMax-M3 contract and gfx1250 trace\ntests, and fix the comments and docs that said a cached build is not traced.\n\nsrcloc: drop the 0.4-era fingerprinted location capture; scoped() keeps one\nframe a location for the checked builds, unlocated() captures none for the\nengine's builds (without debug info the binary and its cache key carry no\nlocations). CPU tests for both.\n\nThe first launch still traces each program again (COMPILE_ONLY returns no\ncallable); that belongs in aiter's _preload_compiled once its FlyDSL pin\nincludes FlyDSL#1392.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* [mono] Say debug info brings the serving builds' source locations back\n\nsrcloc.unlocated() falls back to scoped() when FLYDSL_DEBUG_ENABLE_DEBUG_INFO\nis set; the hi compile_traced docstrings and the srcloc module docstring now\nsay so. compile_traced is annotated -> Record | None.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-17T15:58:06Z",
          "url": "https://github.com/ROCm/ATOM/commit/8713a5e974d99fdba48835a68fdcbbed07fa6150"
        },
        "date": 1794943774394,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44123216193 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611171508 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8901,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44123216193 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611171508 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1471 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "yelkhamra",
            "username": "yelkhamra",
            "email": "yelkhamr@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "9b2e67b7f6f5841b0d32db9589e989ff52673761",
          "message": "fix(engine): honor ATOM_TORCH_PROFILER_DIR (#2925)\n\n* fix(engine): honor ATOM_TORCH_PROFILER_DIR\n\nOmit an unspecified profiler directory from EngineArgs kwargs so Config\ncan resolve its existing environment default. Explicit CLI values retain\nprecedence, and direct Config callers keep their current semantics.\n\nRead an empty ATOM_TORCH_PROFILER_DIR as unset in envs, so `VAR=` clears\nit instead of aborting startup on os.makedirs(\"\"). Give the online-quant\ndump its own ATOM_ONLINE_QUANT_INFO_DIR, falling back to the profiler\ndirectory, and stop the ATOMesh launcher exporting a profiler directory\non every launch now that the engine honors it.\n\nCover the hand-off through EngineArgs.create_engine() -> LLMEngine ->\nConfig with the environment unset, empty and set, and with and without\nan explicit --torch-profiler-dir.\n\nSigned-off-by: Yaakoub El Khamra <176948988+yelkhamra@users.noreply.github.com>\n\n* fix: address review: profiling example and empty env dirs\n\nHonor ATOM_TORCH_PROFILER_DIR in the offline profiling example, which\nreplaced an omitted flag with its own default before EngineArgs saw it.\nResolve the way the engine does -- flag, then environment, then the\nexample's ./profiler_traces -- and name the source that supplied the\ndirectory in the notice.\n\nRead an empty ATOM_ENGRAM_CACHE_DIR as its default cache path rather\nthan \"\", which Path resolves to the working directory, and an empty\nATOM_RTL_TRACE_DIR as None, like ATOM_TORCH_PROFILER_DIR. State the rule\nonce in _optional_path_env / _path_env, which the profiler, online-quant\nand ATOM_V4_CG_INSTR_DIR knobs now use as well.\n\nCover the example's resolution over seven cases, including the notice,\nand the two sibling variables with default, override and empty-value\ntests.\n\nSigned-off-by: Yaakoub El Khamra <176948988+yelkhamra@users.noreply.github.com>\n\n* refactor(profiler): keep online-quant fallback in the loader; trim example\n\nATOM_ONLINE_QUANT_INFO_DIR reported ATOM_TORCH_PROFILER_DIR's value when its\nown variable was unset, so the attribute did not name what it returned. Make\nit a plain _optional_path_env of its own variable and write the fallback once\nat its only call site, in the loader: the dump's directory, else the profiler\ndirectory, else the working directory. Pin that effective directory in a new\nloader test, and have the envs test assert the knob reads only its own\nvariable.\n\nReduce the offline profiling example to the resolution it needs: the flag, or\nATOM_TORCH_PROFILER_DIR, or the example's own directory, then a print of the\ndirectory. The empty-flag rule is now a comment where it applies and states\nthat it is specific to this example, since EngineArgs forwards \"\" to Config.\n\nRevert the ATOM_V4_CG_INSTR_DIR edit, which changed nothing: the knob already\nread an empty value as None.\n\nRebased onto 004f342ab; docs/environment_variables.md resolves to main's\nEngram rows plus this branch's single added sentence.\n\nSigned-off-by: Yaakoub El Khamra <176948988+yelkhamra@users.noreply.github.com>\n\n* test(loader): reuse atom_without_aiter in the online-quant dir test\n\nReplace the test's hand-written try/except ImportError fallback with\naiter_stub.atom_without_aiter, the helper the other stand-in tests use, so\nthe loader is loaded exactly as theirs is.\n\nThat helper gated on `import aiter`, which succeeds on a host with an AITER\nbuild and no GPU: AITER defers its arch probe, and the submodule that binds a\nkernel -- reached from the loader's import chain -- then fails on the missing\ndevice. Take the stand-ins unless a GPU is available, the line\ntests/conftest.gpu_stack_import already draws. A GPU host and the CI unit\nrunner (no AITER at all) keep the paths they had.\n\nSigned-off-by: Yaakoub El Khamra <176948988+yelkhamra@users.noreply.github.com>\n\n* docs(envs): describe ATOM_RTL_TRACE_DIR's actual consumer\n\nThe comment said an empty value disables tracing, but no Python code reads\nenvs.ATOM_RTL_TRACE_DIR: the variable's only consumer is\n.github/scripts/atom_test.sh, which uses it as the output directory for\n`rtl trace -o` under ENABLE_RTL_PROFILER=1 and, there, an empty value falls\nback to /app/rtl_traces. Say that instead, and note the empty-reads-as-unset\nrule only for the Python reader, consistent with the other directory knobs.\n\nSigned-off-by: Yaakoub El Khamra <176948988+yelkhamra@users.noreply.github.com>\n\n---------\n\nSigned-off-by: Yaakoub El Khamra <176948988+yelkhamra@users.noreply.github.com>\nCo-authored-by: Yaakoub El Khamra <176948988+yelkhamra@users.noreply.github.com>",
          "timestamp": "2026-11-18T09:00:49Z",
          "url": "https://github.com/ROCm/ATOM/commit/9b2e67b7f6f5841b0d32db9589e989ff52673761"
        },
        "date": 1795028659334,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9484,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44344350327 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611181513 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8976,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44344350327 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611181513 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1842 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Ling Zhang",
            "username": "ZLkanyo009",
            "email": "69022634+ZLkanyo009@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "83d073f0be58451fb6de97372fee444983f4f274",
          "message": "[Sgl Atom][perf] QSA FlyDSL prefill: read K/V in place through the slot table and select at the kernel width (#3450)\n\n* perf(sglang/qwen4-exp): QSA FlyDSL prefill reads K/V in place and selects at kernel width\n\nUnder SGLang (page 64) each QSA layer of an eager prefill took the aiter\nFlyDSL sparse attention through a host path that repeated per layer what\nis the same for the whole forward, and copied data the kernel can read\nwhere it is:\n\n- K/V: with a prefix, each layer index_selected the whole context's K and\n  V rows out of its paged pool. aiter's qsa_sparse_prefill reads a token\n  pool in place through a slot table (kv_slots) when every four-token\n  block of a request sits in four consecutive pool rows starting at a\n  multiple of four, which a page size divisible by four guarantees (the\n  bridge already requires the page to be divisible by the compress\n  ratio, 4). The bridge now emits the context rows as int32, the slot\n  table's type; the layer passes the pool and the table. aiter documents\n  the result as the same as for the packed rows.\n- Selection: each layer padded its selection with -1 to the kernel width\n  (a copy, also when the width already matched). The first layer of the\n  forward now allocates one kernel-width buffer filled with -1, and every\n  layer's selection writes its leading columns in place; the columns past\n  the selection are never written, so they stay -1.\n- Checks: the flag, the layer support check, the per-call checks, the\n  width and the per-request prefix lengths are made once per forward\n  (_FlyDSLPrefill, kept on the forward's QSA metadata, keyed by\n  everything they read from the layer and its inputs).\n\nNative ATOM, whose metadata has no FlyDSL layout, keeps its path.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* test(qwen4-exp): QSA FlyDSL prefill layout, in-place reads and kernel-width selection\n\n- One layout per forward (checks and prefix lengths made once), a new one\n  for another row count.\n- The kernel-width selection buffer reaches the kernel as is, -1 past the\n  selection, reused by a second layer.\n- With a prefix the pool and the bridge's int32 slot table go to the\n  kernel; int64 rows or a strided pool are gathered as before.\n- GPU: the real kernel on the slot table and the in-place selection gives\n  the same bits as gathered rows and a padded copy (hit, second chunk,\n  mixed unaligned prefixes, short, no prefix).\n- The bridge's context rows are int32 and contiguous.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* test(qwen4-exp): sharded QSA selection written into the kernel-width buffer\n\nThe sequence-parallel path expands the all-gathered groups itself; into a\ncolumn prefix of the kernel-width buffer it writes the same columns as\ninto a fresh tensor and leaves -1 past them (GPU).\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* perf(qwen4-exp): QSA FlyDSL prefill always reads K/V through the slot table\n\nReview of #3433. The bridge is the only producer of `context_slots`, always\nas int32, and already requires a page size divisible by the compress ratio,\nso `kv_slots` is passed whenever there are context rows; aiter validates the\nslot table itself. The gather branch and the hand copy of aiter's slot-table\nrule go away. So does the pad fallback: `forward` builds the layout before\nthe selection and writes it into the kernel-width buffer, which is what the\nkernel gets.\n\nThe layout is now looked up once per layer in `forward` (no second lookup in\n`_flydsl_attention`), computes the selection width itself (once per forward\ninstead of once per layer), reads `qsa.flydsl_prefill` directly, and no\nlonger keys on the index size, which is always int32. The metadata comment\nnow says what `for_tokens` does with the layout.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* test(qwen4-exp): run the QSA FlyDSL host cases in the CPU job\n\nThe CPU cases of `tests/test_qwen4_exp_qsa_flydsl_gate.py` were skipped by\nits module-level `importorskip(\"aiter.ops.enum\")`. They move to\n`tests/model_ops/test_qsa_flydsl_prefill_host.py`, which imports the model\ncode through `atom_without_aiter` and builds a real `Qwen4ExpQSAMetadata`\nper forward. The int64 / strided gather cases go with the branch they\ncovered. The gate module keeps the GPU cases; its bit-for-bit reference is\nnow the kernel called directly on gathered rows and a padded selection.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* test: stand in einops for model code imported without AITER\n\nThe CPU job installs no einops (ATOM does not depend on it), and\n`qwen4_exp_attn` reaches it through `gdn_attn` -> `attention_gdn`, so the new\nQSA host cases errored at setup there. `stubbed_external_kernel_modules` now\nserves it like aiter and triton, only where it is not installed, so a host\nwith einops keeps the real one.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* build: declare einops; drop its test stand-in\n\nReview of #3450. Model code imports einops at module level (`attention_gdn`,\n`fla_ops/chunk`, `qwen3_next`, `kimi_k3/model`, ...), but it was not a\ndeclared dependency, so the CPU job, which installs ATOM through pip, had\nnone. Declare it (the image ships 0.8.2) and drop the einops branch that\n844a4855f added to `tests/aiter_stub.py`, which is back to its earlier form.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* refactor(qwen4-exp): reference aiter's support query at the QSA mirrors\n\nReview of #3450. The FlyDSL selection widths and the 2**31-byte check\nmirror aiter's `qsa_sparse_prefill`; each mirror now points to\nROCm/aiter#8083, which exposes them as `qsa_sparse_prefill_widths()` and\n`qsa_sparse_prefill_supports_selection()`, and goes once it lands.\n\n`_FlyDSLPrefill` keeps its row count as `rows` instead of reading it back\nfrom the key, and its docstring says why the host lengths may stay out of\nthe key: the layout lives on one forward's metadata, which the bridge builds\nanew each forward, and a trimming `for_tokens` drops it.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* refactor(qwen4-exp): make the selection-width helper public for the QSA layout\n\nSelf-review of #3450. `qsa_attention` imported the private\n`_selection_widths` from `qwen4_exp/ops/qsa.py` to size the kernel-width\nselection buffer before selecting. It is now `qsa_selection_widths`; its two\ncallers in `ops/qsa.py` and the host test's spy follow, and nothing else\nused it.\n\n`_FlyDSLPrefill`'s docstring now names everything the layout reads from the\nforward's metadata and keeps out of the key (the host lengths, plus the block\ntable width and longest sequence behind the selection width), and the comment\nin `forward` no longer describes the code this PR replaced. No behavior\nchange.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* docs: ATOM_QSA_FLYDSL_ATTN reads prefixed K/V in place\n\nSelf-review of #3450. The variable's row still said prefixed chunks gather\ntheir requests' full-context K/V from the paged cache once per layer; with\nthis PR they read it in place through the bridge's slot table.\n\nCo-authored-by: Cursor <cursoragent@cursor.com>\n\n* qwen4_exp: QSA FlyDSL prefill asks aiter for its widths, selection limit and GPU\n\naiter.ops.qsa answers the selection widths, the selection byte limit and\nwhether the kernel runs on this GPU (ROCm/aiter#8083), so the layer and the\nSGLang bridge ask it instead of mirroring them: _FLYDSL_WIDTHS, the 2**31-byte\ncheck and the gfx942 check go.\n\n* qwen4_exp: name the QSA selection width; correct the 67-column test docstring\n\nThe selection's own width is selection_width, not columns. A 40-token context\nreaches 10 groups, rounded up to a power of two: 16, so 67 columns.\n\n* qwen4_exp: call aiter's qsa_sparse_prefill directly; document the #8083 query\n\naiter.ops.qsa is imported at module level now, so the lazy\n_flydsl_attention_op() wrapper has no reason left: qsa_sparse_prefill joins\nthat import and the layer calls it; the tests patch that name.\n\nThe ATOM_QSA_FLYDSL_ATTN row described the old mirrored rules (non-gfx942,\nfixed budgets, a padded selection's 2**31 bytes) and ROCm/aiter#6576. It now\nsays the layer falls back where aiter reports no widths, has none for the\nbudget, or rejects the selection, and that every import needs ROCm/aiter#8083.\n\n* qwen4_exp: ATOM_QSA_FLYDSL_ATTN names ROCm/aiter#8083; test the forward's selection wiring\n\nThe envs.py comment still said gfx942 and ROCm/aiter#6576. aiter reports where\nthe kernel runs (qsa_sparse_prefill_widths()), and qsa_attention imports its\nqueries at module level, so every import needs ROCm/aiter#8083, flag on or off.\n\ntest_forward_selects_into_the_kernel_buffer runs Qwen4ExpAttention.forward on\na prefill with spies for the selection ops and the kernel, whole and\nsequence-parallel: the layout is made, the selection is written into its\nkernel-width buffer (out=, out[:, :width] when sharded), and the kernel reads\nthat buffer.\n\n---------\n\nCo-authored-by: root <root@hjbog-srdc-16.amd.com>\nCo-authored-by: Cursor <cursoragent@cursor.com>",
          "timestamp": "2026-11-19T15:17:12Z",
          "url": "https://github.com/ROCm/ATOM/commit/83d073f0be58451fb6de97372fee444983f4f274"
        },
        "date": 1795111922822,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44563377144 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611191609 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9409 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8939,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44563377144 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611191609 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1645 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "lirui",
            "username": "lirui927",
            "email": "Rui.Li@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "fb1304722a9f79cd16e7383b8b504ccb29851d77",
          "message": "perf(minimax-m3): consume sparse PA prequant output (#2949)\n\n* perf(minimax-m3): let the sparse PA write o_proj's per-token FP8 input\n\nMiniMax-M3's sparse attention wrote a BF16 output, which a per-token FP8\no_proj then quantized in a launch of its own. With ROCm/aiter#7401, FlyDSL's\npa_decode writes the FP8 rows and their FP32 descales itself.\n\n`Attention.per_token_fp8_out`, which already hands o_proj an `(out, scale)`\npair under Ulysses SP, now also covers an impl whose kernel writes that pair\n(`supports_output_quant`, False on the base impl), through the new op\n`unified_attention_fp8`. The sparse impl sets it on a GPU without gluon (its\nsparse PA is FlyDSL's on every call), over an FP8 KV cache and with one KV\nhead per rank. The PA skips the BF16 store and writes rows past the queries\nas FP8 zeros with a unit descale. The plan stays as it was; aiter picks the\nfused epilogue where that plan allows and quantizes after the merge\nelsewhere, with the same bytes.\n\nNeeds aiter with #7401: ATOM calls its kwargs without probing for them.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* perf(minimax-m3): give the FP8-output sparse PA a plan budget of six workgroups per CU\n\nWith aiter's default budget, two workgroups per CU, a sparse PA call whose\nrows x split pass it gets fewer partitions than the split asks for and a\nslower merge, which for the FP8 output also quantizes in a launch of its own.\nSix per CU keeps the split. One MI455X, FP8 KV, 2048-token windows, us per\ncall (median of 7, interleaved, CUDA graphs), default -> six per CU:\ndecode rows 72 9.12 -> 6.08, 96 9.85 -> 8.12, 160 11.43 -> 8.35,\n240 14.45 -> 11.11, 384 22.16 -> 14.84; within 1% at 1-64 and 128 rows.\n\nThis replaces the earlier forced plans (one partition per prefill row, one\ncluster of eight per decode row up to 240 rows): those were 18-23% slower\nthan aiter's own plan at 1-16 decode rows.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* fix(minimax-m3): correct the FP8-output comments; tighten the pad-row tests\n\nThe sparse prefill/decode comments said the FP8 path writes no BF16. The\nBF16 `output` is still allocated and only fixes the layout; on plans aiter\ncannot fuse, pa_decode writes a BF16 intermediate and then runs the\nstandalone quant. Say so.\n\nTests: the FP8 case of the row-rule test fills `quantized_output` with a\nsentinel, so the zero pad rows must come from the PA call. The GPU bitwise\ntest runs the FP8 output through the decode/prefill entry points, so the\nprefill pad rows are checked on the GPU too.\n\n`_attention_fp8_fake` is now `attention_fp8_fake`: two ops share it.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* docs(minimax-m3): name the FP8-output budget and the tested entry points\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* test(minimax-m3): pin the gate that turns the FP8 attention output on\n\nBuild Attention.__init__ with a stub impl and check per_token_fp8_out:\nwithout SP it follows the caller's request and the impl's\nsupports_output_quant; under SP it follows the head exchange and ignores\nthe impl. Reverting the gate to the SP-only formula fails this test.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* perf(minimax-m3): keep the feature-off attention calls as on main\n\nA layer without the FP8 output now makes exactly the calls it made before:\n- PagedAttentionImpl.forward passes the FP8 output pair to forward_impl only\n  through its **kwargs, and forward_impl keeps the plain 8-argument backend\n  call when there is no pair.\n- run_pa_decode checks the pair inside its FlyDSL branch and binds it there,\n  so the FlyDSL call keeps its plain argument list; the guard refusing an FP8\n  output before gluon stays. Its three new parameters sit before the `*`:\n  a missing keyword-only default costs CPython a dict lookup on every call.\n\nDocs: the FP8-output sparse PA is native ATOM only, without Ulysses SP; the\nvLLM/SGLang bridges never take it. Docstrings name `unified_attention_fp8`\nand the optional pair in the dispatch_backend contract. Tests pin that the\nbackend and FlyDSL get no extra kwargs without the pair.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* perf(minimax-m3): give the FP8 attention output entries of its own\n\nWithout an FP8 output, every call now runs main's code:\n`PagedAttentionImpl.forward`, `run_pa_decode`, `sparse_pa_per_row` and both\nsparse asm wrappers are main's again.\n\n- `unified_attention_fp8` calls `impl.forward_impl` with the pair directly,\n  so `forward` needs no `if kwargs:`.\n- The sparse PA writing FP8 is `sparse_pa_fp8_per_row`, FlyDSL only: it\n  plans with the FP8 budget and calls aiter's `pa_decode` with the pair, as\n  the MXFP4 sparse PA calls FlyDSL itself. `_sparse_decode` /\n  `_sparse_prefill` branch once on the pair and otherwise call the asm\n  wrapper as on main. `run_pa_decode` loses its three slots, the FlyDSL-side\n  bind and the gluon-side guard (dead: the pair exists only on GPUs without\n  gluon).\n- Drop the FP4-KV `NotImplementedError` (the gate admits an FP8 KV only)\n  and ATOM's pair check (aiter validates the pair).\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* perf(minimax-m3): read the FP8 plan budget after the captured-plan return; run the tests on CPU CI\n\n- `_flydsl_prepare_explicit_plan` reads the workgroup budget after the\n  `existing_plan` early return, so a captured dense plan pays nothing for it.\n- `_sparse_decode` / `_sparse_prefill` branch on the FP8 output first: it\n  gets `torch.empty_like(q[:rows])` as its layout, and the BF16 output and\n  its pad-row memset are allocated only on the other branches, as before.\n- `sparse_pa_fp8_per_row`: say when aiter fuses the quant into the PA launch\n  and when it stores BF16, then quantizes and fills the pad rows after.\n- docs: the FP8 budget's larger decode-plan scratch.\n- tests: load the modules under `atom_without_aiter` so the CPU CI lane runs\n  the file; a sentinel FP8 buffer for the dummy run; the call-site walks cover\n  `sparse_pa_fp8_per_row` in decode and prefill.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: lirui927 <ruili@amd.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-20T14:40:00Z",
          "url": "https://github.com/ROCm/ATOM/commit/fb1304722a9f79cd16e7383b8b504ccb29851d77"
        },
        "date": 1795193447260,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44770843897 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611201604 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8984,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44770843897 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611201604 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1789 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "lirui",
            "username": "lirui927",
            "email": "Rui.Li@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "cccc96a039c0936a0dfe2516245fea5e3305c346",
          "message": "[Compile] Skip every pseudo path when hashing the traced files (#3642)\n\n_hash_traced_files opens each file Dynamo traced to key the compile cache,\nskipping only \"<string>\" and \"<frozen os>\". A traced function that reaches\nanother frozen stdlib module adds e.g. \"<frozen genericpath>\" (os.path.exists)\nto the traced files, and the open() raises FileNotFoundError, which fails the\nfirst compile as BackendCompilerFailed. Skip every \"<...>\" name.\n\nCo-authored-by: ruili <ruili@users.noreply.github.com>\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-20T17:06:10Z",
          "url": "https://github.com/ROCm/ATOM/commit/cccc96a039c0936a0dfe2516245fea5e3305c346"
        },
        "date": 1795278906471,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9431,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44923147170 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611211511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8878,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/44923147170 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611211511 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.144 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "lirui",
            "username": "lirui927",
            "email": "Rui.Li@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "cccc96a039c0936a0dfe2516245fea5e3305c346",
          "message": "[Compile] Skip every pseudo path when hashing the traced files (#3642)\n\n_hash_traced_files opens each file Dynamo traced to key the compile cache,\nskipping only \"<string>\" and \"<frozen os>\". A traced function that reaches\nanother frozen stdlib module adds e.g. \"<frozen genericpath>\" (os.path.exists)\nto the traced files, and the open() raises FileNotFoundError, which fails the\nfirst compile as BackendCompilerFailed. Skip every \"<...>\" name.\n\nCo-authored-by: ruili <ruili@users.noreply.github.com>\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-20T17:06:10Z",
          "url": "https://github.com/ROCm/ATOM/commit/cccc96a039c0936a0dfe2516245fea5e3305c346"
        },
        "date": 1795365826979,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9477,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45042373242 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9431 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.903,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45042373242 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1562 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "Perry.Zhang@amd.com",
            "name": "PerryZhang01",
            "username": "PerryZhang01"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "cabbc6a77dce28176cff49b5cea265e014733e39",
          "message": "fix(mesh): prefix_match refreshes only a tenant the node holds (#3539)\n\nTree::prefix_match_with_counts names the placeholder tenant \"empty\" when\nthe matched node has no tenant, and on one match in eight (epoch & 0x7)\nit inserted that name into the node's tenant_last_access_time. On an\nempty tree the node is the root, so get_used_size_per_tenant then reports\na tenant \"empty\" of size 0, and\ntest_tree_structure_integrity_after_stress fails (\"Tenant empty should\nhave positive size\") whenever a thread matches before any insert: 30 of\n500 runs alone at adbf4e3b4.\n\nThe timestamp refresh now updates the entry in place (get_mut) instead of\ninserting it, so the placeholder is never recorded, and a tenant removed\nbetween the read and the refresh is not put back either. The returned\ntenant is unchanged.\n\ntest_match_on_a_tenantless_node_records_no_tenant matches 256 times on\nan empty tree and asserts no tenant is recorded; it fails with the\ninsert restored. The stress test passes 500 of 500 alone.\n\nCo-authored-by: perzhang@amd.com <perzhang@amd.com@pit2-vm-amd-xl-02.amd.pit2.tensorwave.lan>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>\nCo-authored-by: wanzhenchn <wanzhenchn@gmail.com>",
          "timestamp": "2026-11-23T18:10:04+08:00",
          "tree_id": "b4a45a324368aa3cef2f81fe387bb28b2e8301e5",
          "url": "https://github.com/ROCm/ATOM/commit/cabbc6a77dce28176cff49b5cea265e014733e39"
        },
        "date": 1795438572802,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9447,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45153588657 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9416 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.9052,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45153588657 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1713 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.8969,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45153588657 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1554 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "qichu-yun",
            "username": "qichu-yun",
            "email": "qichu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "de8d9d406ec8a0f64919186ec9d66430525b360a",
          "message": "feat(kimi-k3): fold the E8M0 per-1x128 q_b_proj quant into the MLA q/kv norm (#3402)\n\n* Kimi-K3: fold the E8M0 per-1x128 q_b_proj quant into the MLA q/kv norm\n\nUnder E8M0 block scales the MLA q_a/kv_a norm stood down to bf16 and\nq_b_proj quantized q in a second kernel. When aiter's fused_qk_rmsnorm\nemits E8M0 scales (FUSED_QK_RMSNORM_SUPPORTS_E8M0_GROUP_SCALE), the norm\nnow writes the fp8 q and its E8M0 scale directly; an older aiter keeps\nthe two-kernel path.\n\n* Kimi-K3 MLA E8M0: declare _fused_rms_fp8_quant functional for torch.compile\n\nWith an E8M0 scale among its outputs, the default \"unknown\" mutation wrapped\nit in an auto_functionalized_v2 that Inductor cannot remove (\"was not\nremoved\"), so the compiled model failed to build. The op writes only tensors\nit allocates: mutates_args=[]. The new test compiles the call.\n\n* Kimi-K3 DSpark: emit the E8M0 q_b_proj input from the draft's MLA q/kv norm\n\nThe draft's MLA q/kv norm fused q_b_proj's per-1x128 quant with FP32 scales\neven when q_b_proj runs E8M0 block scales (online per_block_fp8 with\nATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE=1), so every draft step ran an extra FP32\ncopy kernel and the FP32-scale blockscale GEMM. It now emits E8M0 scales as\nthe target's MLA does, and q_b_proj runs the E8M0 GEMM directly.\n\n* Kimi-K3 MLA E8M0: call the E8M0 norm directly; test the norms against torch\n\naiter#8017 selects E8M0 from the scale tensor's dtype and has no capability\nflag, so the MLA q/kv norm passes e8m0_scale whenever q_b_proj runs E8M0 block\nscales; the getattr probe and the bare `import aiter` go. The test skips only\nwithout aiter or a GPU, and also checks the q and kv norms within one bf16 ulp\nof torch's rms_norm and of the unfused bf16 norm. _is_e8m0_blockscale's\ndocstring no longer says the q/kv norm stands down.",
          "timestamp": "2026-11-23T16:54:18Z",
          "url": "https://github.com/ROCm/ATOM/commit/de8d9d406ec8a0f64919186ec9d66430525b360a"
        },
        "date": 1795455441281,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45213718956 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8916,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45213718956 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1956 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.887,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45213718956 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1448 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "Xin.Huang@amd.com",
            "name": "Xin Huang",
            "username": "gyohuangxin"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b73e5de9645f9e95218e148570d4370340e23443",
          "message": "Remove GLM-5.3 MXFP4 from accuracy CI (#3769)",
          "timestamp": "2026-11-24T13:39:32+08:00",
          "tree_id": "9a0fb2bd6f3313ddb1ca1b975a9940bf15987668",
          "url": "https://github.com/ROCm/ATOM/commit/b73e5de9645f9e95218e148570d4370340e23443"
        },
        "date": 1795502329534,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9462,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45334861481 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9447 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.8908,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45334861481 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611221510 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1463 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "honglie",
            "username": "yhl-amd",
            "email": "hyi@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "3598884c3b393dc6dae76af27ea9050df97e1da7",
          "message": "ci: run the vLLM and SGLang PR tests only for plugin changes or their labels (#3804)\n\n* ci: run the vLLM and SGLang PR tests only for plugin changes or their labels\n\nAn approval used to open the vLLM and SGLang accuracy matrices on every PR\noutside a short ignore list, so a core-only change queued both plugin\nmatrices behind its required gates. Scope them like the ATOMesh gate: an\ninclude list of the plugin's own code under atom/plugin/, its CI scripts,\nmodel list and release images. ci:vllm / ci:sglang / ci:full still ask for\nthem on any change; core-only changes are left to the nightly.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* ci: cover the plugin test scripts in the vLLM/SGLang include lists\n\nThe vLLM CI also runs atom_oot_test.sh and check_mtp_acceptance.sh, and the\nSGLang CI runs atom_sglang_test.sh and reads SGLANG_REF from\ndocker-release.yaml. With both an include and an ignore list, the gate now\nsays paths-not-included when nothing matched the include list, and\nignored-paths-only only when the ignore list dropped what it matched.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-24T16:27:12Z",
          "url": "https://github.com/ROCm/ATOM/commit/3598884c3b393dc6dae76af27ea9050df97e1da7"
        },
        "date": 1795548500803,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45434441460 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611241524 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9454 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.8992,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45434441460 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611241524 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1585 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "jiayyu@amd.com",
            "name": "Jiayun",
            "username": "jiayyu"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "c158b04c2895a01efff5250721ab2c452f78e0a3",
          "message": "feat(v4): mixed prefill/decode batching with DSpark (#2037)\n\n* Support mixed prefill/decode for DeepSeek V4 and DSpark\n\n* docs: fix scheduling quick reference table\n\n* docs(mixed): reconcile validation notes and review cleanup\n\n* test(mixed): run DSpark arithmetic and profile cleanup checks on CPU\n\n* fix(mixed): remove default-path overhead and exercise CPU contracts\n\n* fix(v4): preserve mixed indexer scales and decode scheduling budgets\n\n* fix(scheduler): reserve KV for short mixed prefill steps\n\n* test(mixed): exercise the constructed mixed input batch\n\n* fix(scheduler): reserve promoted remote decodes and restore default hot path\n\n* test(mixed): adapt warmup fixture to model setup refactor\n\n* fix(scheduler): recheck decode page capacity before continuing mixed prefill\n\n* fix(scheduler): settle mixed KV owners before prefill selection\n\n* fix(mixed): streamline host scheduling and unify profile bindings\n\n* fix(mixed): preserve request age and narrow lossless refusal\n\n* refactor(mixed): tighten runtime contracts and cover scheduling bounds\n\n* refactor(mixed): isolate metadata and preserve default scheduling paths\n\n* refactor(mixed): isolate default paths and share admission state\n\n* fix(dspark): guard optional separate-draft confidence scheduling\n\n* chore(mixed): complete new-file copyright headers\n\n* test(mixed): consolidate regression coverage\n\nMerge seven fragmented test files into their owning suites and share\nscheduler fixtures. Replace source-spelling checks with actual Config\nconstruction and optimized-Python refusal checks; exercise metrics and\ntracing through a real mixed batch. Preserve speculative rollback, KV\npressure, publication and profiling regressions.\n\nNo runtime, benchmark or workflow changes.\n\nValidation: Linux non-GPU 16700 passed; ROCm regression 271 passed; Black/Ruff/diff checks.\n\n* fix(mixed): share admission reservation and cover wiring\n\nRead the tick reservation from BlockManager for joint and lowered-hit\nadmission instead of copying it into each AdmissionProbe. Cover mixed\ndispatch binding, decode output slices, independent rejection counts,\nand direct/deferred joint admission in the existing regression suites.\nRemove the unused producer set and stale append-check names.\n\nValidation: Linux 16706 passed; ROCm 273 passed; mixed-on GSM8K 1256/1319; five targeted wiring mutants killed; Black/Ruff/diff checks.\n\n* fix(mixed): preserve preload accounting after main rebase\n\nApply the weight-cache daemon adjustment after taking the mixed profile\npeak, so the second non-PyTorch measurement does not undo main's\naccounting. Extend the existing memory-budget test for cached weights\nand adapt its builder to state-transfer slot initialization.\n\nValidation: Linux 17059 passed; ROCm 275 passed; mixed-on GSM8K 1256/1319; Black/Ruff/diff checks.\n\n* test(mixed): assert prefill token budget directly\n\nBind the selected limits once and compare its tokens explicitly in both\nmodes. The old conditional checked object truthiness in mixed mode.\n\nValidation: 151 related Linux tests passed; a zero-token negative control\nfails at the budget assertion; Black/Ruff/diff checks passed.",
          "timestamp": "2026-11-25T21:55:38+08:00",
          "tree_id": "17800b7d3673b2b627f4c51e56f1b039cca78156",
          "url": "https://github.com/ROCm/ATOM/commit/c158b04c2895a01efff5250721ab2c452f78e0a3"
        },
        "date": 1795621018737,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9492,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45628567248 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611241524 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9462 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8923,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45628567248 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611241524 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1425 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.8961,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45628567248 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611241524 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1342 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "yifehuan-amd",
            "username": "yifehuan",
            "email": "Yifeng.Huang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f3d0b30fbc076b178293838cf7059a1271258ef7",
          "message": "[Fix] Initialize V4.1 DSpark noise embedding before graph warmup (#3842)\n\n* fix(dsv41): initialize DSpark noise embedding before graph warmup\n\nSigned-off-by: yifehuan <yifehuan@amd.com>\n\n* fix(dsv41): prepare DSpark noise embedding after drafter load\n\nSigned-off-by: yifehuan <yifehuan@amd.com>\n\n* fix(dsv41): bind the DSpark noise row and anchors outside the custom all-reduce\n\nThe noise row was first embedded inside a draft graph's warmup, where the\ncustom all-reduce returns zeros, and was kept as zeros for every native draft.\n\n- Bind the shared embedding once on the first eager draft step (refused under\n  graph capture): a bf16 vocab-parallel table through the peer embedding mono\n  already maps, else the noise row by masked lookup + one NCCL all-reduce.\n- Read the anchors from their owner shards inside the block-state launch\n  (build_peer_block_state): no lookup and no all-reduce per draft step,\n  10-24 us saved at TP4/TP8, B 16-256, bit-identical.\n- Drop the prepare_for_serving hooks from the runner, drafter and proposer.\n\n* test(dsv41): guard the sharded noise-row tests behind the aiter importorskip\n\nThe two sharded tests imported atom.models.deepseek_v41.dspark directly, so\nthe non-GPU CI job (no aiter) failed at import instead of skipping them as it\nskips the other draft-model tests.\n\n---------\n\nSigned-off-by: yifehuan <yifehuan@amd.com>\nCo-authored-by: Lingpeng Jin <103567126+valarLip@users.noreply.github.com>",
          "timestamp": "2026-11-25T14:29:02Z",
          "url": "https://github.com/ROCm/ATOM/commit/f3d0b30fbc076b178293838cf7059a1271258ef7"
        },
        "date": 1795626723726,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9462,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45652077139 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611251520 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9416 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8923,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45652077139 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611251520 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1827 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.9007,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/45652077139 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611251520 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1751 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Hexiang Wang",
            "username": "whx-sjtu",
            "email": "56632993+whx-sjtu@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "380aeb8a094e6506ae08d31f6e0189af302420c5",
          "message": "Allocate Kimi's block-residual bank once per forward (#3577)\n\n* fix(page-checkpoint): reserve block 0 as null page when PAGE checkpoints are enabled\n\nSeveral attention kernels route discarded lanes through block 0 (the\nblock-table zero-padding target): sparse-index gather writes 0 for\nout-of-range top-k entries, the indexer's masked prefetch lanes read\nthere, and DSpark pad rows point there. This is safe while block 0\nholds ordinary fp8 KV, but PAGE state checkpoints store fp32/bf16\nstate bytes into KV-pool blocks, and the min-heap allocator hands out\nblock 0 first. When block 0 is a checkpoint unit, those \"harmless\"\nreads see fp8 NaN codes (0x7F/0xFF from the raw state bytes), poisoning\nthe attention row. Under DSpark verify with prefix caching this caused\ngarbled tool-call output on ~62% of affected DeepSWE tasks.\n\nFix: BlockPool.reserve_null_block() removes block 0 from the free set\nbefore any allocation. Called by BlockManager when PAGE checkpoints are\nenabled. Cost: one block out of thousands.\n\n* fix(cache): reserve null storage at pool construction\n\nUse allocatable block capacity for admission, limits, occupancy, and watermarks. Reserve the padding block whenever PAGE state storage exists, including when prefix caching is disabled, and keep the physical address bound for deferred-block accounting.\n\n* test(cache): reproduce sparse MLA reads beside raw state\n\n* style: align null-block test imports\n\n* fix(cache): warm checkpoint copies without writing pages\n\n* refactor(cache): share checkpoint warmup in the base builder\n\n* fix(vllm): bind inherited native checkpoint descriptors\n\n* Allocate Kimi's block-residual bank once per forward\n\n* Fix sliced block-residual bank slot writes\n\n* Bound Kimi residual reads and pipeline payloads\n\n* Stabilize Engram registration fixture page spans\n\n* Fix wide Kimi residual bank offsets\n\n* Preserve configured DCP size during pipeline initialization\n\n* Fuse closing residual bank writes into attention residual kernel\n\n* Read required DCP width directly and clarify residual closes\n\n* Remove unreachable Kimi residual bank copy fallback\n\n---------\n\nCo-authored-by: ZhiweiYan-96 <zhiwei.yan@amd.com>",
          "timestamp": "2026-11-27T14:42:31Z",
          "url": "https://github.com/ROCm/ATOM/commit/380aeb8a094e6506ae08d31f6e0189af302420c5"
        },
        "date": 1795799480697,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9575,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46031601049 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611271632 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.95 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46031601049 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611271534 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1387 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.8961,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46031601049 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611271534 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1327 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "yifehuan-amd",
            "username": "yifehuan",
            "email": "Yifeng.Huang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c543d1bdf8a67f7f635d40703858cff53501f92f",
          "message": "perf(v41 mono): TP8 layer kernel - seam x8 handoff, index select, MoE down take, PV merge (#3813)\n\n* mono polling: escalate the mailbox backoff only past ATOM_MONO_POLL_ESCALATE retries\n\nCOPY_SAFE (16 units, set beside KV copies) costs the layer kernel +3.6..3.9% TPOT\nat TP8 (G128) though a step's waits end in a few retries. With\nATOM_MONO_POLL_ESCALATE=N a wait's first N retries sleep one unit and only the\nlater ones the configured backoff, as the gfx1250 step escalates past\nBACKOFF_ROUNDS. Off by default; part of the JIT cache tag.\n\n* v41 mono K2b: the down stage's first take in one round trip, the route top-k without carried scores\n\ndown_y: thread 0 takes the arrival rank (DQ) and the first unit (DNQ) back to back\nand hands both over in one LDS word (take_down_rank_unit). The two atomics' words go\nthrough an opaque move: on a uniform address LLVM's atomic optimizer reads each result\nback at once, which was two agent-scope round trips in series before the CTA's first\nunit. A unit's next is still taken after it (down_y_run, then take_down_unit): taking\nit ahead let the first CTAs to arrive claim two units each and the last none (+6%), and\nplacing the first round by block made the CTAs that end ug late hold up their units (+3.5%).\n\nstage_route: a lane's keys sorted with their experts only, each winner's unbiased score\nread back from route_scores' LDS by its expert at the end (the same value, the same\ntop-k-order sum), and the round's max by in-row DPP rotations fused into v_max_i32_dpp\n(select.wave_max_key) instead of xor shuffles: the six rounds 224 -> 131 ISA lines.\nBit-identical routes.\n\nTP8 layer kernel, single node, fixed acceptance 3.51, short TPOT (133K / 400K), each\narm against the same run's base:\n- dq3 + top-k (049, 3 pairs): -1.22% / -1.39% (-33 / -38 us a step)\n- dq3 + top-k (032, 1 pair before the job's time limit): -1.33% / -1.20%\n- dq3 alone (049, 2 runs): -0.02% / -1.01%, -1.05% / -0.92%\n- top-k alone (4 runs on 032 / 227): mean -0.63% / -0.58%\nNeedle 83K / 133K / 300K (natural MTP): 3/3, as the base. The layer build compiles\n(TP8, fp8 / bf16 KV, sharded or not), 164 VGPRs, no new spills.\n\n* v41 mono K2a merge: the PV's blocks four a branch, a group's LDS reads together\n\n_merge_pv ran its 20 16-slot blocks a wave one branch each, so every block's\ntransposed V read and P read waited its own LDS round trip before its MFMA.\nNow PV_GROUP (4) blocks a branch: the group's reads issue together, then its\nfour MFMAs, one LDS round trip a group (5 a wave). A group's condition is its\nfirst block's (the slots holding keys are a prefix of the selection's and of\nthe window's, a group inside one of them), any block's across their boundary;\nan OR of a group's four held the kernel's SGPRs, at their 104, to 36 B of\nscratch, which the runtime refuses. A block without a key in a taken group\nadds exact +0 products (V +0 at its slots, P exp2(NEG - m) = +0): acc and\nthe output unchanged.\n\nLayer kernel, TP8, fixed acceptance 3.51, 049 + 086, two pairs each:\n-0.63% TPOT on average (133K / 400K: +0.31 / -1.32, -0.69 / -0.83);\nISA 18640 -> 18485 instructions, scratch 0, SGPR spills 220 as before.\nGSM400 gate (natural MTP): 3.392 tokens/step vs 3.319, GSM 0.9325 vs 0.945,\nneedle pass, within the gate's run-to-run spread (no API seed at T=0.01).\n\n* v41 mono K1 seam: the x8 rows' and codes' loads out together, one round trip\n\nload_seam_x8 copied the seam's normed rows into LDS with two rows_to_lds\ncalls, so the codes' loads went out only after the words' had landed and\nbeen stored: two device round trips after the X8F poll (G205 timeline: the\nwqkv side's rows in LDS 1.0 us after the flag). rows_to_lds_together\n(mono/device/ops.py) issues every spec's loads, then stores them; a\nside-effecting no-op after the loads keeps LLVM from sinking the codes'\nload past the words' stores (without it the ISA still read 4 loads, then 1).\nThe same words and codes land in the same LDS: the output is unchanged.\n\nLayer kernel, TP8, fixed acceptance 3.51, 049, three pairs (G208):\n133K -0.25% / 400K -0.47% TPOT, every pair faster (-0.17 / -0.19 / -0.40,\n-0.42 / -0.37 / -0.61); scratch 0, SGPR spills 220 as before.\n\n* v41 mono K1 seam: an ordinary layer's slices hand wqkv_a its x8, each word's code in its tag\n\nAn ordinary sharded layer (AttnPreBuild.slice_x8: it folds, feeds no\nindexer, takes no embedding) no longer runs the seam norm. Seam A's slices\nquantize x for wqkv_a themselves, as TK's QKV takes it:\nbf16(bf16(LIN) attn_w) without the attention rstd (q_norm and kv_norm\ncancel a row's scale), MXFP8 over the slice's 32 columns with ATOM's\nquantize_fp8 code. Each word goes to its destination rank's X8G with its\ngroup's E8M0 code in the high half of its tag (Mailbox.put_coded), and\nwqkv_a takes words and codes in one poll (Mailbox.poll_coded): no LIN /\nLSSQ push, no norm stage, no X8 flag, no second round trip for the codes.\nThe slice's norm weights go out with its first loads (at the quantization\nthey were a load on every slice's path), and with the norm's CTAs free the\ngate blocks move onto slice CTAs 16.. and wqkv_a starts at CTA 160, so q's\n96 tasks sit on CTAs no slice holds (their weights were out only past the\nslice: those tasks ended the stage 1 us late).\n\nTPOT against 6f918444, TP8, one request, fixed acceptance 3.51, 133K /\n400K: the probe (sx8e) -0.51 / -0.32% (3 rounds, 049), -1.07 / -0.57%\n(3 rounds, 049), -0.81 / -0.79% (1 round, 140); this code -1.28 / -0.40%\n(3 pairs, 049). Without the placement -0.49 / -0.64%. Not bit-exact (x8\nwithout the rstd): GSM400 gate 4 runs 0.924 (0.9175 .. 0.935), tokens a\nstep 3.333, needle 8/8; HEAD 0.929 / 3.326 / 8/8.\n\n* v41 mono K2a index: a candidate producer's top-512 over every column beside its blk tree\n\nThe candidate producer (the c1 layer) ranked its row's columns only after\nits blk tree had picked the top 2048 blocks and compacted their rows: blk\nL0 -> blk L1 + compaction -> sel L0 -> sel L1, all serial (G232: ~33 us of\nthe layer's index stage at 133K). The attention waits on the selection\nalone; the blocks and the compaction are read only by the later REINDEX\nlayers (after the launch, _candidate_table). Its selection now takes every\ncolumn as a FULL row's tree, on CTAs from PROD_SEL0 = 48 (past the blk\ntree's first level), so it runs beside the blk tree instead of after it.\nSame answer: every top-512 row lies in a block whose maximum reaches it,\nso among the top-2048 blocks (index_plan.compacts), ties to the lower\ncolumn in both.\n\nPast PROD_FULL_MAX = 32 segments (262144 columns) the full tree's first\nlevel outgrows the grid beside the blk tree (400K: 49 segments, 294 tasks)\nand ran slower (+0.5 .. +0.8%), so a wider row keeps the compacted path.\n\nTimeline (133K): the c1 layer's index stage -8.65 us, its end -8.3 us.\nTPOT against aa60187a, fixed acceptance 3.51, 6 pairs on two nodes:\n133K -0.58% (median -0.36%, 5 of 6 negative), 400K -0.11% (median\n-0.03%). Bit-exact.\n\n* v41 mono K2a index: no in-place compact beside the full-column tree\n\nA candidate producer's blk tree compacted each long row's candidate\nblocks into the front of its ilog row in place (_compact). Since c1pb\nits selection takes every column beside that tree (PROD_FULL_MAX), and\nthere the compaction raced the full tree's level-0 reads of the same\nrow: it rewrote columns those tasks could still be reading, and nothing\nread what it wrote (a REINDEX layer scores its candidates afresh into\nilog). The compaction now runs only where the selection ranks the\ncompacted columns (_wide, the same test run_indexer makes); icout and\nICRDY go out as before.\n\nA wait in _compact for the full tree's level-0 lists would deadlock:\npast 208 lists the full tree's tasks wrap onto CTAs 0..47, which hold\nthe compacting blk tasks.\n\nMeasured (G264b, 049): natural-MTP gate GSM 0.93, needle 133K / 400K\nfound, tokens/step 3.295; first TPOT pair 133K -0.93%, 400K -0.17%.\nContract S=6 holds; 423 CPU tests pass.\n\n* v41 mono K2a index: the radix select's first round a window around last step's k-th\n\nEach selection list keeps its previous step's k-th order key as an\nanchor, in a block the runner places in front of each selecting\nlayer's isel (index_plan.anchor_bytes; zero at first: a miss). The\nfirst round bins the keys whose top 16 bits lie within 127 of the\nanchor's into 254 bins, the window's top and bottom as the two outer\nones. When the k-th lands inside the window, the prefix and the\nremaining count are exactly what rounds 0 and 1 would leave, and only\nrounds 2 and 3 run; otherwise the four rounds run as before. A zero,\nstale or garbage anchor only misses, so the selection is exact either\nway (python model: 36k cases incl. ties, +-0, +-inf, NaN).\n\nMeasured on fe31e33b: TPOT 6 pairs (049 / 140), 133K -0.45% (all six\nnegative), 400K -0.14%; natural-MTP gates GSM 0.94 / 0.9525, needle\n133K / 400K found, tokens/step 3.275 / 3.292. The timeline shows the\nc0 index stage 0.5-0.9 us earlier a layer (a hit saves radix round 1).\nContract S=6 holds; 423 CPU tests pass. The runner asserts a step's\nrows <= ANCHOR_ROWS (64).\n\n* mono polling: escalate the mailbox backoff by default, no switch\n\nA mailbox wait's first POLL_ESCALATE (32) retries sleep one unit, only its\nlater ones POLL_SLEEP_UNITS, whenever the backoff is above 1: the\nATOM_MONO_POLL_ESCALATE switch is gone. A step's waits end in a few\nretries, so COPY_SAFE's 16 (set beside KV copies) now spaces the long\nwaits alone. At COPY_SAFE the TP8 layer kernel's TPOT is 2.5 .. 3.7%\nbelow a fixed 16 on three nodes (133K / 400K), within 0.6% of the\ndefault 4's.\n\nHang reproducer (tools/mono_mailbox_copy_repro.py --mode side --repeats\n1024, one GPU a process, 300 s watchdog, every round with a GPU event-window\noverlap): on #3350's code, where 4 hung 2/2 (rounds 8 and 18), the same\nescalation passed 16/16 and a fixed 16 13/13. On this code even 1 and 4 pass\n(#3736's sync rework), so its escalated 24/24 and fixed-16 24/24 prove\nnothing alone.\n\n* tools/mono_mailbox_copy_repro: zero K1's ibound and numa_word\n\nSince #3736 K1's ABI has ibound and numa_word, which the reproducer gave\nneither a buffer nor a zero: it failed in setup (\"K1 ABI fields without\na buffer or a zero\") and then waited for the watchdog. Its K1 feeds no\nindex and keeps no dual-copy region (region_addrs reads no numa_word\nthen), so both are 0. --setup-only, mono-alone and side runs complete.\n\n* v41 mono K1 seam: slice_x8 at most 12 rows\n\nwqkv_a's poll of a slice_x8 build's words (load_slice_x8) takes every\nrow's quads at once: at 18 and 24 rows (a 16-row tile, 20 quads a\nthread) the K1 took 256 VGPRs and spilled 28 B of scratch, which the\nwidths refuse, so a step of 3 or 4 requests took the original path\n(seen as \"V4.1 mono decode declined the 18-row / 24-row build\"). A\nbuild of more than SLICE_X8_MAX_TOKENS (12) rows keeps the seam norm,\nas before slice_x8: scratch 0 at 18 / 24 rows (132 / 136 VGPRs), 6 and\n12 rows unchanged (slice_x8, 140 / 214 VGPRs).\n\n* mono polling: drop the escalation, main's backoff again\n\nThe escalation's retry counter in _spin pushed the layer kernel past its\nSGPRs: the 5-row sharded FP8-KV build spilled 36 B of scratch (SGPRs at\n104), and at server start the 5- and 6-row layer builds were \"rebuilt\nlean\", +6.8% / +6.3% TPOT at 133K / 400K on 140 (one pair, against\n9c08cccc, default backoff 4). Polling is main's again: 4 by default, 16\n(COPY_SAFE) where a KV transfer or offload connector copies beside the\nkernels; polling.py is main's and _spin sleeps POLL_SLEEP_UNITS on every\nretry. The layer builds at 5 and 6 rows (TP8, FP8 / BF16 KV, sharded or\nnot) take the same VGPRs / SGPRs as 9c08cccc's, none with scratch.\n\n* mono polling: COPY_SAFE only where a connector copies beside the forward\n\nConfig set the Mono mailbox spacing to COPY_SAFE (16) for any KV transfer\nor offload connector. The hold it guards against (ROCm/ATOM#3369) needs a\ncopy kernel running beside a Mono grid: the copy's small workgroups keep\nCUs the grid's last CTAs need while the resident CTAs' polls starve the\ncopy's loads. Isolated with the reproducer on #3350-era code: no hold when\nthe side kernel touches no memory, when it is CU-masked to half the CUs (or\nto CUs disjoint from the grid's), or when the polls are light. The\nMooncake connector's DeepSeek-V4.1 copies (slot regions: no landing, no KV\nor index staging) are two device copies of a compressor-state slot on the\nforward's stream, so they never run beside the Mono launches; the PD\ndecode paid COPY_SAFE's 3.6 .. 3.9% TPOT for nothing.\n\n_kv_copies_beside_mono leaves the spacing at the default for Mooncake with\nDeepSeek-V4.1 and keeps COPY_SAFE for every other connector. The connector\nnow issues those two copies on the stream `set_forward_stream` reports\n(RapidServe's per-forward stream), else the current stream as before, and\nwaits for the producer's gather with an event on that stream.\n\n* Mooncake matched rails: register every rail engine at startup, in parallel\n\nWith ATOM_MOONCAKE_MATCHED_RAILS, a producer rank created each extra rail's\nengine lazily on the first transfer to that rail, under the pool lock, and\nregistered the KV chunks one at a time. On MI355X/ionic with HIP dma-buf that\nis about 1 s of kernel time per 2 GiB chunk: 61-138 s per rail for 131 chunks,\nseven rails per rank in turn. The registration holds the process mmap lock,\nso the serving thread blocked in mmap/munmap, the forward stalled, and the\nfirst transfers passed their 120 s deadline (PD 4P8D, first request never\nreturned; 40 minutes after it, 22 of 28 rails were registered).\n\nRailEnginePool.build_all() now builds every configured rail when the\nconnector registers its KV caches: all rails in parallel, each with\nbatch_register_memory (Mooncake's threaded registration, which takes the\nprimary 6-15 s), falling back to one-by-one registration with exact rollback.\nA rail that fails stays failed, as before. get() keeps the lazy path for a\npool that was not built.\n\n* mono V4.1: warm an index layer's code into every XCD's L2 at kernel entry\n\nAn index-layer build (c0/c1/c2) carries 296-308 KB of code and runs once a\ndecode step, tens of MB of weight streaming after its previous launch, so\nits I-cache misses go to HBM. At entry, wave 7 of CTAs 248..255 (one per XCD)\nreads a dword of every 128 B line of the kernel's own text into its XCD's\nL2: from the pc (s_getpc_b64) to lld's _etext, through a buffer whose\nrecords end at the text, so nothing past the code object is read. Those CTAs\nhold no slice, gate or seam-norm task; their first wait is the normed rows.\nOrdinary-layer builds are byte-identical.\n\nShort TPOT, TP8, fp8 KV, fp4 index, fixed acceptance 3.51, 3 pairs each:\n- G287 (092): 133K -0.51%, 400K -0.62% (6 of 6 pairs negative).\n- G288 (049): -0.20% / +0.02% against the base, and -0.53% / -0.24%\n  against a same-layout control (the code present, the warm never run).\n  The ~0.5-0.9 KB the warm adds to an index build shifts the rest of its\n  code; on 049 that layout change alone costs ~+0.3%.\n- G289: natural GSM400 gate 0.9375, needle 133K/400K found, 3.31\n  tokens/step (no numeric change).\n\n* mono V4.1 down stage: MID poll first, DY / SDO stores after the chains\n\ngfx950's vmcnt counts loads and stores in issue order, so any wait also\ncovers every older op. Two consequences showed up in the down stage's ISA:\n\n- down_y_unit issued the first task's weights before the slot's MID poll,\n  so the poll's first check waited for those weights. The other tasks'\n  weights then went out only after the poll returned.\n- Each task's DY stores (and each shared task's SDO store) sat ahead of the\n  next task's weight wait, so that wait also covered the stores'\n  cross-XCD acks.\n\nNow:\n- Mailbox.poll takes `between`, loads issued after the poll's first pass\n  and before its check (_spin_first). down_y_unit issues the scale blocks\n  and every task's weights there, and the first check waits on the poll's\n  own loads alone (vmcnt(14) in the s6 ISA).\n- down_y_unit runs every task's chains before any DY store.\n- shared_down_unit holds each task's SDO word and stores them at the unit's\n  end.\n\nMeasured with an in-process same-ISA A/B (Thue-Morse step labels, roles\nswapped by request, TP8 single node, 3585 steps an arm; host A/A\n-1.66 +- 0.62 us/step):\n- all three: -16.3 +- 1.3 and -17.0 +- 1.8 us/step (about -0.6%)\n- any one alone: not resolved\n- dropping any one of the three costs 5.5 to 8.8 us/step\n\nProcess-level short TPOT could not resolve the change (2SE 0.2 to 1.2%).\nIt is bit-exact by construction: only issue order changes. GSM400 natural\ngate 0.94.\n\n* mono V4.1: region addresses computed at their use, freeing SGPRs\n\nA layer kernel's ~100 mailbox region addresses were summed once, when the\ncontext was made, and held to their last use at the 104-SGPR cap (lane\nspills, and scratch a little past it). `sync.fresh_s64` now passes a\nregion's base through an `s_mov_b64` whose asm string LLVM cannot merge\nacross stages, so each address is computed where it is used. A call site's\nstring (`_site`) is shared by a `range_constexpr` loop's unrolled\niterations. The kernel's late-read kernel arguments go through it once at\nentry, so no merged kernarg tuple is held across the kernel.\n\nThe strings' counters restart at each trace (a new MLIR context), so a\nkernel's IR, and FlyDSL's cache key from it, depend on its own trace\nalone: a rebuild hits the cache.\n\nLane-varying bases (col_gather's per-lane peer, the indexer's replicated\n`rdone`) keep `fresh=False`: forcing them uniform sent every push to one\nrank.\n\nSGPR spills: s6 265 -> 49, s12 239 -> 70, s24 210 -> 113, draft ~250 -> 42.\nTP8 single node: TPOT 400K -0.58% (6/6 pairs), 133K -0.28% (5/6); AgentX\nC1 matched requests -0.95% (n = 164, 83% faster); GSM400 gate 0.94.\n\n* mono V4.1: warm every layer build's code into each XCD's L2\n\nThe entry warm of 74f23800 ran in the index layers only, on the view that an\nordinary layer's ~100 KB of code, launched every layer, stays in L2. It\ndoes not: a whole layer of weights streams through L2 between two launches\nof the same code. Every layer build now warms its code at entry: one wave of\neach of the last 8 CTAs (one an XCD), which hold no slice, gate or seam norm\ntask. The function is renamed `warm_layer_code` accordingly.\n\nSame-ISA in-process A/B (switch word, Thue-Morse labels, role swap), TP8:\n-7.0 +- 2.0, -7.4 +- 0.9 and -9.0 +- 1.2 us/step on two nodes. The\ncompile-time build shows no TPOT regression (133K -0.24%, 400K -0.54%).\n\n* mono V4.1 merge: pad V's LDS blocks to 2600 words, one bank per landing lane\n\nThe merge lands V as [8-column block][key][8 columns]. A block of\nATTENTION_KEYS_MAX keys is 10 240 B, 0 mod 256 B, so a 16-byte landing\nstore's 8 lanes of one key, one in each of 8 blocks, hit the same banks\n(8-way). V_SLOTS = ATTENTION_KEYS_MAX + 10 makes the block stride 10 400 B:\ndistinct banks. The PV's transposing reads stay 2-way either way. Addresses\nkeep the unpadded form (slots, then words), so the keys' offsets remain the\nstores' and reads' immediates and the land/gather interleave is unchanged.\nLayout only: bit-exact.\n\nTP8, torch profiler, 3 rounds against the same build unpadded: index layers\nc0 -0.69 / -0.73 and c2 -0.77 / -0.65 us a launch (133K / 400K, all 12\nper-round pairs negative), about -5 us a step; ordinary layers within\n+-0.1.\n\n* mono V4.1 route: one wave builds the route table (a DPP / permlane bitonic sort), one barrier\n\nUnder TP with a step's picks a lane of one wave (ep == 1, picks <= 64),\nload_route builds the table on wave 0: the (expert, pick) keys sorted by a\nbitonic network whose partners are DPP and v_permlane*_swap, no LDS and no\nbarrier, then the slots, U and the pick tiles from ballots. The token\nbitmaps' path (load_route_bitmaps) stays for the other steps. Both lay out\nthe same words.\n\nGPU unit test: 57344 random routes, 0 mismatches against the bitmaps' table.\nNatural-MTP gate x2: GSM400 0.94 / 0.945, needles found at 133K and 400K,\ntokens per step 3.555 / 3.535.\nTP8 profiler (2 rounds, 133K / 400K): ordinary layer -0.27 / -0.22 us,\nevery layer kind faster, about -12 us a step over the layers.\nTP4: ordinary -0.08 / -0.16 us (within noise; no regression).\n\n* mono V4.1 router: a LIN / LSSQ poll retry re-loads only each lane's stale specs\n\nThe router's seam poll (48 CTAs x 512 threads x 7 tagged specs, about 2.2 MB\na pass) re-read every spec on each retry. Mailbox.poll(stale_only=True) keeps\na settled spec's words and drops its load: the offset is moved past the\nbuffer resource's record count, so the hardware returns zeros without a memory\naccess. Only the specs still at an old tag go out again. The retry's loads all\nissue before the merging selects (sched_barrier), as in-order vmcnt would\notherwise wait for them one at a time. Same words and same tag checks:\nbit-exact. Only the router's LIN / LSSQ poll uses it.\n\nNatural-MTP gate x2: GSM400 0.9325 / 0.9375, needles found at 133K and 400K,\ntokens per step 3.540 / 3.542.\nTP8 profiler, 8 rounds on two nodes (133K / 400K): ordinary layer\n-0.15 / -0.04 us, index layers -0.14 .. -0.46, about -7.6 / -3.4 us a step.\nTP4: ordinary -0.42 / -0.40 us, about -13 us a step.\n\n* mono V4.1 seam A: a slice unit's first loads at kernel entry, before the peer tables (TP8)\n\nEvery slice unit's path had one cold round trip in series before its first\ndata load: the peer-table loads at kernel entry and their waits\n(readfirstlane), then the slice's norm weights, mix weights, rows and pend.\nAt TP8 the layer kernel now issues the seam A slice unit's loads first\n(slice_entry_prefetch), on the CTA's own task, so the two round trips\noverlap. A CTA without a slice unit loads out of the buffers' range (no\nmemory access). The loaders keep their earlier statement order on every\npath that does not prefetch, so TP4, index-layer and other builds trace as\nbefore (byte-identical layer kernels at TP4 s5/s6/s12). Same words: bit-exact.\n\nNatural-MTP gate x2 on these exact kernels: GSM400 0.9375 / 0.9375, needles\nfound at 133K and 400K, tokens per step 3.524 / 3.616.\nTP8 profiler (4 rounds, 133K / 400K): ordinary layer -0.28 / -0.26 us, all\n8 rounds negative; step graph -11.7 / -7.8 us.\nTP4: neutral to slightly positive but inconsistent over two runs, so off.\n\n* mono V4.1 attention: this step's window rows as tagged pairs (KVT), no KRDY drain or flag (TP8)\n\nThe scores' window chunk waited for this step's window rows through KRDY: the\nkv_norm CTA stored the row into kvrow, drained its stores (s_waitcnt vmcnt(0),\nbarrier), put the flag, and the score wave polled the flag, then loaded the\nrows (DMA to LDS) in a second round trip. That path ended the score stage in\nalmost every sample, about 0.5 us behind the q path.\n\nWhere window_rows_tagged (TP8, FP8 pool, no indexer / compressor / token\nparallel / DSpark block, at most 8 rows), kv_norm puts the row as tagged\npairs instead (KVT, K1's tag, a dual region): a data word a pair, its group's\nE8M0 code in the tag's high half (Mailbox.put_coded). No kvrow copy, no\ndrain, no KRDY. The readers poll the words themselves:\n- the score: a one-chunk task's waves 4 .. 7 hold no keys; wave 4 + i polls\n  the step rows among wave i's 16 slots (Mailbox.poll_need: a row the slots\n  do not hold loads out of range and never holds the batch) into its own LDS\n  rows, the codes gathered by DPP, before _q_shared's first barrier. Wave i\n  reads a step row's words and codes there. Its DMA and its q step no longer\n  wait behind the flag.\n- the merge: a step-row slot's 8 columns are one quad of KVT, its code from\n  the tag.\nSame words and codes as kvrow's planes: bit-exact. Every other build keeps\nKRDY and kvrow and traces as before (index / compressor layers, TP4, s12 /\ns24, BF16 pools: byte-identical layer kernels).\n\nGPU unit test (kv_norm's pairs vs kvrow's planes; scores and merge with KVT\nvs KRDY + kvrow over random requests, window counts and selections):\n384 cases each (writer, score, merge), 0 mismatches; the negative control (one row flipped) mismatched\nexactly its readers.\nNatural-MTP gate x6 on these exact kernels: GSM400 0.945 / 0.925 / 0.925 /\n0.94 / 0.935 / 0.9375 (mean 0.935; same-day baseline mean 0.937), needles\nfound at 133K and 400K every run, tokens per step natural (3.52 .. 3.64).\nTP8 profiler (8 rounds on two nodes, 133K / 400K): ordinary layer\n-0.38 / -0.49 us, 16 of 16 rounds negative; step graph -12.7 / -22.8 us\nand -6.8 / -11.5 us.\n\n* mono V4.1: its mailbox and device helpers in its own kernels; shared files back to main\n\nThis branch changed files every mono model shares: atom/mono/device/sync.py\n(region addresses computed at each use, for every model's kernels, and the\nmailbox waits only V4.1 calls), device/ops.py and device/select.py\n(helpers only V4.1 calls), and dsa_indexer/select.py (a fresh=False the\nsync change required). It also carried PD / Mooncake fixes (atom/config.py,\nthe Mooncake connector and its rail engine pool, their tests) and an update\nof the mailbox copy reproducer tool, none of it monokernel work.\n\nAll of those files are main's again. What the V4.1 kernels need from them\nmoved, verbatim, under atom/models/deepseek_v41/mono/kernels/:\n\n- mailbox.py: FreshAddr, a region address whose value is computed at each\n  use from a fresh_s64 base (fresh=False for a lane-varying base); its\n  sreg / dreg / preg; region_addrs, device.numa's over FreshAddr regions;\n  fresh_s64 / fresh_s32; and Mailbox, sync.Mailbox with put_coded,\n  poll_coded, poll_need and poll's between / stale_only\n- code_warm.py: code_tail and warm_code, a layer's code read into L2\n- lds_rows.py: rows_to_lds_together\n- wave_max.py: wave_max_key\n\nEvery V4.1 kernel imports them from there; the unchanged sync names it\nuses (POLL_MAX, Quad, publish) still come from sync. The other models'\nkernels, the DSA indexer and the shared LM head that V4.1's head_launch\nbinds build from main's sync again.\n\n* mono V4.1: black and ruff clean\n\nDrop four unused noqa directives (E731 is not enabled: RUF100) in\nattn_pre.py and layer.py, and black 26.10.1's one-line form of the route\nword select in moe.py.",
          "timestamp": "2026-11-28T05:02:01Z",
          "url": "https://github.com/ROCm/ATOM/commit/c543d1bdf8a67f7f635d40703858cff53501f92f"
        },
        "date": 1795884694826,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9538,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46163748014 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611281544 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9492 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.9022,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46163748014 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611281544 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1501 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.8961,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46163748014 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611281544 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1259 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "yifehuan-amd",
            "username": "yifehuan",
            "email": "Yifeng.Huang@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c543d1bdf8a67f7f635d40703858cff53501f92f",
          "message": "perf(v41 mono): TP8 layer kernel - seam x8 handoff, index select, MoE down take, PV merge (#3813)\n\n* mono polling: escalate the mailbox backoff only past ATOM_MONO_POLL_ESCALATE retries\n\nCOPY_SAFE (16 units, set beside KV copies) costs the layer kernel +3.6..3.9% TPOT\nat TP8 (G128) though a step's waits end in a few retries. With\nATOM_MONO_POLL_ESCALATE=N a wait's first N retries sleep one unit and only the\nlater ones the configured backoff, as the gfx1250 step escalates past\nBACKOFF_ROUNDS. Off by default; part of the JIT cache tag.\n\n* v41 mono K2b: the down stage's first take in one round trip, the route top-k without carried scores\n\ndown_y: thread 0 takes the arrival rank (DQ) and the first unit (DNQ) back to back\nand hands both over in one LDS word (take_down_rank_unit). The two atomics' words go\nthrough an opaque move: on a uniform address LLVM's atomic optimizer reads each result\nback at once, which was two agent-scope round trips in series before the CTA's first\nunit. A unit's next is still taken after it (down_y_run, then take_down_unit): taking\nit ahead let the first CTAs to arrive claim two units each and the last none (+6%), and\nplacing the first round by block made the CTAs that end ug late hold up their units (+3.5%).\n\nstage_route: a lane's keys sorted with their experts only, each winner's unbiased score\nread back from route_scores' LDS by its expert at the end (the same value, the same\ntop-k-order sum), and the round's max by in-row DPP rotations fused into v_max_i32_dpp\n(select.wave_max_key) instead of xor shuffles: the six rounds 224 -> 131 ISA lines.\nBit-identical routes.\n\nTP8 layer kernel, single node, fixed acceptance 3.51, short TPOT (133K / 400K), each\narm against the same run's base:\n- dq3 + top-k (049, 3 pairs): -1.22% / -1.39% (-33 / -38 us a step)\n- dq3 + top-k (032, 1 pair before the job's time limit): -1.33% / -1.20%\n- dq3 alone (049, 2 runs): -0.02% / -1.01%, -1.05% / -0.92%\n- top-k alone (4 runs on 032 / 227): mean -0.63% / -0.58%\nNeedle 83K / 133K / 300K (natural MTP): 3/3, as the base. The layer build compiles\n(TP8, fp8 / bf16 KV, sharded or not), 164 VGPRs, no new spills.\n\n* v41 mono K2a merge: the PV's blocks four a branch, a group's LDS reads together\n\n_merge_pv ran its 20 16-slot blocks a wave one branch each, so every block's\ntransposed V read and P read waited its own LDS round trip before its MFMA.\nNow PV_GROUP (4) blocks a branch: the group's reads issue together, then its\nfour MFMAs, one LDS round trip a group (5 a wave). A group's condition is its\nfirst block's (the slots holding keys are a prefix of the selection's and of\nthe window's, a group inside one of them), any block's across their boundary;\nan OR of a group's four held the kernel's SGPRs, at their 104, to 36 B of\nscratch, which the runtime refuses. A block without a key in a taken group\nadds exact +0 products (V +0 at its slots, P exp2(NEG - m) = +0): acc and\nthe output unchanged.\n\nLayer kernel, TP8, fixed acceptance 3.51, 049 + 086, two pairs each:\n-0.63% TPOT on average (133K / 400K: +0.31 / -1.32, -0.69 / -0.83);\nISA 18640 -> 18485 instructions, scratch 0, SGPR spills 220 as before.\nGSM400 gate (natural MTP): 3.392 tokens/step vs 3.319, GSM 0.9325 vs 0.945,\nneedle pass, within the gate's run-to-run spread (no API seed at T=0.01).\n\n* v41 mono K1 seam: the x8 rows' and codes' loads out together, one round trip\n\nload_seam_x8 copied the seam's normed rows into LDS with two rows_to_lds\ncalls, so the codes' loads went out only after the words' had landed and\nbeen stored: two device round trips after the X8F poll (G205 timeline: the\nwqkv side's rows in LDS 1.0 us after the flag). rows_to_lds_together\n(mono/device/ops.py) issues every spec's loads, then stores them; a\nside-effecting no-op after the loads keeps LLVM from sinking the codes'\nload past the words' stores (without it the ISA still read 4 loads, then 1).\nThe same words and codes land in the same LDS: the output is unchanged.\n\nLayer kernel, TP8, fixed acceptance 3.51, 049, three pairs (G208):\n133K -0.25% / 400K -0.47% TPOT, every pair faster (-0.17 / -0.19 / -0.40,\n-0.42 / -0.37 / -0.61); scratch 0, SGPR spills 220 as before.\n\n* v41 mono K1 seam: an ordinary layer's slices hand wqkv_a its x8, each word's code in its tag\n\nAn ordinary sharded layer (AttnPreBuild.slice_x8: it folds, feeds no\nindexer, takes no embedding) no longer runs the seam norm. Seam A's slices\nquantize x for wqkv_a themselves, as TK's QKV takes it:\nbf16(bf16(LIN) attn_w) without the attention rstd (q_norm and kv_norm\ncancel a row's scale), MXFP8 over the slice's 32 columns with ATOM's\nquantize_fp8 code. Each word goes to its destination rank's X8G with its\ngroup's E8M0 code in the high half of its tag (Mailbox.put_coded), and\nwqkv_a takes words and codes in one poll (Mailbox.poll_coded): no LIN /\nLSSQ push, no norm stage, no X8 flag, no second round trip for the codes.\nThe slice's norm weights go out with its first loads (at the quantization\nthey were a load on every slice's path), and with the norm's CTAs free the\ngate blocks move onto slice CTAs 16.. and wqkv_a starts at CTA 160, so q's\n96 tasks sit on CTAs no slice holds (their weights were out only past the\nslice: those tasks ended the stage 1 us late).\n\nTPOT against 6f918444, TP8, one request, fixed acceptance 3.51, 133K /\n400K: the probe (sx8e) -0.51 / -0.32% (3 rounds, 049), -1.07 / -0.57%\n(3 rounds, 049), -0.81 / -0.79% (1 round, 140); this code -1.28 / -0.40%\n(3 pairs, 049). Without the placement -0.49 / -0.64%. Not bit-exact (x8\nwithout the rstd): GSM400 gate 4 runs 0.924 (0.9175 .. 0.935), tokens a\nstep 3.333, needle 8/8; HEAD 0.929 / 3.326 / 8/8.\n\n* v41 mono K2a index: a candidate producer's top-512 over every column beside its blk tree\n\nThe candidate producer (the c1 layer) ranked its row's columns only after\nits blk tree had picked the top 2048 blocks and compacted their rows: blk\nL0 -> blk L1 + compaction -> sel L0 -> sel L1, all serial (G232: ~33 us of\nthe layer's index stage at 133K). The attention waits on the selection\nalone; the blocks and the compaction are read only by the later REINDEX\nlayers (after the launch, _candidate_table). Its selection now takes every\ncolumn as a FULL row's tree, on CTAs from PROD_SEL0 = 48 (past the blk\ntree's first level), so it runs beside the blk tree instead of after it.\nSame answer: every top-512 row lies in a block whose maximum reaches it,\nso among the top-2048 blocks (index_plan.compacts), ties to the lower\ncolumn in both.\n\nPast PROD_FULL_MAX = 32 segments (262144 columns) the full tree's first\nlevel outgrows the grid beside the blk tree (400K: 49 segments, 294 tasks)\nand ran slower (+0.5 .. +0.8%), so a wider row keeps the compacted path.\n\nTimeline (133K): the c1 layer's index stage -8.65 us, its end -8.3 us.\nTPOT against aa60187a, fixed acceptance 3.51, 6 pairs on two nodes:\n133K -0.58% (median -0.36%, 5 of 6 negative), 400K -0.11% (median\n-0.03%). Bit-exact.\n\n* v41 mono K2a index: no in-place compact beside the full-column tree\n\nA candidate producer's blk tree compacted each long row's candidate\nblocks into the front of its ilog row in place (_compact). Since c1pb\nits selection takes every column beside that tree (PROD_FULL_MAX), and\nthere the compaction raced the full tree's level-0 reads of the same\nrow: it rewrote columns those tasks could still be reading, and nothing\nread what it wrote (a REINDEX layer scores its candidates afresh into\nilog). The compaction now runs only where the selection ranks the\ncompacted columns (_wide, the same test run_indexer makes); icout and\nICRDY go out as before.\n\nA wait in _compact for the full tree's level-0 lists would deadlock:\npast 208 lists the full tree's tasks wrap onto CTAs 0..47, which hold\nthe compacting blk tasks.\n\nMeasured (G264b, 049): natural-MTP gate GSM 0.93, needle 133K / 400K\nfound, tokens/step 3.295; first TPOT pair 133K -0.93%, 400K -0.17%.\nContract S=6 holds; 423 CPU tests pass.\n\n* v41 mono K2a index: the radix select's first round a window around last step's k-th\n\nEach selection list keeps its previous step's k-th order key as an\nanchor, in a block the runner places in front of each selecting\nlayer's isel (index_plan.anchor_bytes; zero at first: a miss). The\nfirst round bins the keys whose top 16 bits lie within 127 of the\nanchor's into 254 bins, the window's top and bottom as the two outer\nones. When the k-th lands inside the window, the prefix and the\nremaining count are exactly what rounds 0 and 1 would leave, and only\nrounds 2 and 3 run; otherwise the four rounds run as before. A zero,\nstale or garbage anchor only misses, so the selection is exact either\nway (python model: 36k cases incl. ties, +-0, +-inf, NaN).\n\nMeasured on fe31e33b: TPOT 6 pairs (049 / 140), 133K -0.45% (all six\nnegative), 400K -0.14%; natural-MTP gates GSM 0.94 / 0.9525, needle\n133K / 400K found, tokens/step 3.275 / 3.292. The timeline shows the\nc0 index stage 0.5-0.9 us earlier a layer (a hit saves radix round 1).\nContract S=6 holds; 423 CPU tests pass. The runner asserts a step's\nrows <= ANCHOR_ROWS (64).\n\n* mono polling: escalate the mailbox backoff by default, no switch\n\nA mailbox wait's first POLL_ESCALATE (32) retries sleep one unit, only its\nlater ones POLL_SLEEP_UNITS, whenever the backoff is above 1: the\nATOM_MONO_POLL_ESCALATE switch is gone. A step's waits end in a few\nretries, so COPY_SAFE's 16 (set beside KV copies) now spaces the long\nwaits alone. At COPY_SAFE the TP8 layer kernel's TPOT is 2.5 .. 3.7%\nbelow a fixed 16 on three nodes (133K / 400K), within 0.6% of the\ndefault 4's.\n\nHang reproducer (tools/mono_mailbox_copy_repro.py --mode side --repeats\n1024, one GPU a process, 300 s watchdog, every round with a GPU event-window\noverlap): on #3350's code, where 4 hung 2/2 (rounds 8 and 18), the same\nescalation passed 16/16 and a fixed 16 13/13. On this code even 1 and 4 pass\n(#3736's sync rework), so its escalated 24/24 and fixed-16 24/24 prove\nnothing alone.\n\n* tools/mono_mailbox_copy_repro: zero K1's ibound and numa_word\n\nSince #3736 K1's ABI has ibound and numa_word, which the reproducer gave\nneither a buffer nor a zero: it failed in setup (\"K1 ABI fields without\na buffer or a zero\") and then waited for the watchdog. Its K1 feeds no\nindex and keeps no dual-copy region (region_addrs reads no numa_word\nthen), so both are 0. --setup-only, mono-alone and side runs complete.\n\n* v41 mono K1 seam: slice_x8 at most 12 rows\n\nwqkv_a's poll of a slice_x8 build's words (load_slice_x8) takes every\nrow's quads at once: at 18 and 24 rows (a 16-row tile, 20 quads a\nthread) the K1 took 256 VGPRs and spilled 28 B of scratch, which the\nwidths refuse, so a step of 3 or 4 requests took the original path\n(seen as \"V4.1 mono decode declined the 18-row / 24-row build\"). A\nbuild of more than SLICE_X8_MAX_TOKENS (12) rows keeps the seam norm,\nas before slice_x8: scratch 0 at 18 / 24 rows (132 / 136 VGPRs), 6 and\n12 rows unchanged (slice_x8, 140 / 214 VGPRs).\n\n* mono polling: drop the escalation, main's backoff again\n\nThe escalation's retry counter in _spin pushed the layer kernel past its\nSGPRs: the 5-row sharded FP8-KV build spilled 36 B of scratch (SGPRs at\n104), and at server start the 5- and 6-row layer builds were \"rebuilt\nlean\", +6.8% / +6.3% TPOT at 133K / 400K on 140 (one pair, against\n9c08cccc, default backoff 4). Polling is main's again: 4 by default, 16\n(COPY_SAFE) where a KV transfer or offload connector copies beside the\nkernels; polling.py is main's and _spin sleeps POLL_SLEEP_UNITS on every\nretry. The layer builds at 5 and 6 rows (TP8, FP8 / BF16 KV, sharded or\nnot) take the same VGPRs / SGPRs as 9c08cccc's, none with scratch.\n\n* mono polling: COPY_SAFE only where a connector copies beside the forward\n\nConfig set the Mono mailbox spacing to COPY_SAFE (16) for any KV transfer\nor offload connector. The hold it guards against (ROCm/ATOM#3369) needs a\ncopy kernel running beside a Mono grid: the copy's small workgroups keep\nCUs the grid's last CTAs need while the resident CTAs' polls starve the\ncopy's loads. Isolated with the reproducer on #3350-era code: no hold when\nthe side kernel touches no memory, when it is CU-masked to half the CUs (or\nto CUs disjoint from the grid's), or when the polls are light. The\nMooncake connector's DeepSeek-V4.1 copies (slot regions: no landing, no KV\nor index staging) are two device copies of a compressor-state slot on the\nforward's stream, so they never run beside the Mono launches; the PD\ndecode paid COPY_SAFE's 3.6 .. 3.9% TPOT for nothing.\n\n_kv_copies_beside_mono leaves the spacing at the default for Mooncake with\nDeepSeek-V4.1 and keeps COPY_SAFE for every other connector. The connector\nnow issues those two copies on the stream `set_forward_stream` reports\n(RapidServe's per-forward stream), else the current stream as before, and\nwaits for the producer's gather with an event on that stream.\n\n* Mooncake matched rails: register every rail engine at startup, in parallel\n\nWith ATOM_MOONCAKE_MATCHED_RAILS, a producer rank created each extra rail's\nengine lazily on the first transfer to that rail, under the pool lock, and\nregistered the KV chunks one at a time. On MI355X/ionic with HIP dma-buf that\nis about 1 s of kernel time per 2 GiB chunk: 61-138 s per rail for 131 chunks,\nseven rails per rank in turn. The registration holds the process mmap lock,\nso the serving thread blocked in mmap/munmap, the forward stalled, and the\nfirst transfers passed their 120 s deadline (PD 4P8D, first request never\nreturned; 40 minutes after it, 22 of 28 rails were registered).\n\nRailEnginePool.build_all() now builds every configured rail when the\nconnector registers its KV caches: all rails in parallel, each with\nbatch_register_memory (Mooncake's threaded registration, which takes the\nprimary 6-15 s), falling back to one-by-one registration with exact rollback.\nA rail that fails stays failed, as before. get() keeps the lazy path for a\npool that was not built.\n\n* mono V4.1: warm an index layer's code into every XCD's L2 at kernel entry\n\nAn index-layer build (c0/c1/c2) carries 296-308 KB of code and runs once a\ndecode step, tens of MB of weight streaming after its previous launch, so\nits I-cache misses go to HBM. At entry, wave 7 of CTAs 248..255 (one per XCD)\nreads a dword of every 128 B line of the kernel's own text into its XCD's\nL2: from the pc (s_getpc_b64) to lld's _etext, through a buffer whose\nrecords end at the text, so nothing past the code object is read. Those CTAs\nhold no slice, gate or seam-norm task; their first wait is the normed rows.\nOrdinary-layer builds are byte-identical.\n\nShort TPOT, TP8, fp8 KV, fp4 index, fixed acceptance 3.51, 3 pairs each:\n- G287 (092): 133K -0.51%, 400K -0.62% (6 of 6 pairs negative).\n- G288 (049): -0.20% / +0.02% against the base, and -0.53% / -0.24%\n  against a same-layout control (the code present, the warm never run).\n  The ~0.5-0.9 KB the warm adds to an index build shifts the rest of its\n  code; on 049 that layout change alone costs ~+0.3%.\n- G289: natural GSM400 gate 0.9375, needle 133K/400K found, 3.31\n  tokens/step (no numeric change).\n\n* mono V4.1 down stage: MID poll first, DY / SDO stores after the chains\n\ngfx950's vmcnt counts loads and stores in issue order, so any wait also\ncovers every older op. Two consequences showed up in the down stage's ISA:\n\n- down_y_unit issued the first task's weights before the slot's MID poll,\n  so the poll's first check waited for those weights. The other tasks'\n  weights then went out only after the poll returned.\n- Each task's DY stores (and each shared task's SDO store) sat ahead of the\n  next task's weight wait, so that wait also covered the stores'\n  cross-XCD acks.\n\nNow:\n- Mailbox.poll takes `between`, loads issued after the poll's first pass\n  and before its check (_spin_first). down_y_unit issues the scale blocks\n  and every task's weights there, and the first check waits on the poll's\n  own loads alone (vmcnt(14) in the s6 ISA).\n- down_y_unit runs every task's chains before any DY store.\n- shared_down_unit holds each task's SDO word and stores them at the unit's\n  end.\n\nMeasured with an in-process same-ISA A/B (Thue-Morse step labels, roles\nswapped by request, TP8 single node, 3585 steps an arm; host A/A\n-1.66 +- 0.62 us/step):\n- all three: -16.3 +- 1.3 and -17.0 +- 1.8 us/step (about -0.6%)\n- any one alone: not resolved\n- dropping any one of the three costs 5.5 to 8.8 us/step\n\nProcess-level short TPOT could not resolve the change (2SE 0.2 to 1.2%).\nIt is bit-exact by construction: only issue order changes. GSM400 natural\ngate 0.94.\n\n* mono V4.1: region addresses computed at their use, freeing SGPRs\n\nA layer kernel's ~100 mailbox region addresses were summed once, when the\ncontext was made, and held to their last use at the 104-SGPR cap (lane\nspills, and scratch a little past it). `sync.fresh_s64` now passes a\nregion's base through an `s_mov_b64` whose asm string LLVM cannot merge\nacross stages, so each address is computed where it is used. A call site's\nstring (`_site`) is shared by a `range_constexpr` loop's unrolled\niterations. The kernel's late-read kernel arguments go through it once at\nentry, so no merged kernarg tuple is held across the kernel.\n\nThe strings' counters restart at each trace (a new MLIR context), so a\nkernel's IR, and FlyDSL's cache key from it, depend on its own trace\nalone: a rebuild hits the cache.\n\nLane-varying bases (col_gather's per-lane peer, the indexer's replicated\n`rdone`) keep `fresh=False`: forcing them uniform sent every push to one\nrank.\n\nSGPR spills: s6 265 -> 49, s12 239 -> 70, s24 210 -> 113, draft ~250 -> 42.\nTP8 single node: TPOT 400K -0.58% (6/6 pairs), 133K -0.28% (5/6); AgentX\nC1 matched requests -0.95% (n = 164, 83% faster); GSM400 gate 0.94.\n\n* mono V4.1: warm every layer build's code into each XCD's L2\n\nThe entry warm of 74f23800 ran in the index layers only, on the view that an\nordinary layer's ~100 KB of code, launched every layer, stays in L2. It\ndoes not: a whole layer of weights streams through L2 between two launches\nof the same code. Every layer build now warms its code at entry: one wave of\neach of the last 8 CTAs (one an XCD), which hold no slice, gate or seam norm\ntask. The function is renamed `warm_layer_code` accordingly.\n\nSame-ISA in-process A/B (switch word, Thue-Morse labels, role swap), TP8:\n-7.0 +- 2.0, -7.4 +- 0.9 and -9.0 +- 1.2 us/step on two nodes. The\ncompile-time build shows no TPOT regression (133K -0.24%, 400K -0.54%).\n\n* mono V4.1 merge: pad V's LDS blocks to 2600 words, one bank per landing lane\n\nThe merge lands V as [8-column block][key][8 columns]. A block of\nATTENTION_KEYS_MAX keys is 10 240 B, 0 mod 256 B, so a 16-byte landing\nstore's 8 lanes of one key, one in each of 8 blocks, hit the same banks\n(8-way). V_SLOTS = ATTENTION_KEYS_MAX + 10 makes the block stride 10 400 B:\ndistinct banks. The PV's transposing reads stay 2-way either way. Addresses\nkeep the unpadded form (slots, then words), so the keys' offsets remain the\nstores' and reads' immediates and the land/gather interleave is unchanged.\nLayout only: bit-exact.\n\nTP8, torch profiler, 3 rounds against the same build unpadded: index layers\nc0 -0.69 / -0.73 and c2 -0.77 / -0.65 us a launch (133K / 400K, all 12\nper-round pairs negative), about -5 us a step; ordinary layers within\n+-0.1.\n\n* mono V4.1 route: one wave builds the route table (a DPP / permlane bitonic sort), one barrier\n\nUnder TP with a step's picks a lane of one wave (ep == 1, picks <= 64),\nload_route builds the table on wave 0: the (expert, pick) keys sorted by a\nbitonic network whose partners are DPP and v_permlane*_swap, no LDS and no\nbarrier, then the slots, U and the pick tiles from ballots. The token\nbitmaps' path (load_route_bitmaps) stays for the other steps. Both lay out\nthe same words.\n\nGPU unit test: 57344 random routes, 0 mismatches against the bitmaps' table.\nNatural-MTP gate x2: GSM400 0.94 / 0.945, needles found at 133K and 400K,\ntokens per step 3.555 / 3.535.\nTP8 profiler (2 rounds, 133K / 400K): ordinary layer -0.27 / -0.22 us,\nevery layer kind faster, about -12 us a step over the layers.\nTP4: ordinary -0.08 / -0.16 us (within noise; no regression).\n\n* mono V4.1 router: a LIN / LSSQ poll retry re-loads only each lane's stale specs\n\nThe router's seam poll (48 CTAs x 512 threads x 7 tagged specs, about 2.2 MB\na pass) re-read every spec on each retry. Mailbox.poll(stale_only=True) keeps\na settled spec's words and drops its load: the offset is moved past the\nbuffer resource's record count, so the hardware returns zeros without a memory\naccess. Only the specs still at an old tag go out again. The retry's loads all\nissue before the merging selects (sched_barrier), as in-order vmcnt would\notherwise wait for them one at a time. Same words and same tag checks:\nbit-exact. Only the router's LIN / LSSQ poll uses it.\n\nNatural-MTP gate x2: GSM400 0.9325 / 0.9375, needles found at 133K and 400K,\ntokens per step 3.540 / 3.542.\nTP8 profiler, 8 rounds on two nodes (133K / 400K): ordinary layer\n-0.15 / -0.04 us, index layers -0.14 .. -0.46, about -7.6 / -3.4 us a step.\nTP4: ordinary -0.42 / -0.40 us, about -13 us a step.\n\n* mono V4.1 seam A: a slice unit's first loads at kernel entry, before the peer tables (TP8)\n\nEvery slice unit's path had one cold round trip in series before its first\ndata load: the peer-table loads at kernel entry and their waits\n(readfirstlane), then the slice's norm weights, mix weights, rows and pend.\nAt TP8 the layer kernel now issues the seam A slice unit's loads first\n(slice_entry_prefetch), on the CTA's own task, so the two round trips\noverlap. A CTA without a slice unit loads out of the buffers' range (no\nmemory access). The loaders keep their earlier statement order on every\npath that does not prefetch, so TP4, index-layer and other builds trace as\nbefore (byte-identical layer kernels at TP4 s5/s6/s12). Same words: bit-exact.\n\nNatural-MTP gate x2 on these exact kernels: GSM400 0.9375 / 0.9375, needles\nfound at 133K and 400K, tokens per step 3.524 / 3.616.\nTP8 profiler (4 rounds, 133K / 400K): ordinary layer -0.28 / -0.26 us, all\n8 rounds negative; step graph -11.7 / -7.8 us.\nTP4: neutral to slightly positive but inconsistent over two runs, so off.\n\n* mono V4.1 attention: this step's window rows as tagged pairs (KVT), no KRDY drain or flag (TP8)\n\nThe scores' window chunk waited for this step's window rows through KRDY: the\nkv_norm CTA stored the row into kvrow, drained its stores (s_waitcnt vmcnt(0),\nbarrier), put the flag, and the score wave polled the flag, then loaded the\nrows (DMA to LDS) in a second round trip. That path ended the score stage in\nalmost every sample, about 0.5 us behind the q path.\n\nWhere window_rows_tagged (TP8, FP8 pool, no indexer / compressor / token\nparallel / DSpark block, at most 8 rows), kv_norm puts the row as tagged\npairs instead (KVT, K1's tag, a dual region): a data word a pair, its group's\nE8M0 code in the tag's high half (Mailbox.put_coded). No kvrow copy, no\ndrain, no KRDY. The readers poll the words themselves:\n- the score: a one-chunk task's waves 4 .. 7 hold no keys; wave 4 + i polls\n  the step rows among wave i's 16 slots (Mailbox.poll_need: a row the slots\n  do not hold loads out of range and never holds the batch) into its own LDS\n  rows, the codes gathered by DPP, before _q_shared's first barrier. Wave i\n  reads a step row's words and codes there. Its DMA and its q step no longer\n  wait behind the flag.\n- the merge: a step-row slot's 8 columns are one quad of KVT, its code from\n  the tag.\nSame words and codes as kvrow's planes: bit-exact. Every other build keeps\nKRDY and kvrow and traces as before (index / compressor layers, TP4, s12 /\ns24, BF16 pools: byte-identical layer kernels).\n\nGPU unit test (kv_norm's pairs vs kvrow's planes; scores and merge with KVT\nvs KRDY + kvrow over random requests, window counts and selections):\n384 cases each (writer, score, merge), 0 mismatches; the negative control (one row flipped) mismatched\nexactly its readers.\nNatural-MTP gate x6 on these exact kernels: GSM400 0.945 / 0.925 / 0.925 /\n0.94 / 0.935 / 0.9375 (mean 0.935; same-day baseline mean 0.937), needles\nfound at 133K and 400K every run, tokens per step natural (3.52 .. 3.64).\nTP8 profiler (8 rounds on two nodes, 133K / 400K): ordinary layer\n-0.38 / -0.49 us, 16 of 16 rounds negative; step graph -12.7 / -22.8 us\nand -6.8 / -11.5 us.\n\n* mono V4.1: its mailbox and device helpers in its own kernels; shared files back to main\n\nThis branch changed files every mono model shares: atom/mono/device/sync.py\n(region addresses computed at each use, for every model's kernels, and the\nmailbox waits only V4.1 calls), device/ops.py and device/select.py\n(helpers only V4.1 calls), and dsa_indexer/select.py (a fresh=False the\nsync change required). It also carried PD / Mooncake fixes (atom/config.py,\nthe Mooncake connector and its rail engine pool, their tests) and an update\nof the mailbox copy reproducer tool, none of it monokernel work.\n\nAll of those files are main's again. What the V4.1 kernels need from them\nmoved, verbatim, under atom/models/deepseek_v41/mono/kernels/:\n\n- mailbox.py: FreshAddr, a region address whose value is computed at each\n  use from a fresh_s64 base (fresh=False for a lane-varying base); its\n  sreg / dreg / preg; region_addrs, device.numa's over FreshAddr regions;\n  fresh_s64 / fresh_s32; and Mailbox, sync.Mailbox with put_coded,\n  poll_coded, poll_need and poll's between / stale_only\n- code_warm.py: code_tail and warm_code, a layer's code read into L2\n- lds_rows.py: rows_to_lds_together\n- wave_max.py: wave_max_key\n\nEvery V4.1 kernel imports them from there; the unchanged sync names it\nuses (POLL_MAX, Quad, publish) still come from sync. The other models'\nkernels, the DSA indexer and the shared LM head that V4.1's head_launch\nbinds build from main's sync again.\n\n* mono V4.1: black and ruff clean\n\nDrop four unused noqa directives (E731 is not enabled: RUF100) in\nattn_pre.py and layer.py, and black 26.10.1's one-line form of the route\nword select in moe.py.",
          "timestamp": "2026-11-28T05:02:01Z",
          "url": "https://github.com/ROCm/ATOM/commit/c543d1bdf8a67f7f635d40703858cff53501f92f"
        },
        "date": 1795971585578,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.953,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46282577123 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611281544 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8916,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46282577123 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611281544 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1516 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.906,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46282577123 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611281544 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1683 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "JiaoliangYu",
            "username": "JiaoliangYu",
            "email": "Jiaoliang.Yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "3c03a0bea7ba33eb2115cf94f15b8e74840ed6b6",
          "message": "[MLA] Prefill K concat as one Triton copy instead of torch.cat (#3354)\n\n* [MLA] Prefill K concat as one Triton copy instead of torch.cat\n\n_cat_prefill_k copies k_nope and the broadcast k_rope into the same\n[T, H, nope + rope] buffer with one vectorized kernel (num_warps=1); it\nfalls back to torch.cat below 1024 tokens or on unsupported layouts.\nBit-identical output.\n\n* Make MLA prefill K copy tests run without AITER\n\n* Address review: token-head gate, two-copy fallback, shared helper\n\n- Gate the Triton K copy on tokens x heads >= 65536 (measured crossover\n  for 128 and 16 heads) and replace the provisional comment with the data.\n- Below the gate, write the two slices of a new tensor instead of\n  torch.cat of an expanded k_rope.\n- Make cat_prefill_k public and use it at the four vLLM plugin sites;\n  drop _concat_k_nope_k_pe.\n- With a zero rope pad, pass k_nope through; flash-attn reads the row\n  pitch from the stride.\n- CI: import triton before the interpreter tests.\n\n* [MLA] Prefill K: the Triton copy on gfx1250 from 32768 token-heads, torch.cat elsewhere\n\nOn MI455X the kernel beats torch.cat on the GPU at every size but costs\nabout 9 us more host time per call (13.3 vs 4.3 us); from 32768\ntoken-heads it saves more than that (16.6 us). Below that, and on arches\nnot measured, K is main's torch.cat; the two-copy fallback goes.\nPower-of-two checks use bit tests. Fix the zero-pad K docstrings; add a\nspy on the native site and a source check of the four plugin sites.\n\n* [MLA] Prefill K: the plugin's prefill-context sites keep two copies below the gate\n\nOn main, _context_parallel_compute_prefill_context and\n_compute_prefill_context built K with two copies; only the native site and\nthe two _forward_prefill sites used torch.cat. cat_prefill_k(copies=True)\nkeeps that below the gate, so every site does what it did on main off\ngfx1250 and under 32768 token-heads. The source check pins which plugin\nsites pass copies=True.\n\n* [MLA] Prefill K: pass the zero-pad K through on gfx1250 only\n\nThe zero rope pad K passthrough was measured bitwise equal through FMHA on\ngfx1250 only; other arches concatenate K as on main. Update the\nmeasurement comment for the call sites' own fallbacks.\n\n* [MLA] Prefill K: decide the arch once per layer, main's expression off gfx1250\n\nMLAAttention decides at init whether the layer is on gfx1250\n(_prefill_k_cat_arch = kernel_arch()). Other layers run main's own K\nexpression at every site (torch.cat, or the plugin's restored\n_concat_k_nope_k_pe at the two sites that used two copies), so MI300X /\nMI355X prefill pays no per-call gate; only gfx1250 layers call\ncat_prefill_k. on_kernel_arch is gone. MIT headers on the new files.\n\n* test: the Kimi-K3 prefill split's MLA fake carries _prefill_k_cat_arch\n\n* MLA prefill K: the FlyDSL dispatch fake carries _prefill_k_cat_arch; say what non-gfx1250 sites keep\n\n* MLA prefill K: say that other arches never call cat_prefill_k\n\n---------\n\nCo-authored-by: 1229775764@qq.com <jiaolyu@amd.com>\nCo-authored-by: JiaoliangYu <280584560+JiaoliangYu@users.noreply.github.com>",
          "timestamp": "2026-11-30T14:50:19Z",
          "url": "https://github.com/ROCm/ATOM/commit/3c03a0bea7ba33eb2115cf94f15b8e74840ed6b6"
        },
        "date": 1796058572592,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.9424,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46459279489 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202611301505 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9409 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8976,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46459279489 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611301505 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1395 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.8886,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46459279489 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202611301505 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1456 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "honglie",
            "username": "yhl-amd",
            "email": "hyi@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "227df9bfac9124f0cab8f068fafa3069c93ce47f",
          "message": "perf(spec): make a sampled verify step's picks in one aiter launch (#3863)\n\n* perf(spec): make a sampled verify step's picks in one aiter call\n\nA sampled speculative-verify step on the unfiltered temperature path drew\nits verification rows (Sampler.sample_verification_tokens) and its bonus\nrows (the bonus Sampler call) separately: two index_selects, an\narange + searchsorted + gather for the rows' temperatures, and two\nfused_mixed_sample calls (two kernels each). Sampler.verify_picks now makes\nboth picks with aiter.spec_verify_pick, which reads the rows in place, on\nthe same two noise draws in the same order.\n\nTaken by default when the step is sampled (not all greedy), has no top-k /\ntop-p, no lossless ratio verify, no grammar constraints and at least one\nverification row; every other step keeps the two calls unchanged. TP ranks\nstill take rank 0's target ids (the broadcast draws no noise). No new\nenvironment variable.\n\nThe HIP race scales by 1/T before subtracting the row max, fused_mixed_sample\nafter, so the two can pick differently on a near tie at small T; the law\nsampled is the same.\n\nRequires aiter.spec_verify_pick (ROCm/aiter#8708): imported directly, so\nthat PR has to land in AITER first.\nBased on coderfeli/plugin_poc#107 (@demonsan) and #129 (@binding7012).\n\nCo-authored-by: Binglue Lyu <Binglue.Lyu@amd.com>\nCo-authored-by: Bin Ding <Bin.Ding@amd.com>\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* test(spec): pass eps / greedy_eps to spec_verify_pick by keyword only\n\naiter#8708 makes them keyword-only in the op's contract; the test stub now\nhas the same signature, so a positional call fails here too. The\nverify_picks docstring says plainly that the picks follow the same law as\nthe two-call path, not the same tokens on a near tie at small T.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* test(spec): the stand-in batch carries the requested temperatures\n\nAfter rebasing onto main, ModelRunner.postprocess reads the batch's requested\ntemperatures for any_greedy (#3839); the fused-picks test's stand-in batch now\nhas them, as a ScheduledBatch always does. The sampled fallback calls pass\nany_greedy like main's.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* docs(sampler): verify_picks is one aiter call, not always one launch\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Binglue Lyu <Binglue.Lyu@amd.com>\nCo-authored-by: Bin Ding <Bin.Ding@amd.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-01T16:33:35Z",
          "url": "https://github.com/ROCm/ATOM/commit/227df9bfac9124f0cab8f068fafa3069c93ce47f"
        },
        "date": 1796151073013,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "ATOMesh::DeepSeek-R1-0528 accuracy (GSM8K)",
            "value": 0.95,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46689228672 | Threshold: 0.94 | Baseline: 0.9553 | BaselineModel: deepseek-ai/DeepSeek-R1-0528 | BaselineNote: CI measured FP8 baseline (GSM8K 3-shot flexible-extract) | Docker: rocm/atom-dev:nightly_202612011644 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.9469 | fewshot: 3 | Model: /models/deepseek-ai/DeepSeek-R1-0528"
          },
          {
            "name": "ATOMesh::gpt-oss-120b accuracy (GSM8K)",
            "value": 0.8946,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46689228672 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202612011644 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.1494 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          },
          {
            "name": "ATOMesh::gpt-oss-120b-1p1d accuracy (GSM8K)",
            "value": 0.8976,
            "unit": "score",
            "extra": "Run: https://github.com/ROCm/ATOM/actions/runs/46689228672 | Threshold: 0.87 | Baseline: 0.9 | BaselineModel: openai/gpt-oss-120b | BaselineNote: No public GSM8K baseline available | Docker: rocm/atom-dev:nightly_202612011644 | GPU: AMD Radeon Graphics | VRAM: 288GB | ROCm: 7.2.4 | strict-match: 0.141 | fewshot: 3 | Model: /models/openai/gpt-oss-120b"
          }
        ]
      }
    ]
  }
}