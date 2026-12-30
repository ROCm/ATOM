# 455-CI results

One file per test session, `<YYYYMMDD>-result.md`, named by the session date: Saturday runs MLPerf Endpoint, Wednesday runs 8K/1K. Each holds the test image and environment, the results against the previous session, the findings, each problem's next step and the core error log of each failure. `recipes/455-CI/tools/make_report.py` writes them from the data in `recipes/455-CI/`; see [`455-CI-guide.md`](../455-CI-guide.md) §5. [`example.md`](example.md) shows the format with made-up numbers.

| Session | Scenario | Image | ATOM / aiter | Result |
|---|---|---|---|---|
| [2026-12-30](20261230-result.md) | GSM8K only | `gfx1250-atom-ci455-20261230` | `3af3a8634` / `3237795ff` | 8/8 passed |
| [2026-12-26](20261226-result.md) | MLPerf Endpoint + 8K/1K | `gfx1250-atom-ci455-20261226` | `9445c50cf` / `d6c9f04be` | 8/8 passed; the Kimi-K3 drop checked at fixed load, not a regression |
| [2026-12-19](20261219-result.md) | MLPerf Endpoint + 8K/1K | `gfx1250-atom-ci455-20261219` | `09f0f52cc` / `1c7856f86` | 8/8 passed; the R1 and Qwen3.6 drops checked, not regressions |
| [2026-12-16](20261216-result.md) | GSM8K only | `gfx1250-atom-ci455-20261216` | `cb55b491b` / `a99c3807c` | 8/8 passed |
| [2026-12-12](20261212-result.md) | MLPerf Endpoint + 8K/1K | `gfx1250-atom-ci455-20261212` | `51ba0aa84` / `6bc089a6b` | 5/8 passed, ❌ 1, 🔴 1, ⚠️ 1 |
| [2026-12-09](20261209-result.md) | GSM8K only | `gfx1250-atom-ci455-20261209` | `f8b83d080` / `eff012836` | 8/8 passed, ✅ 2 |
| [2026-11-18](20261118-result.md) | GSM8K only | `gfx1250-atom-ci455-20261118` | `9b2e67b7f` / `b1d849ff3` | 3/8 tested so far: 3 passed, ✅ 2 (5 models to come) |
| [2026-11-14](20261114-result.md) | MLPerf Endpoint + 8K/1K | `gfx1250-atom-ci455-20261114` | `9fec99786` / `b6f1ff6b7` | 2/8 passed, ❌ 6 |
