# 7S7C-A progress · 2026-12-24

## Checkpoint 0 · intake and state reconciliation

- Starting commit: `ffca01d74865230689a5f438800d29fef516ba0d` on local `main`; no remote push planned.
- Resolved 7S7C closing documentation commit: `c222f2ed8cd8f8dc6db71978ab32ece4444dc3b8`; its parent is final evidence `8d64fbb6ceace07b9900325c8725ff845d93ad3f`.
- Required historical 7S7C application tree is `0194d397d0e0652b063a1576c711de7f05157a3f`, but actual `HEAD:app` is `fba08f6181ce1fb5903813c8c6f31d978397c931`. Commit `ffca01d` is a post-7S7C production change that updates character/conversation, L1 context fitting and marker stripping, spoken sampling (repeat penalty 1.10), plus TTS/UI; it is the phase-start baseline and will not be reverted. TTS/UI are out of scope.
- Preserved all unrelated checkout state: 50 pre-existing tracked modifications/deletions and the pre-existing untracked collection. No cleanup or personal profile access. Staging/commits are restricted to `docs/step7s7ca/**` and the final handoffs.
- Required 7S7A/B/C and 7S8F/G/H records read. The 7S7C comparison driver, held/development fixtures, report, worker driver, verification protocol, and adverse evidence are available under `docs/step7s7c/`.
- Production L1 path traced in `ARCHITECTURE_AND_FAILURE_ANALYSIS.md`. Current Gemma spoken route has repetition penalty 1.10 (not 1.05), while generic non-spoken generation is 1.05. Route and public speech share one native generation/sampler. Adaptive route-aware sampling is ruled out absent an extra pass or unsafe native sampler changes. Historical 7S7C behavior is not a baseline for current `ffca01d`.
- Safe host snapshot before native work: macOS pressure 1, available VM about 10.1 GiB, swap already occupied 631.81 MiB. No model-file holders were visible. Do not repeat the historical concurrent load. Recheck pressure/pool/swap and use existing application admission for any sequential native run; stop if admission refuses or swap/pageouts grow.

## Workstream and next checkpoint

**Current workstream:** frozen synthetic evaluation and bounded candidate screening. **Active candidate:** none; only original baseline is admissible until baseline run and candidate text are frozen. **Held output status:** unopened; no new prompt tuning based on fresh held results.

Next: create the 24-case fresh held-out output and blind review protocol, run baseline first in a disposable export, then one fixed composable-guidance candidate. Sampling and examples remain separate exploratory arms only if screening and resource headroom justify them. Compare the protected printing synthesis using controlled validated findings and retain the historical real-worker evidence; do not rerun concurrency. Production adoption is gated by `VERIFICATION.md`.

Relevant commits: intake `ffca01d`; 7S7C evidence `8d64fbb`; 7S7C close `c222f2e`. Remaining verification: frozen baseline/candidate, protected native work if safe, regression suites, evidence reduction, final adoption decision and required handoffs. Known blockers: existing host swap occupancy and the prior protected synthesis error. Resume from the new phase directory without resetting or cleaning the working tree.