# 7S5D progress · December 12, 2026

## Audit · base 3fd75506

Reviewed the consolidated 7S4F closure in 469b478d, the surviving 7S5A draft in /private/tmp/akane-7s5a (placeholders remain), 7S5B, B.1, A.1, C and the synthetic native ledger. The checkout has nine tracked local edits including the companion and native adapter, plus untracked files. Leave them intact. Work directly in this session.

The private Gemma decision reaches host authorization, a durable acknowledgment and detached scheduler publication. The worker checks the original exchange, fits optional dialogue and approvals and returns only used references. Detached validation and the scheduler commit a finding before exposing completion. A pinned delivery commits an assistant continuation with its task URI under the session lock. Explicit attachment can instead mark a paired reply. Recovery filters both delivery paths and rebinds only pending receipts. Compaction retains original exchanges. Session deletion removes the archive. No search of consumed receipts exists. Invalidation is scheduler-local. Supplemental sources lack the memory ID needed to distinguish a deleted approval from dialogue on the same turn.

Runtime settings report independent roles, automatic asynchronous delegation, lazy Qwen, 4096/2048 contexts, deliberate worker and 120 s. Darwin arm64, binding 0.3.38 with GPU offload. Override default concurrency only in native test processes. No backend or prompt tuning. Reuse the locked receipt reader, local lexical and sentence recall and existing fitters. Reject another store or inference pass. Next freeze synthetic cases and measure before production edits.

## Frozen baseline

Run .venv/bin/python -m scripts.evaluate_step7s5d on the original AI files with the new driver. Saved step7s5d/baseline.jsonl, 38 rows. Each layer had 0/11 development and 0/5 held required answers in fitted prompts. Three negative cases per layer. Synthetic continuations deliberately omit the answer. Negative lifecycle set also covers linked correction, deletion, invalidation, pending, failed, cancelled, malformed, foreign profile and session, queued changes and ellipses. The 7S5B baseline was saved locally in /private/tmp/akane-7s5d-before-b.jsonl. Next separate receipt validation from pending delivery.

## Lifecycle

Shared recovery validation checks exact acknowledgments, support digests, attribution, completion and the 7S5C text validator. Added optional memory_ids on receipts with context and invalidated on explicit withdrawal. Existing v1 rows remain readable. No eager migration. Synthetic probe verified one consumed versus one pending, then neither after withdrawal. Host-backed .venv/bin/python -m pytest -q tests/test_automatic_finding_delivery.py tests/test_async_delegation.py tests/test_step7s5c.py passed 52 tests and 3 subtests after sandbox denied loopback and pressure counters. Next reuse existing relevance and prompt fitting for one validated result.

## Semantic retrieval and fitted evidence

The original templates now see one optional historical result through the automatic projection and the existing worker context. Lexical matches share term normalization and inverse-frequency weighting. Two bounded vector caches use the same process-local English encoder. Matching never selects a route. Worker rechecks after borrowing. The original 1000-character allowance and source-only token reserves take priority.

First pass saved in step7s5d/first.jsonl. Both layers selected and fitted 11/11 development, 4/5 held, no flagged distractor or duplicate. The crate paraphrase missed retrieval before fitting. No held-out threshold tuning. A 97-receipt cold miss used one query and eight candidate encodes. Next check correction, authorization, prompt pressure and restart before native verification.

## Corrections and authorization

.venv/bin/python -m pytest -q tests/test_step7s5d.py passed 23 cases on the first implementation. Approval deletion, explicit exclusion, supersession, stale queued dependencies, invalidation, malformed rows and profile/session replacement fail closed. The replacement quote reaches L2. 88 existing focused tests passed. Native Gemma vocabulary counted 499 packaged tokens without BOS. Node passed 15/15. Running .venv/bin/python -u -m scripts.native_step7s5d with live host guards. Public test output and timings in /private/tmp/akane-7s5d-native.log. Next inspect unforced routing, synthesis, exact task and conditional evidence.

## Native verification

Used .venv/bin/python -u -m scripts.native_step7s5d. First fixture assumed a flat path after a successful first delivery, then its temporary store expired. Changed the reader to locked _receipts. Continued in a retained disposable directory /private/tmp/akane-7s5d.RksbLM using journey(Path(...)). Metal on M3 Pro with holder checks. Controlled only the original route. First native result and delivery correct. After reopening with an answer-free compacted segment, Gemma directly recalled Ash, $60 and $5 at 1192 input tokens. It delegated the changed fee itself at 1279 tokens. Qwen received the task, approved limits, offers and history at 550 tokens. Neither qualified. Margins omitted.

The follow-up archived, then failed delivery before Gemma sampling. The legacy delivery prompt had 4265 tokens before the 460-token finding, 4725 total plus 384 reserved. Removed redundant per-message audit IDs from continuation prompts while retaining provenance in host records, all 15 history entries and all limits. Replayed the same pending record at 1110 + 460 tokens. The local resume.py ran only Gemma and delivered the correct rejection at revision 8, version 10. A further reopen selected the new dependent finding with no pending work. Local replay.py reproduced both L1 sizes and the L2 size after fitting changes. See journey.log and resume.log in that directory. No further weight trials planned. Next final regression and matched template measurements.

## Final regressions and checkpoint

Final changes also check adjacent references, original support and canonical L2 IDs, skip duplicate summary text, keep oversized history out of the worker and remove repeated audit metadata only on assistant continuations. Tests cover forged worker input, duplicate suppression, fitting limits, automatic withdrawal, all seven preceding exchanges in delivery and unsuccessful work after restart. No UI files or local adapter edits staged.

- .venv/bin/python -m scripts.evaluate_step7s5d → step7s5d/retained.jsonl. Each role 11/11 development and 4/5 held, zero flagged unwanted or duplicate evidence. The held-out miss and large miss latency remain open.
- .venv/bin/python -m scripts.evaluate_step7s5b → step7s5d/context.jsonl. Each role 23/23, no flagged unwanted or duplicate evidence.
- Focused 337 passed and 256 subtests. .venv/bin/python -m pytest -q tests passed 943 tests and 464 subtests. node --test tests/*.cjs passed 15/15. Staged source export passed 204 tests and 215 subtests, with the model-file probe skipped. The workspace ran it. Host loopback and pressure counters enabled.
- The handoff and progress file are part of the same scoped local commit. Stop at 7S5D. Next phase 7S5E should assess critical evaluation independently of retrieval. No new backend or routing trial.
