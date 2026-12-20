# 7S8F0 decision log

Times UTC on the audited Mac. [Restart](STEP7S8F0_RESTART.md) tracks the first unfinished step.

## 2026-12-20 04:52 · Intake at 246f046

Checked brief, repository skills, E closure and dirty baseline. Single-session direction overrides skill delegation. No product change. Read-only host inventory required to distinguish live owners from historical runs. Existing E snapshot could be stale. Limited probe to hardware, process names, listeners and file handles with no process control or inference. Sandbox denied process and hardware queries, approved read-only retry found no serving or model holder conflict. No service started. Allowlisted settings match A. All 202 earlier asset checks passed. [Inventory](step7s8f0/inventory.json) distinguishes tracked and working state. Open decisions include actual fallback behavior, paired feasibility, reducible allocations, loader support and independent adoption.

## 04:55 · D1 decision before execution

Current worker_lease raises on capacity refusal despite historical fallback. Older results mix policy versions. Verify actual fixture behavior and recovery on the identified tree before making new fallback a requirement. Reuse the existing tests and GI replay, no native weights. Git archive app, tests, scripts, selected prior evidence and pyproject into private scratch. Scope to offline tests with stub models and temporary stores. No real credentials, network service or linked weights needed for fixture probes. Stop on unexpected native access, scope escape or test failure, classify failures before proceeding. Keep adoption of a new policy distinct from fixing a broken fixture.

D1 first attempt failed at tests/companion_http.py:24 with EPERM binding 127.0.0.1:0, before the HTTP behavior under test. Retry the same deterministic selection with local listener permission. This is a test infrastructure retry, no native attempt.

## 04:56 · D1 outcome

96 tests and 32 subtests passed, two local vocabulary skips. Fixture proves the asymmetric refusal policy, draft/reclaim behavior and deferred recovery. It cannot prove safe paired native operation. Current production takes precedence over Q13, Q14, R4 and S4. Move only L3 scheduling protection into F. Keep language quality, projection tuning and new storage structures out of F.

## 04:59 · F0-1 complete at bf86eae

[Mapped ownership](step7s8f0/ARCHITECTURE_MAP.md). Separate reservation, dispatch, construction, execution, publication and durable consumption. Keep owner boundaries. Change the per-lease residency decision before adding a second execution lane. No evidence that replacing L3 storage or CPU threading is the next fix.

## D2 · Decision before offline inspection

Which admission states and native allocations have measured evidence? C and E lack a simultaneous peak and no installed lazy-mode decision is recorded. Existing B replay and A/C/E logs can establish actual incremental margins without starting a model. Inspect package metadata, source, symbols and GGUF **header/directory only** to identify tensor eligibility and ABI. Recompute phase observations, preserve denials and run existing offline evidence tests. Use isolated scratch, no load, payload read, pressure manipulation, installation or ABI writes. Stop on unsupported format, evidence mismatch or uncertainty. Require a separate decision before any weighted work. Initial GitHub cross-reference identified 27969 as a rename, follow the underlying merge chain.

## 08:27 · D2 completed

[Package](step7s8f0/native.json) confirms the 1,512 MiB Q4_0 PLE, installed named native field and default AUTO. Underlying commit family f5e6915-dirty. [Offline replay](step7s8f0/resident.json) last resident readings pass fresh incremental capacity in A, B and EM, fail GI and EC. No paired counterfactual proves load safety. B/C/E offline tests passed 24/13/9. No model started. Time gap during source research, reconciled Git state. Pinned loader and Apple OS sources inspected. No dependency change needed.

## D3 · Predeclared Gemma-only comparison

- **Question.** Does supported explicit ON actually select the 1,512 MiB tensor with full layer Metal placement, and do file-backed pages, process footprint or host headroom change enough to prioritize it ahead of a smaller graph?
- **Gap.** C/E used AUTO. No prior loader message or range-specific sample on these weights. Upstream data uses another quantization/platform. A separate CLI would confound the decision.
- **Design.** One fresh LZ process first to avoid eagerly warming the range, then one fresh ST if safe. No cache purge or cross-process cache equality claim. Same fixed G0 synthetic prompts and seed, untouched shipping graph, guards, template, output limits and private scratch. Existing B observer and workload helpers. Sample RSS, footprint, host telemetry and read-only mincore page presence through a short-lived, untouched file mapping. Record natural baseline first. An already cached file can hide a residency change. No physical credit for a span or mapping alone.
- **Risk and stops.** One 4 GiB-class Gemma owner at a time. Never load Qwen. Require both holders clear, normal pressure, entry samples 2 s apart above 11,000 MiB, 10% floor, no swap growth, at most 8 MiB pageout growth, 1,536 MiB running reserve. Apply B construction checkpoints, 20 s load deadline, extra 512 MiB on both cold estimate and remaining allowance, strict running guard and cancellation. Stop on guard, unexpected owner, invalid counters, mode/placement mismatch, incomplete output or failed teardown. No favorable reruns, induced pressure or automatic follow-on load. Inspect LZ before ST. One observation per arm can prioritize production qualification, never qualify defaults.

## 08:30 · D3 LZ outcome and ST decision

LZ explicit ON confirmed the exact 1,512 MiB lazy message and row prefetch, 43/43 offload, CPU-mapped table. G0 first five digests match. Table started at 0 and ended at 591 present 16 KiB pages. All five answers completed. Pressure 1, no swap change, +0.015625 MiB pageouts, 7 clear holder records, released and drained. No load outstanding.

**ST before running.** Is that low residency different from stock AUTO on this artifact? G0 lacks mincore. A single paired control determines prioritization, using identical D3 guards, workload and stop conditions. One fresh process, no Qwen or cache purge. Natural warming from LZ is a timing confound. No retry on refusal or interruption.

## 08:31 · D3 ST and paired interpretation

ST stock AUTO, no selection. Same MTL0 configuration, matched answers. ST inherited LZ's cached non-PLE pages, started at 591 PLE pages and reached 96,769 after short then 95,149 after boxes. LZ ended at 591. Difference 94,558 × 16 KiB at boxes. Observed file-backed benefit, no comparable improvement in footprint, wiring or available pool. Pressure normal and swap flat in both. Select explicit ON as first independent L1 residency change for qualification. No admission discount. No further native experiment. Next verify data and complete source audit.

## 12:10 · Resume from 44e666b

User requested continuation through F0 only. Reconciled HEAD, app, unrelated index and working diff, inventories, assets, package versions, model lengths and allowlisted configuration. No running diagnostic, application listener or GGUF holder. The completed ledgers and offline reducer survived. D3 comparison recomputed byte-identically. Retain D1–3, no rerun. Upstream source notes and exact revision pins recovered. First unfinished work is F0-2 allocation and upstream synthesis, then F0-3.

## D4 · New graph decision before any execution

The post-D3 source review identified a different mechanism that changes the priority order. Native f5e6915 src/llama-context.cpp:345,796,844 reserves for up to min(microbatch, outputs_max) logits rows, with zero default resolving to batch. Installed llama_cpp.py:1106 names the field. The actual batch builder _internals.py:507–516 marks only the last token for Akane's one-sequence text path. Earlier studies never varied this limit. At Gemma vocabulary size a single float row is 1 MiB. It is unknown whether the graph peak is controlled by this axis or other workspaces.

One new OUT owner using ST's Gemma AUTO, 512/256, sampling and five synthetic G0 cases, setting only supported n_outputs_max=1 before context creation. Reuse ST already captured. No Qwen, joint setting, repeat, pressure creation or production edits. Prefer this lever before smaller chunks only if a smaller graph is actually observed and output/usage match. Check live native log, every submitted batch and original guards. Same D3 risk and protections including the extra 512 MiB headroom, strict pressure, paging, deadline and holder stops. No sample is worth overriding a denial. Report measured memory classes separately. This concrete new question supersedes the earlier no-further-inference assumption. No earlier diagnostic is reopened.

## 12:15 · D4 outcome

One OUT process, 33 accepted guards, 43 single-row requests, largest logical batch 512. Confirmed effective maximum 1. Gemma MTL0 compute 102.09 vs ST 284.51 MiB, CPU 24.53 vs 28.52. Same answers, stop, token counts and prompt digests. No comparable footprint or VM improvement demonstrated. Keep this as an independent qualification candidate before smaller chunks. No extrapolation to Qwen. Both saved reductions reproduced offline. Clean terminal checks and host verification. No further inference.

## 12:40 · F0-2 complete

[Ledger](step7s8f0/MEMORY_ACCOUNTING.md) reconciles D3/D4, A–E, native lifetimes, bounds and fresh snapshots. [Upstream](step7s8f0/UPSTREAM_RESEARCH.md) pins public sources and separates local evidence from inferred implementation. Keep the engine. No admission discount. Verified original fingerprints, config, assets and installed stack at 320afbf. Reversed the B fixture patch in the private archive only, compared both files to 246f046 and detached the temporary models link. No more weighted work.

## 12:47 · F0-3 architecture checkpoint

At 65e8fd8, classified 15 [findings](step7s8f0/FINDINGS.json). Selected [adaptive residency](step7s8f0/TARGET_ARCHITECTURE.md) with foreground-priority cooperation only for proven tuples. [Implementation](step7s8f0/PRODUCTION_IMPLEMENTATION_PLAN.md) combines former F1/F2, changes production first and separates releases. Proposed warm first-piece screen is a planning assumption, not a measured SLA. No active pair, threshold change or product implementation. Finish roadmap, next prompt and closure.

## 13:40 · Resume at 9229e42

Resumed the unchanged F0 request. Reconciled restart, progress, matrix, findings, architecture, research and roadmap against Git. Only the new roadmap and the first part of the F prompt remained outside the six F0 commits. All four unrelated fingerprints, 54 application digests, 202 earlier assets, configuration, installed versions and model lengths matched. No related process, listener or open weight file. No live run to resume. Next finish the prompt at its resource, adoption and verification contract.

## 13:44 · F0-3 decisions complete

Finished the [V1.0 roadmap](step7s8f0/REVISED_ROADMAP.md), [next production prompt](step7s8f0/NEXT_PHASE_PROMPT.md), [coverage](step7s8f0/AUDIT_MATRIX.md) and [15-answer handoff](STEP7S8F0_SYSTEM_AUDIT_HANDOFF.md). The [offline checker](step7s8f0/verify_audit.py) reproduced all three reductions, 98 policy calls, release ordering, mapped ranges, residency difference and protected gap bounds. No new model run. Last step is Git and resource closure. Do not execute F.

## 13:44 UTC · Closed at the handoff and its record-only child

Handoff `eed3e08084d725a83cd5967ae9056d18e14d2e47` on main. From 246f046 the diff contains only 28 additions under F0 documentation and evidence, with clean whitespace. Preserved existing two staged paths, eight working paths, 6,329 unrelated untracked and 34 collapsed ignored entries. Fingerprints, assets, working application hashes, package versions, model lengths and approved configuration match. Neither model has an open holder. No related service, listener or observer remained. F0-1, F0-2 and F0-3 closed. Nothing pushed or deployed. Await review.
