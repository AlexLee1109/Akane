# 7S8F0 audit coverage

All three stages complete. Completion means the audit question has a decision and a recorded evidence boundary. Native deployment is outside F0. Sections refer to the supplied brief. [Register](FINDINGS.json) entries F01–F15 include causes, impacts, risks, action and qualification.

| Stage and sections | Evidence examined | Decision and limit |
| --- | --- | --- |
| Intake 0–4, 18, 25 | [Baseline](inventory.json), [restart](../STEP7S8F0_RESTART.md), [case registrations](../STEP7S8F0_PROGRESS.md), [verification](VERIFICATION.md) | Preserve existing work. D1 fixtures, D2 static and recorded analysis, D3 two Gemma arms, D4 one Gemma arm. No new Qwen or paired load. |
| F0-1 · 5–6 | [Entry, handoffs and failure paths](ARCHITECTURE_MAP.md#live-path-and-failure-boundaries) and [history](ARCHITECTURE_MAP.md#evidence-lineage-and-qualification) | Current code outranks older fallback descriptions. Follow exact message through publication, recovery, delivery, persistence and close. F01–03. |
| F0-1 · 7–8 | [Responsibilities and lifecycle](ARCHITECTURE_MAP.md#work-worth-reducing), [ledger](MEMORY_ACCOUNTING.md#allocation-ledger) | Preserve independent ownership. Consolidate profile choice. Move maintenance admission forward, defer lock and retrieval tuning. F08–11, F13. |
| F0-1 · 9 | [D1](VERIFICATION.md#artifact-and-d1), [adoption](PRODUCTION_IMPLEMENTATION_PLAN.md#four-independent-verdicts-per-change) | Preserve negative and safety tests. Separate the valid finding and inaccurate synthesis. F07. |
| F0-2 · 10, 14 | [Buffers](MEMORY_ACCOUNTING.md#allocation-ledger), [high water](MEMORY_ACCOUNTING.md#lifetime-and-high-water) | File-backed residency, mapped extents, compute reservations and host charges overlap. No evidence of a native leak. F04–06, F12–13. |
| F0-2 · 11–12 | [Installed details](native.json), [source pins](UPSTREAM_RESEARCH.md), [alternatives](UPSTREAM_RESEARCH.md#backend-choices) | Keep installed 0.3.38. Dirty revision leaves exact local build diff unknown. F09, F14. |
| F0-2 · 13 | [D3](comparison.json), [page probe](file_pages.c), [observer](compare_gemma.py), [LZ](LZ.jsonl), [ST](ST.jsonl) | Explicit G lazy selection confirmed. Much lower file presence in this workload. No equivalent pool benefit. F04. |
| F0-2 · 15 | [D4](output.json), [single-row check](output_probe.py), [OUT](OUT.jsonl), [C comparison](MEMORY_ACCOUNTING.md#which-sizes-can-change) | G row sizing before smaller batches. Q effect unknown. Keep contexts, budgets and precision. F05–06, F12, F15. |
| F0-2 · 16 | [Current behavior](ARCHITECTURE_MAP.md#ownership-is-not-a-scheduling-guarantee), [A–E trade-offs](TARGET_ARCHITECTURE.md#what-each-strategy-buys) | Prefer cooperative service only inside a proven adaptive profile. No live pair claim. F01–02, F14. |
| F0-2 · 17 | [Worker replay](resident.json), [policy and recovery](MEMORY_ACCOUNTING.md#resource-decisions-and-recovery) | Three eligible snapshots, two refusals. Keep guards. Warm, cold, protected and restoration decisions differ. F03, F09–10. |
| F0-3 · 19–20 | [Findings](FINDINGS.json), [target](TARGET_ARCHITECTURE.md) | System decisions, lifetime and synchronization boundaries, falsification and rollback recorded. |
| F0-3 · 21–22 | [Implementation order](PRODUCTION_IMPLEMENTATION_PLAN.md), [matrix](PRODUCTION_IMPLEMENTATION_PLAN.md#memory-first-matrix), [service proof](PRODUCTION_IMPLEMENTATION_PLAN.md#cooperative-service-gate) | Ship qualified improvements individually. Four verdicts per change. No numerical savings promise. |
| F0-3 · 23–24 | [V1.0 path](REVISED_ROADMAP.md), [executable prompt](NEXT_PHASE_PROMPT.md) | One production phase replaces F1/F2. Next prompt prepared only. |
| Closure 26–27 | [Handoff](../STEP7S8F0_SYSTEM_AUDIT_HANDOFF.md), [verification](VERIFICATION.md) | All 15 questions addressed. Stop at F0. |

## Evidence classes

- **Observed here** · D1 application with fixture models, D2 native package and file metadata, D3 and D4 real isolated Gemma inference. [Offline reductions](verify_comparison.py).
- **Reused** · A–E observations including sequential successes, real pressure stops, delayed reclamation, deadlines and wrong answers. [Incremental replay](resident_replay.py) tests a snapshot, never the unobserved construction.
- **Source-supported** · allocation mechanisms, generator boundaries and alternative capabilities. No guarantee of responsive Metal interruption.
- **Unqualified** · integrated defaults, active paired high water, actual pause/resume, cancellation latency under contention, live later restoration, long-run pressure and cache behavior. These belong to production gates, not an open audit stage.
