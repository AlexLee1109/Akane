# Akane 7S6D · L2 reasoning and task lifecycle

**PASS WITH LIMITATIONS · 16 December 2026.** The host grants work, L2 owns execution and publication state, and L3 owns durable evidence and consumption. All deterministic and vocabulary gates passed. The one free-routing journey reached a resource cancellation during Qwen load. Gemma restored and answered a follow-up. Successful weighted delivery and the analytical answer remain unverified in D.

## Checkpoints

Main started +24 at `d419f745e3db74e3dd60fd51f72da714fc772379`, app `690a28ffe49d6e7b5ad2f0e05ae136b9a0948c77`. C production `21174c89` is its parent. Main closes +30 with this documentation-only child of `d5e277b`. No push. The index started empty and the closing checkpoint includes only this handoff and the [progress log](STEP7S6D_PROGRESS.md).

| Checkpoint | Scope |
| --- | --- |
| 7ec0b58 | [D1 consumers](step7s6d/consumers.tsv) and [contract freeze](step7s6d/freeze.py) |
| 9f8b84a | Protocol, task limits, receipt and status derivation, fixture retirement |
| e08ff0a31538d1aacb1ee3f43102536f643b12a4 | Final production, scheduler, workers, findings, readers and race tests |
| f240eec | D3 package, regression and reference qualification |
| d5e277b | Guarded native outcome and integrity checks |

Final app tree `5c36b29a185462b2cb484d7e781650ba61ad5eea`. All 111 tracked app, test, script and pyproject paths in each qualified export matched Git blobs. The source of truth for the closing hash is the commit adding this file.

## Physical layout

Tracked app/ai trees. Both L2 directories are expanded in full. The other package interiors are folded.

```text
C · d419f745                         D · e08ff0a
app/ai/                              app/ai/
├── __init__.py                      ├── __init__.py
├── __main__.py                      ├── __main__.py
├── automatic.py                     ├── automatic.py
├── automatic_contracts.py           ├── automatic_contracts.py
├── background/                      ├── background/
│   ├── __init__.py                  │   ├── __init__.py
│   ├── compaction.py                │   ├── compaction.py
│   ├── contracts.py                 │   ├── l2_memory.py
│   ├── l2_memory.py                 │   ├── remote_worker.py
│   ├── native.py                    │   └── residency.py
│   ├── remote.py                    ├── compaction.py
│   ├── remote_worker.py             ├── context_contracts.py
│   ├── residency.py                 ├── continuity/
│   ├── scheduler.py                 ├── contracts.py
│   └── worker.py                    ├── conversation/
├── compaction.py                    ├── host.py
├── context_contracts.py             ├── prompt_diagnostics.py
├── continuity/                      ├── provenance.py
├── contracts.py                     ├── reasoning/
├── conversation/                    │   ├── __init__.py
├── delegation.py                    │   ├── findings.py
├── detached.py                      │   ├── reasoning.py
├── host.py                          │   ├── remote.py
├── prompt_diagnostics.py            │   ├── scheduler.py
├── provenance.py                    │   └── tasks.py
└── terminal.py                      └── terminal.py
```

| D owner | Consolidation and deletion |
| --- | --- |
| reasoning/reasoning.py | Combined the borrowing native executor from background/native.py with DetachedExecutor from detached.py. Both old files removed. No new orchestrator. |
| reasoning/findings.py | Combined grammar, prompt preparation, evidence fitting and strict JSON decode from native.py, text validation from background/contracts.py and attributed result validation from detached.py. |
| reasoning/scheduler.py | Relocated background/scheduler.py. Same condition, leases, active slot and queue. One snapshot update replaces nine repeated version increments. |
| reasoning/tasks.py | Combined delegation.py, background/contracts.py, the protocol from background/worker.py, worker budgets and task views. All three old paths removed. This dependency-light module lets L3, scheduler, terminal, remote and adapter use the same policy and records without importing executors or creating a store cycle. |
| reasoning/remote.py | Relocated background/remote.py and folded in the authenticated endpoint, bounded replay cache and disconnect handling. Separate wire trust boundary and optional HTTP service. No profile access. |
| reasoning/__init__.py | Package marker only. No re-exports, loading or forwarding. |
| continuity/task_findings.py | Colocated committed_origin unchanged with the checked pair and locked origin reads. No lock or storage redesign. |
| scripts/worker_fixture.py | Moved the supplied-handler fixture and callable type out of production. No export, registration, application factory or documented production invocation. Migrated ten local tests and five local runners before removal. |

Seven superseded production paths are absent from source and wheel. The five remaining background files have distinct exits. **E** owns compaction.py. **F** owns l2_memory.py and residency.py. The 46-line remote_worker.py still implements the documented separate-host CLI including TLS checks, guarded construction, startup and teardown. Keep that command working through F and review its installed replacement in H before retirement. The package marker remains until the last supported command can move. No internal forwarding modules. The shared DelegationRequest, DelegationResult, TaskStatus and event TaskReceipt retain their cross-layer shapes. DelegationRequest.evidence_sources remains available.

## Authority and evidence

1. ConversationHost checks the exact current user source, optional support, profile, incarnation, revision, duplicate and retry eligibility. Only a granted AuthorizedTask constructs the epoch and digest binding with a metadata-only anchor. The scheduler reserves first. The host appends or confirms the acknowledgment before publishing the reservation. An uncertain commit remains undispatched.
2. The scheduler owns FIFO, foreground priority, cancellation, queue expiry and lease identity. Detached execution checks committed origin before and after work. Native execution checks ownership, source scope and current dependencies. Fitting preserves order, whole history groups and the actual subset used. The strict single-text schema, normal stop, generated origin, required source prefix and ordered optional subset are all checked. Recovered evidence must match the archived binding exactly.
3. Native handoff exits and attempts restoration before scheduler finalization. Under the condition, cancellation, failure, mismatched IDs and invalidation gate publication. The injected hook revalidates and calls L3 archive before a completed result becomes observable. Archive failure cannot publish ready. No profile lock spans inference.
4. The host pins and revalidates separately for delivery. L3 checks identity, content digests, approvals, withdrawal, revision and incarnation under lock and records consumption with the public continuation. The scheduler then records the delivered turn. A commit-only retry retains the pin. Reopening recovers eligible unconsumed evidence only.

The host lost receipt construction, label and cause formatting, and detached envelope assembly. It retains profile-scoped status lookup, acknowledgment and grants. The adapter lost budget calculation, receipt serialization, progress interpretation and public state construction. It supplies scoped telemetry and transports the result. BackgroundJob derives internal receipt, dialogue and API views. An execution result can be completed while its public status is ready. A consumed or invalidated job is no longer ready. Manual raw status, unavailable restored telemetry, delivery errors and remote uncertainty remain distinct. The UI translates a completed wire receipt for replay and checks epoch/version. It never infers completion from generation counters.

Queue limits remain 4 background, 8 foreground, 32 terminal snapshots and 900 s detached retention. Manual limits remain 2048 prompt, 128 output, 2048 characters and 20 s. Production automatic defaults retain a 40-token floor, 1024 task tokens, 192 output and 24 s wait. Qualified sequential Qwen reserves 1024 private and 256 final tokens with 120 s execution and a separate 24 s queue. Terminal opt-in, remote timeout plus two seconds, application default-on and explicit disable remain distinct. No model, sampling, instruction, allocation or admission change.

## Qualification

| Gate | Result |
| --- | --- |
| Focus | C 207 +33 subtests. D1 expanded 412 +63. D2 396 +122, then 451 +151 with version, readiness and race checks. All 45 frozen rows unchanged. |
| Clean source | 250 passed, 8 conditional vocabulary skips, 215 subtests. Linked 258 passed and 215 subtests. |
| Maintained overlay | 996 passed and 464 subtests. All previous 994 IDs retained, including the same 738 local-only IDs. |
| Frontend and packaging | 16 passed. Offline wheel and Git archive imports, absent retired paths and fixture, no eager llama_cpp, terminal and separate-host CLI help passed. Remote wire tested with fixtures. |
| Native vocabulary and templates | Real Qwen grammar and fit, real Gemma formatting. C freeze output byte-identical, joined instructions 499 and routing 136 tokens. All 134 ordered records equal to C after excluding timing only, B 46, D 38, F 50. The 19 qualified C count changes remain. |
| G.3 | Nine passed. Bound sources 6/5, four required facts once each, retry states 1/1/2/1/0/0. Paired UUIDs reproduced identical C and D lengths. |

[Two new synchronized tests](../tests/test_step7s6d.py) pause at handoff exit and check cancellation versus successful publication, epoch, versions and view agreement. Existing scheduler, async_delegation, lazy_duplex, native_background and independent_runtime suites cover reservation, failed or uncertain acknowledgment, queue and active shutdown, deadlines, cancellation, preemption, pressure, lease exclusion and deferred restoration. Remote, late_delivery, automatic_finding_delivery and 7S5 C/D/F/G.3 cover malformed output, evidence scope, failed archive, pins, revision races, withdrawal, commit-only recovery and restart. Details and commands are in the progress log.

### One weighted journey

[Observer](step7s6d/observe.py) and [sanitized evidence](step7s6d/native.json). Synthetic G.6 case B, free routing, llama-cpp-python 0.3.38 Metal, independent sequential owners. Gemma 4 E4B QAT 4096, thinking off. Qwen3.5-9B Q4_K_M 2048, thinking configured on. Preflight passed with normal pressure and a 10,505,388,032-byte VM pool on the second sample. Gemma routed D, authorized the exact task and durably acknowledged it. The queued receipt was version 2. Gemma closed before the Qwen load request.

Pressure reached level 2 during loading. The native guard cancelled with `native_resource_guard` and the API reported `l2_resources`. Qwen never reached resident or generation. Worker input size, private/final counts and generation stop are unavailable. No finding, archive, ready state, synthesis or consumption. Gemma restored and completed a direct follow-up. All three Gemma calls stopped normally. HTTP state and reopened profile agreed at revision 2, four messages, zero receipts or continuations. No pending or active jobs, holders or leases. Minimum sampled VM pool 4,950,245,376 bytes, swap change 0 MiB and pageout increase 3.3125 MiB. No allocation or physical free memory inference. No retry or controlled admission. No additional weighted cancellation run because the cancellation mechanics stayed intact.

The oracle requires Pine alone at $93 with $7 remaining. Cedar costs $72 but seats only 12. Oak costs $103. No model answer was available to score.

## Complexity

A counting rules on C and D tracked exports. Production-only diff +720/−740 includes moves. Net reduction is modest. The six local source modules for contracts, delegation, detached execution, native execution, worker and scheduler became four substantive local modules. The new package marker and continued separate-host support are included below.

| Measure | C | D |
| --- | ---: | ---: |
| Tracked app paths / source files | 68 / 66 | 67 / 65 |
| Python files / physical lines | 58 / 14,974 | 57 / 14,954 |
| Total / nonblank source lines | 18,988 / 17,066 | 18,968 / 17,042 |
| Classes / functions / methods | 143 / 207 / 448 | 142 / 210 / 454 |
| Functions plus methods / public callable names | 655 / 354 | 664 / 366 |
| Internal Python edges | 235 | 229 |
| background files / lines | 10 / 2,404 | 5 / 780 |
| reasoning files / lines | 0 / 0 | 6 / 1,794 |
| Host / adapter lines | 1,372 / 1,305 | 1,343 / 1,260 |
| Lifecycle view owners across host, adapter and L2 | 2 scattered projections | 1 job owner |
| Equivalent readiness predicates / version increment sites | 4 / 9 | 1 / 1 |
| Task budget types / automatic-to-worker conversions | 2 / 2 | 2 / 1 |
| Schedulers / worker protocols / production handler fixtures | 1 / 1 / 1 | 1 / 1 / 0 |
| Internal path forwarders added / documented worker commands retained | 0 / 1 | 0 / 1 |

Named view, policy and snapshot operations increased callable counts. No pure compatibility forwarders were removed or added. Replaced the old host receipt and adapter data helpers with actual owned derivations. The 45-line fixture and 75-line race test are outside production. No native memory saving is claimed.

## Independent verdicts

| Gate | Verdict | Basis |
| --- | --- | --- |
| D1 consumer inventory | PASS | Tracked, local and dynamic readers |
| Production test-handler retirement | PASS | Development fixture only |
| Task-state ownership | PASS | Matching frozen views and race tests |
| Task-limit ownership | PASS | Separate policies and shared conversion |
| Reasoning package ownership | PASS | Seven old paths removed, supported CLI retained |
| Scheduler behavior | PASS | Condition, priority, publication and retention |
| Worker authorization | PASS | Exact source and identity checks |
| Finding validation | PASS | Strict schema, fitted evidence and recovery |
| Cancellation | PASS | Deterministic interleavings and actual resource stop |
| Publication ordering | PASS | Synchronized success and cancellation paths |
| Native ownership | PASS WITH LIMITATIONS | Protected handoff observed through load cancellation |
| Foreground restoration | PASS WITH LIMITATIONS | Actual return and follow-up, deferred retry simulated |
| Durable persistence | PASS | Synthetic store, failure and reopen checks |
| Exactly-once delivery | PASS | Deterministic delivery, replay and pin races |
| Restart continuity | PASS | Recovery fixtures and actual cancelled journey reopen |
| Weighted native integration | PASS WITH LIMITATIONS | Safe cancellation and restoration, successful weighted delivery blocked |
| Analytical correctness | BLOCKED | No generated answer |
| Regression verification | PASS | All required suites and references |
| Workspace preservation | PASS | Scratch reversals, path and checksum comparisons |
| Readiness for 7S6E | PASS WITH LIMITATIONS | Engineering gates met, prior qualification limits stand |

## Workspace and next unit

The nine original tracked edits remain unstaged. The original +501/−139 binary diff SHA-1 was `955e5fe418643d1a86d0cc6651da90c2a1f74416`. The final +492/−130 diff is `e90fab120e4bde999c6350768ad56e8308e226d5`. Eight file diffs match byte for byte. The ninth relocates adapter setup in local work. Nine fewer lines move each way because D extracted budget construction from both versions. Reversing D on the scratch adapter reproduced the exact starting bytes.

The same 6,330 untracked paths remain. The [workspace-only migration](step7s6d/workspace.patch) updates 49 scripts and 21 tests without tracking their contents wholesale. Reversing D in scratch reproduced all 142 starting Python readers and preserved C's patch. Five ignored appearance assets and the untracked purge helper match starting checksums. Native reset, forgetting, popup and application changes remain local. Verification used disposable profiles and read-only model links. No user memory, preferences, secrets or model edits.

[7S5 remains ISSUES](STEP7S5_ISSUES.md) with all 35 dispositions, including T05 reliability, J04 fidelity, missed delegation, ambiguous retry, arithmetic, completeness, attribution, false saves, unsupported offers, process language and dialogue quality. Concurrent residency, actual denied restoration followed by recovery, distribution assets and live macOS UI remain unqualified. No broader autonomy claim.

**Stop at D.** [E1](step7s6a/plan.md) will extract shared settings and L3 file primitives, put approval, summary and finding operations under the profile transaction owner, and pass existing locked reads into origin checks and history reconstruction. The unchanged origin reader now lives in continuity/task_findings.py. E1 must test denial, isolation, conflicts, approvals, supersession, withdrawal and synthetic JSON byte parity. E has not started.
