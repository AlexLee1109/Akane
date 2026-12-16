# Akane 7S6E · Memory, persistence and offline relocation

**PASS WITH LIMITATIONS · 16 December 2026.** L3 now lives in `app/ai/memory/`. Production lost nine Python files and 47 internal dependency edges. All regression, storage and reference gates passed. Weighted Gemma recall and cold reopening passed on the requested rerun with unchanged guards. Synthetic migration and rollback passed. **Real cutover is blocked pending separate authorization.** The active personal store remains at `/Users/alexanderlee/Documents/Akane/app/memory`.

## Repository and scope

Main started +30 at `4e35b01f668d81d80805b8373c592ef620250868`, D production `e08ff0a31538d1aacb1ee3f43102536f643b12a4`, app `5c36b29a185462b2cb484d7e781650ba61ad5eea`. E closed at `4206de74` (+39). The requested recall rerun adds one documentation-only checkpoint (+40). E production **`2030dcce619682341524ca508ce34deb333d6cc8`**, app **`d6b084c9c96a132bd6b94b24d556932f9be24640`**. Empty index at entry and close. No push.

| Checkpoint | Verified scope |
| --- | --- |
| f917697e | D storage freeze and entry state |
| 8d42a8b1 | Shared private file and settings primitives |
| 30ea0131 | Profile transactions, approvals and receipt authority |
| 8d1b5655 | Summary, segment and maintenance consolidation |
| 341866cb | Retrieval, projection and continuity retirement |
| 6327ee5a | Default selection, legacy protection and startup fence |
| 2030dcce | Reversible offline relocation, CLI, crash and profile tests |
| 0e4d420e | Regression, reference, packaging and guarded native evidence |

[Progress and commands](STEP7S6E_PROGRESS.md) · [D baseline](STEP7S6D_REASONING_SIMPLIFICATION_HANDOFF.md) · [Audited cutover plan](step7s6a/storage.md)

## Physical result

Tracked trees at D and E production. All top-level AI paths shown. Conversation and reasoning interiors are folded. No Python sources remain under continuity. Ignored interpreter caches in the working directory are outside the export.

```text
D · app/ai/                             E · app/ai/
├── __init__.py                         ├── __init__.py
├── __main__.py                         ├── __main__.py
├── automatic.py                        ├── background/
├── automatic_contracts.py              │   ├── __init__.py
├── background/                         │   ├── l2_memory.py
│   ├── __init__.py                     │   ├── remote_worker.py
│   ├── compaction.py                   │   └── residency.py
│   ├── l2_memory.py                    ├── contracts.py
│   ├── remote_worker.py                ├── conversation/
│   └── residency.py                    ├── host.py
├── compaction.py                       ├── memory/
├── context_contracts.py                │   ├── __init__.py
├── continuity/                         │   ├── compaction.py
│   ├── __init__.py                     │   ├── context.py
│   ├── compaction.py                   │   ├── files.py
│   ├── compaction_contracts.py          │   ├── findings.py
│   ├── context.py                      │   ├── maintenance.py
│   ├── json_store.py                   │   ├── memory.py
│   ├── memory.py                       │   ├── retrieval.py
│   ├── memory_contracts.py             │   └── storage.py
│   ├── retrieval.py                    ├── prompt_diagnostics.py
│   ├── segment_contracts.py            ├── provenance.py
│   ├── segments.py                     ├── reasoning/
│   ├── semantic.py                     └── terminal.py
│   ├── store.py
│   ├── summary_data.py
│   └── task_findings.py
├── contracts.py
├── conversation/
├── host.py
├── prompt_diagnostics.py
├── provenance.py
├── reasoning/
└── terminal.py
```

All 19 previous paths below were deleted. Paths are relative to app/ai. The last column names the migrated readers and checks. The clean archive and installed wheel also checked every deletion.

| Previous paths | Authoritative owner | Consumers and verification |
| --- | --- | --- |
| continuity/__init__.py | memory/__init__.py | Package discovery and isolated import. Marker only, no forwarding. |
| continuity/store.py, continuity/json_store.py | memory/storage.py and memory/files.py | Host, terminal, CLI, reasoning, adapter, server, config and former migration. JSON failure injection, cancellation, sessions, revision conflicts and startup. |
| continuity/memory.py, continuity/memory_contracts.py | memory/memory.py | Editor, adapter, server, host, projection, receipts and maintenance. Approval, denial, correction lineage, drafts, deletion and reopening. |
| continuity/retrieval.py, continuity/semantic.py | memory/retrieval.py | Host, L1 fitting, profile caches, memory and evidence selection. B/D/F, bounds and historical attribution. |
| continuity/context.py, context_contracts.py, automatic_contracts.py | memory/context.py | Host, common contracts, L1, terminal, adapter and automatic maintenance. Context, pressure, overflow and G.3. |
| continuity/task_findings.py | memory/findings.py | Reasoning, host, storage, projection and adapter. Origin, archival failure, pin, revocation, consumption, retry and restart. |
| continuity/compaction.py, continuity/compaction_contracts.py, continuity/summary_data.py, continuity/segments.py, continuity/segment_contracts.py | memory/compaction.py | Storage, projection and maintenance. Both checkpoint versions, original-source segments, coverage, digest, stale capture and cancellation. |
| automatic.py, compaction.py, background/compaction.py | memory/maintenance.py | Host, Compactor and scheduled executor. Periodic and pressure triggers, foreground preemption, lazy ownership and publication. |

The five principal paths include the package marker. Four further boundaries justify nine files. **files.py** lets settings and migration use descriptor-relative checks and durable JSON publication without constructing a profile. **findings.py** enforces evidence and consumption authority independently of L2 result validation. **context.py** assembles locked projections with their budgets and origins while retrieval ranks candidates. **maintenance.py** owns admission, scheduling and model work outside durable summary transactions. The separate `app/companion/relocate.py` owns offline operations and never runs on ordinary startup.

Migrated 13 tracked scripts and nine existing tracked tests, plus [46 local scripts and 25 local tests](step7s6e/workspace.patch). Added [47 focused cases](../tests/test_step7s6e.py). No historical test retired. The existing setuptools `app.ai*` discovery includes memory. Only consumer imports changed inside C and D. No changes to model construction, guards, prompts, sampling or runtime defaults.

## Authority and compatibility

- The host grants the exact current user request and confirms durable acknowledgment before dispatch. L2 owns execution, cancellation and publication. Native handoff exits and restoration is attempted before archive and ready publication. Archive failure cannot produce ready.
- One JSONContinuityStore owns the profile transaction. Expected revision, session incarnation, profile, task origin, evidence order, support, approval and digest checks stay inside their required locked views. Reuse is scoped to that lock. No transaction lock spans inference. Files sync before replacement, then the parent syncs. Cancellation after replacement can leave a committed write. Identical retries remain distinguishable from conflicting reuse.
- Only explicit editor approval admits a memory. Proposals, model output, historical retrieval and worker findings grant no execution or approval rights. Superseded and withdrawn evidence remains excluded. L3 rechecks the actual fitted evidence and live dependencies at publication and delivery. A pin alone cannot consume. Consumption and the public continuation share a transcript commit. Recovery excludes already consumed, invalidated and undated rows.
- Summary checkpoints and immutable segment manifests share encoding and original-source digest logic. Capture and commit still compare incarnation, revision, protected recent exchanges and base identity. Maintenance creates no implicit approved facts. Lexical, semantic and bounded sibling selection rules remain unchanged.
- All [20 D SHA-256 rows](step7s6e/bytes.txt) matched [synthetic file bytes](step7s6e/freeze.py), including v1/v2 summaries, approval lineage, interrupted write, siblings, pending, consumed, foreign, malformed, undated and redacted cases. No payload schema change or repair on migration. Orphan evidence remains opaque and ineligible.
- L01 remains mitigated. Missing historical approval IDs, exclusion hashes or digests cannot be reconstructed. An independent old transcript may remain quotable. L02 stays deferred. On disposable rollback copies D reopened latest pairs, continuations, deleted memory and one pending receipt. Reader 5434b269 accepted a plain pair and rejected modern continuation and redaction fields. d62586ca withheld the extended receipt. Bytes stayed unchanged. Roll back location with the E reader. Never assume binary downgrade compatibility.

## Storage operation

Metadata only for the real checkout. The tree below applies both before and after E. Session filenames are intentionally omitted. No personal records were inspected for qualification, copied, moved, rewritten or committed.

```text
Akane/                                  D and E
├── app/memory/                         active, 0700
│   ├── .lock
│   ├── .server.lock
│   ├── profile.json
│   ├── memories.json
│   ├── sessions/                       one JSON
│   └── summaries/                      empty
├── data/                               absent
├── .akane-storage/                     absent
└── app/runtime/                        absent
```

The intended destination is `/Users/alexanderlee/Documents/Akane/data`. Fresh projects create a flat local profile there only after excluding competing trees and markers. Source alone continues in place pending approval. An occupied, unverified or competing destination blocks startup. A committed destination requires matching directory identity. Explicit legacy DATA_DIR overrides remain protected, including AKANE_ precedence. Disjoint AKANE_NEXT_DATA_DIR profiles retain custom layout and sibling settings. app/runtime, secrets and models stay in place.

**Only after separate approval**, stop every version, terminal, editor, reset worker and background client. Keep a restricted independent backup. Confirm the intended checkout, unset any explicit Next override in coordination with launchers, check legacy overrides, ensure the destination is absent and use a local filesystem with space for two copies. Run from `/Users/alexanderlee/Documents/Akane`.

**Forward move**

```bash
.venv/bin/python -m app.companion.relocate migrate
```

**Reverse move or abort an interrupted forward move**

```bash
.venv/bin/python -m app.companion.relocate rollback
```

The command checks open handles, takes the exclusive parent fence then server and profile leases, validates records and hashes, verifies a backup and a stage with fresh locks, parks the original and publishes exclusively. Both rename parents sync. Only the final committed journal permits startup. Existing handles hold a shared parent lease. Locks are advisory. Older clients must stay offline. On interruption repeat the same direction offline to resume. Conflicting identities, damaged copies or busy paths require offline resolution. Never merge trees. After new writes rollback verifies and moves the latest state. Keep the private ignored `.akane-storage/` journal, backups and parked originals intact. They retain historical content even after later live deletions. Temporary payloads stay out of the activated copy. No automatic backup purge.

For exactly one former nested `app/memory/data` or `akane_next/data` profile, resolve any `app/.memory-migration` interruption separately. The existing offline `.venv/bin/python -m app.companion.migrate_storage` handles popup aliases and the settings split before a flat move. It is unnecessary here. H reviews that command and old-default writes after cold-open evidence, backup retention and launcher retirement. Keep collision detection while old input remains supported.

The [crash sweep](step7s6e/crash.py) recovered all 43 forward and 42 reverse forced process exits after syncs, journal replacements and directory renames. Additional tests cover abort at each phase, disk denial, failed sync, links, permissions, corrupt/deep JSON, conflicting destination, stale stage, second process, real macOS lsof, popup and CLI opening, repeated invocation, one consumption across cold opens and latest-write rollback. Six flat and formerly nested approval cases denied deleted, superseded and ambiguous legacy dependencies after rollback. These are synthetic, same-device macOS results. Power loss, other filesystems and the real profile remain unqualified.

## Qualification

| Gate | Result |
| --- | --- |
| Clean archive | 297 passed, 215 subtests, eight conditional vocabulary skips |
| Linked archive | 305 passed, 215 subtests |
| Maintained overlay | 1,043 passed, 464 subtests. All 996 D IDs retained, exact same 738 overlay-only IDs |
| Frontend | 16/16 Node tests |
| Distribution | 103 tracked blobs matched in each export. Offline wheel matched 48 Python blobs. Source and installed imports, AI and remote worker help passed. All retired modules absent. |
| B/D/F | 46 + 38 + 50 ordered rows identical to D after excluding only top-level timing fields. C's 19 intentional token changes retained. |
| G.3 | 9/9. Bound 6 and 5, required occurrences [1,1,1,1] both. Variable identifiers yielded 1539/1536 tokens versus D 1545/1535. Paired fixed IDs matched D at 1530/1535. Current request, correction, worker-used evidence, retries and overflow controls passed. |
| Native vocabulary and templates | Both real GGUF vocabularies. C's 21-line prompt and template freeze identical to D, including 499 instruction and 136 routing tokens. llama-cpp-python 0.3.38. |

**[Weighted Gemma recall](step7s6e/recall.py) · PASS on rerun.** The first preflight reported 10,217,357,312 VM bytes. Pressure rose from 1 to 2 during initialization and the guard cancelled loading before generation. Both holders cleared. A separate deterministic replay selected the approved sibling preference once after reopening and withheld it after deletion.

The requested rerun used a clean export of `4206de74` with the same sequential policy and disposable profile. Preflight reported 13,356,711,936 VM bytes against the unchanged 7,516,192,768 minimum. Gemma recalled jasmine tea directly. The approved quote appeared once in 903 input tokens with 256 reserved for output. The streamed reply matched the completed reply. A cold reopen verified the exact question, reply and approved memory ID. Qwen stayed unloaded. Both GGUFs were released and postcheck pressure was 1.

This qualifies one cross-session recall turn. Load reliability under pressure, weighted Qwen delivery and weighted compaction remain unqualified by this test. Gemma 4 E4B QAT 4096 thinking off and Qwen3.5-9B Q4_K_M 2048 qualified thinking on remain configured. Lazy Qwen, default automatic delegation, disable override and concurrency capability are preserved.

## Complexity under A's method

| Measure | D | E |
| --- | ---: | ---: |
| Tracked app paths | 67 | 58 |
| Production source files | 65 | 56 |
| Python files | 57 | 48 |
| Python physical lines | 14,954 | 15,351 |
| Total source lines | 18,968 | 19,365 |
| Nonblank source lines | 17,042 | 17,386 |
| Classes | 142 | 142 |
| Functions / methods / combined | 210 / 454 / 664 | 233 / 454 / 687 |
| Public callable names | 366 | 362 |
| Internal Python edges | 229 | 182 |
| continuity files / lines | 14 / 3,522 | 0 / 0 |
| memory files / lines | 0 / 0 | 9 / 4,378 |
| background files / lines | 5 / 780 | 4 / 539 |
| Separate AI contract modules including common contracts.py | 6 | 1 |
| Compaction and maintenance implementation files, excluding contract files | 6 | 2 |
| Concrete transcript stores / profile transaction owners | 1 / 1 | 1 / 1 |
| Private low-level JSON read paths for settings and profiles | 2 | 1 |
| Durable JSON publication implementations | 1 | 1 |
| Segment forwarding methods | 3 | 0 |

The old package plus five surrounding modules spanned 4,321 lines. E1/E2 removed duplicate codecs, directory handling, repeated reads, unused protocol declarations and segment forwards, reducing production by 132 lines. E3 added 529 net lines including the 319-line offline command. Overall +397 Python lines. Nineteen old files gave way to nine memory modules and one offline command. No compatibility import shims or claim of native memory savings.

## Independent verdicts

| Gate | Verdict |
| --- | --- |
| Persistence contract freeze | PASS |
| Shared file primitives | PASS |
| Profile transaction ownership | PASS |
| Approved-memory authority | PASS |
| Historical retrieval | PASS |
| Durable finding storage | PASS |
| Compaction ownership | PASS |
| Physical memory package migration | PASS |
| Legacy code path retirement | PASS |
| Serialization compatibility | PASS |
| Legacy record compatibility | PASS WITH LIMITATIONS |
| DATA_DIR resolution | PASS |
| Offline migration on synthetic profiles | PASS |
| Rollback with current reader | PASS |
| Actual user-data cutover | BLOCKED |
| Authorization preservation | PASS |
| Withdrawal and supersession | PASS |
| Exactly-once delivery | PASS |
| Restart recovery | PASS |
| Native compatibility for E vocabulary, templates and weighted Gemma recall | PASS |
| Regression verification | PASS |
| Workspace preservation | PASS |
| Readiness for 7S6F | PASS WITH LIMITATIONS |

## Workspace and next boundary

The nine entry edits were +492/−130, binary diff SHA-1 `e90fab120e4bde999c6350768ad56e8308e226d5`. The same nine now show +502/−130, `c614cdd1ef1f0d2b6ba630f0bd89020c77ed5cc7`. Seven diffs match exactly. Server import changes shifted the base blob. Only the local adapter gained default-path and locked reopening integration for the user's existing purge. Reversing only E patches in scratch recovered both files byte for byte. The same 6,330 untracked paths remain. Reversal recovered all 142 entry readers with D migration still applied. The purge helper and five ignored appearance files matched entry checksums. Full forgetting, native reset and popup changes remain local and separately unqualified.

[7S5 remains ISSUES](STEP7S5_ISSUES.md). All 35 dispositions stand, including T05 reliability, J04 fidelity, missed delegation, ambiguous retries, arithmetic, incomplete answers, attribution, false memory-save and capability claims, public process language, awkward conversation and L01/L02. D established free routing, authorization, durable acknowledgment, safe Qwen cancellation, Gemma restoration and follow-up. No generated Qwen finding, weighted delivery or analytical score. Concurrent residency, actual denied restoration followed by recovery, missing distribution assets, live macOS UI and unrestricted use remain open.

**Stop at E.** [F1](step7s6a/plan.md) moves cancellation, generation shapes and GGUF checks below both roles, preserves family templates and sampling, and shares guarded construction where modes match. Verify header, EOG, strict mask, context, prefix, cancellation, sampler teardown, both vocabularies and prompt parity. F owns background/l2_memory.py and residency.py. Preserve the supported remote_worker.py CLI and marker through F until H verifies a replacement. G owns config, adapter, server and UI consolidation. H owns remaining conversation and distribution cleanup. 7S7 and 7S8 retain behavior and resource work.
