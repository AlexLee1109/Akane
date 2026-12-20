# G.1 · Memory baseline

## Intake

Local `main`, 66 ahead of cached `origin/main`, HEAD `3f41412738bf360307bf5ba5bc7565953830540f`, committed app tree `055753b38342be4c824b4895854f0cf6590bf9cb`. Original staged files are `app/ui/popup.py` and `app/ui/static/index.html`. The working diff includes those two, `.gitignore`, `pyproject.toml`, `app/ui/assets.py` and `app/ui/static/{app.js,runtime-settings.js,styles.css}`.

| Git input to `shasum` | Entries | Intake SHA-1 |
| --- | ---: | --- |
| `git diff --cached --binary` | 2 | `8e4cc9d7d06cbed40db1977a21eab592d01f0038` |
| `git diff --binary` | 8 | `cc4e9a1ff5bcf863bf7ac5b46acb8d3afd43d8c6` |
| `git ls-files --others --exclude-standard -z` | 6,329 | `5d71648301ce36efe4e25356736c361800581d5c` |
| `git ls-files --others --ignored --exclude-standard --directory` | 34 | `ec1a31b4ae5632b7ad25645f1193fb110df09721` |

All 202 entries in the prior `assets` and `mouth` manifests passed `shasum -c`. The lead independently confirmed the fingerprints, unchanged settings allowlist, clear holders and no diagnostic listeners. No production profile contents used.

## Runtime held fixed

The clean base export resolved independent owners, automatic asynchronous delegation, lazy L2, 4,096 / 2,048 contexts, L1 embedding `on`, both output requests `last`, deliberate L2 and 120 s execution. The concurrency request is true. The empty `app/session.py` qualification set selects protected sequential operation locally. Retain the [7S8F settings and limits](../STEP7S8F_PRODUCTION_RUNTIME_HANDOFF.md#settings-and-rollback).

- Gemma 4 E4B QAT, qualified lazy table, thinking off. Qwen3.5-9B Q4_K_M, automatic embedding, 1,024 private positions including boundary, 256 final, 72 s private, 120 s execution, 24 s queue, 20 s load.
- Both use last-row text output on qualified profiles, 512 / 256 batches, Q8_0 K/V, six threads, full Metal, mmap and flash attention. Sampling, admission, cooldown, restoration, independent overrides and external worker boundaries stay fixed. The F paired pressure stop remains final.

## Authority and work map

1. Application.reserve binds request and session incarnation. ConversationHost prepares the exact current turn. JSONContinuityStore stores matching user and assistant entries in version 1 session JSON after a turn commits, with revision checks under the profile lock. Separate continuations hold assistant-only delivery. The user message remains the sole task authority.
2. JSONMemoryStore verifies exact completed user spans against the original session, source and time. Editor or maintenance proposals are bounded stubs, never approval. Only an explicit bound approval, supersession or deletion changes approved evidence. The profile JSON v1/v2 file contains approval chains and redactions. Deletion can leave dialogue intact. Atomic file publication, ownership and link checks remain in force.
3. ContextAssembler reads session, summary and approved state under lock. Relevant groups rank token overlap, topics, rarity, recency and pins. Identical content shares attribution. Focus can extend a follow-up. Optional OS English semantic recall indexes up to 64 distinct candidates with 8 new encodes per search. Siblings are limited to 32 within a scan of 128 directory entries with a 2 MiB per-sibling bound. Historical evidence limits exchanges and delivered origins to 64 each. Delivered findings require verified sources and ancestors. They remain attributed L2 conclusions.
4. Conversation fitting protects the current user, recent exchanges and output reserve, reducing low-priority segments or older dialogue as necessary. L2 gets a bounded subset of original evidence with its own fit and authorization checks. Summary prose is ineligible as worker authority. Receipt, pin, atomic continuation and consumption protect once-only delivery.
5. Maintenance captures eligible older pairs before dispatch and publishes only against validated sources and frontier. The existing L2 scheduler prioritizes user tasks, defers cold work for a quiet second, and preempts maintenance for foreground demand. Independent protected owners retain the full load, cancellation and recovery policy.

## Evidence ledger at intake

| Issue | First observation and expected check |
| --- | --- |
| H03 | [Earlier profile scans](../STEP7S5_ISSUES.md) spent up to 70 ms on warm retrieval. _state validates source sessions then historical_evidence reopens siblings. Measure actual lock, scoring, reads, history and receipt costs. |
| Freshness | Context selection checks whole superseded messages but a deletion retains only a digest. Test aggregate segments, mixed spans, withdrawn approvals and worker attribution after reopen. |
| Review lifecycle | stage checks proposal ID and exact source equality. Re-extract an alternative span after redaction and verify that inactive content stays out of automatic review. |
| Maintenance | Periodic admission records the checked revision before one bounded publication. Check a static eligible backlog through multiple idle windows including interruption. |

Earlier [retrieval](../STEP7S5G3_RETRIEVAL_QUALIFICATION_HANDOFF.md), [analytical memory](../STEP7S5D_ANALYTICAL_MEMORY_HANDOFF.md), [storage](../STEP7S6E_MEMORY_SIMPLIFICATION_HANDOFF.md) and [runtime](../STEP7S8F_PRODUCTION_RUNTIME_HANDOFF.md) remain controls. Local maintained tests supplement tracked tests on approval, summaries, periodic scheduling, correction, persistence and recovery. No storage relocation.

## Frozen pre-change observations · 3f41412

The four original measurements completed before the continuation. The earlier private scratch directory was absent on recovery. These are the complete surviving numerical columns from the printed reduction, in milliseconds. Warm triplets are median / nearest-rank p95 / max. Peak RSS is process MiB. Raw per-turn samples, direct lock duration, contention and individual file totals did not survive. Do not impute them. Recreated the same seeded synthetic histories for candidate measurements only. Receipt UUIDs and generation times can vary. Different host conditions make absolute speed ratios descriptive.

| Approved file rows | First | Warm | Source validation | Ranking | History | RSS |
| ---: | ---: | --- | --- | --- | --- | ---: |
| 100 | 97.710 | 11.758 / 44.723 / 46.032 | 2.664 / 2.829 / 3.377 | .424 / 33.384 / 34.190 | 5 / 5.286 / 5.467 | 87.31 |
| 1,000 | 115.427 | 51.240 / 83.158 / 86.185 | 25.473 / 30.067 / 30.688 | 4.018 / 35.465 / 36.599 | 17.005 / 17.674 / 21.316 | 94.44 |
| 10,000 | 541.279 | 482.944 / 534.001 / 534.001 | 276.365 / 287.911 / 287.911 | 41.104 / 71.863 / 71.863 | 141.644 / 180.690 / 180.690 | 166.72 |
| 50,000 | 2717.792 | 2749.187 / 2850.451 / 2850.451 | 1567.590 / 1637.618 / 1637.618 | 210.339 / 247.995 / 247.995 | 913.063 / 941.478 / 941.478 | 480.69 |

Same result at all four sizes with OS encoder present. 12 of 13 expected quotes in 23 selections, 11/12 positive queries correct first, zero negative injections across four. In benchmark.py anchor order, non-exact cases were old [0,4,3,2], sibling [3,0,2], person [5,13,6], similar [6,5], topic [7,8], paraphrase [], project [14,15], held [4,0]. This measures automatic quote selection separately from rendered context and model use.
