# Phase 7S5D · Persistent analytical memory

**ISSUES · December 12, 2026.** Both fitted prompts recovered 15/16 required findings after reopening. On the separate held-out set, 4/5 (80%) fell short of the provisional 85% goal. Gemma recalled a real prior conclusion directly and delegated a changed request. Qwen reconsidered it correctly but omitted requested margins. The second automatic delivery initially overflowed. After removing repeated metadata, restarting delivered that same archived result once, without another worker call.

## Independent verdicts

| Area | Verdict | Evidence and limit |
| --- | --- | --- |
| Persistent analytical retention | PASS | Completed, delivered v1 results survive intervening turns, compaction and restart. No new store. |
| Semantic analytical retrieval | ISSUES | 11/11 development, 4/5 held for each consumer. The crate paraphrase failed selection. |
| L1 analytical recall | PASS on the native journey | Direct Ash and $5 after an answer-free segment and two unrelated exchanges. No Qwen load for recall. |
| L2 analytical continuity | PASS on evidence | The second worker received the previous conclusion, both offers, approved constraints and exact new request. |
| Retrieval relevance | ISSUES | No flagged distractors or duplicates. One miss per layer on the same held-out case. |
| Correction handling | PASS for explicit links | Withdrawals, exclusions, approval deletion and supersession suppress dependent evidence. The active replacement remains eligible. |
| Historical finding attribution | PASS | All 15/15 fitted hits per role carried the unverified analysis label. Source identities stay with the host. |
| Profile and session isolation | PASS | Other profile, different session, replaced incarnation and deletion denied or empty. No broader finding permission. |
| Delivery lifecycle preservation | PASS after fix | Two tasks, two assistant continuations, zero duplicates. Historical reads do not claim or publish work. |
| Restart continuity | PASS | Reopened before recall, during recovery of the pending fee result and after its consumption. |
| Context efficiency | ISSUES | All fitted and no unrelated token growth. Embedding a large archive during unrelated search added measurable latency. |
| Native integrated behavior | ISSUES | Successful direct recall and changed decision. Omitted margins and a required recovery after the initial delivery overflow. No uninterrupted rerun on the final code. |
| Production regressions | PASS on maintained suites | 943 Python tests, 464 subtests, 15 frontend tests. |
| Implementation simplicity | PASS | One receipt decoder, shared rank primitives and encoder, one optional result, unchanged inference count. |

## Architecture and authority

Base 3fd75506. Reviewed the [7S5B handoff](STEP7S5B_CONTEXTUAL_RETRIEVAL_HANDOFF.md), [B.1](STEP7S5B1_NATURAL_CONVERSATION_HANDOFF.md), [A.1](STEP7S5A1_AUTOMATIC_DELEGATION_HANDOFF.md), [C](STEP7S5C_ANALYTICAL_REASONING_HANDOFF.md), [native ledger](STEP7S5C_NATIVE_RESULTS.md), the consolidated 7S4F closure in 469b478d and the surviving 7S5A draft. The latter still has placeholders. [Progress and reproduction notes](STEP7S5D_PROGRESS.md) record the local evidence.

The host accepts a private model decision against the exact user turn, session incarnation and profile. It reserves the job and commits the acknowledgment. The detached worker verifies the original and optional sources after borrowing, then the scheduler validates and archives successful results before publication. A delivery pin binds the exact result and target revision. L3 atomically writes the assistant continuation and task URI, or records delivery in a paired assistant reply for explicit selection. Original turns survive compaction. The prior restart reader skipped delivered records. Neither consumer searched them, and scheduler invalidation was transient.

The locked archive reader now separates pending recovery from read-only consumed evidence. Historical selection requires a completed receipt, a durable delivery marker, a matching session and acknowledged origin, valid source hash, exact attribution and valid result text. A pending, withdrawn, unsupported, incomplete or malformed row cannot enter historical search. The same text validator rejects reasoning tags, empty strings and ellipses. The native worker still requires a normal stop and strict JSON. Failed and cancelled jobs produce no successful evidence. Reading history cannot schedule, republish, consume or approve anything.

- **Compatibility.** Two optional v1 receipt fields. A context-bearing receipt records the identifiers of approvals actually fitted in `memory_ids`. A redacted approval loses its source, so the former turn reference alone cannot distinguish it from dialogue. Explicit scheduler withdrawal writes `invalidated` under the profile lock using existing atomic publication. No rewrite of result text, IDs, sessions, approvals, scopes or delivery markers. Old records remain readable without a migration. For a legacy supplemental receipt with no approval IDs, any deleted memory makes the old attribution ambiguous and suppresses historical reuse conservatively. A pre-feature transient withdrawal cannot be reconstructed. Older binaries can reject rows with unfamiliar optional fields.
- **Applicability.** Blocked sources include superseded or excluded approvals. Missing approvals, unavailable originals and invalid ancestors withhold derived results, including on a queued worker recheck. The host can bind one additional L2 source to the worker. Each new result retains only the ordered sources actually used. Missing or modified historical input is dropped before sampling. Historical analysis stays separate from approved memory, user speech and aggregate summaries. Exact duplicate text already supplied can remove the extra copy. Independent transcript history remains subject to its existing rules. Semantic equivalents, unlinked corrections, and wrong but well-formed findings still require judgment.
- **Selection.** Search the latest 64 delivered task origins within the authorized session. Validate older to newer for dependencies. An ancestor outside the window can suppress a dependent result. Exact task or identifier, normalized terms, inverse-frequency weighting, original support, task matches and recency guide selection. A short adjacent reference can follow a delivery URI. Weak matches can use the existing local English sentence encoder over distinct original tasks of at most 512 characters. The same encoder and matching implementation serve separate bounded, disposable vector caches so the approved-memory cache stays intact. Existing 0.52 floor and 0.10 separation unchanged. Up to eight new candidate encodes and one query per search per category. The existing JSON document still parses in full. No scalability claim.
- **Fitting.** L1 tries one optional result after current input, retained history, summaries and fitted approvals, before the private routing decision. The host continues to control authorization, exact repeats and pending jobs. Similarity cannot select a route or deduplicate completed work. Remote execution receives no new evidence. Local L2 includes at most one result within the same 1,000-character optional allowance, after selected dialogue and approvals, and tries it last on overflow. Required task, support and native reasoning and output reserves stay protected. Automatic delivery uses the existing separate synthesis path. Per-message UUID and timestamp metadata on that prompt duplicated host records. Removing the metadata kept all dialogue, origin, source aliases, claim checks and output limits.

## Frozen measurements

[Baseline](step7s5d/baseline.jsonl) and [retained](step7s5d/retained.jsonl) use the [same cases](../scripts/evaluate_step7s5d.py). Each case used disposable source-bound stores, a continuation without answer text, a fresh store handle, real templates, local embeddings and both production fitters without sampling. The baseline used the working tree before production edits. The dev set includes representative wrong savings, impossible seating and an invented clock. Retrieval measures preservation of these errors as attributed evidence, never their truth. The held-out crate question asked how many complete packages the crates yielded. It failed before fitting. No threshold retune.

| Role and split | Required selected before → after | Required fitted before → after | Mean prompt tokens before → after |
| --- | --- | --- | --- |
| Gemma dev | 0/11 → 11/11 | 0/11 → 11/11 | 1208.69 → 1273.92 |
| Gemma held | 0/5 → 4/5 | 0/5 → 4/5 | 861.50 → 912.33 |
| Qwen dev | 0/11 → 11/11 | 0/11 → 11/11 | 264.54 → 282.23 |
| Qwen held | 0/5 → 4/5 | 0/5 → 4/5 | 267.00 → 278.50 |

Each role fit 19/19 inputs before and after. Each had 0/19 flagged unwanted selections and 0/19 duplicated target conclusions, including 0/3 unrelated hits. No token increase on those three. Max input 2,962 → 3,038 for Gemma and 325 → 319 for Qwen. The 256 ordinary response allowance and 1,024 private plus 256 final positions remained available. The [7S5B rerun](step7s5d/context.jsonl) retained 23/23 required items, zero flagged unwanted and zero duplicates per layer before and after. Maxima 3,415 and 734. These are designated string checks, not general accuracy estimates.

| Selection timing in ms | Median first read before → after | Median warm before → after | Max first after | Max warm after | Timed encodes over 114 reads |
| --- | --- | --- | --- | --- | --- |
| L1 | 0.794 → 1.343 | 0.370 → 0.678 | 104.022 | 34.830 | 0 → 89 in 344.03 ms |
| L2 | 0.782 → 1.104 | 0.417 → 0.623 | 37.380 | 38.311 | 0 → 89 in 336.74 ms |

First read means cold store handle. The encoder may already be initialized. Warm denotes the median of five following reads, then the median across 19 cases. L2 includes host selection. Timing excludes fitting and generation. The 97-receipt topical hit needed no encoding. The unrelated miss still filled vectors over six reads, nine calls per read including the query. Warm medians rose from 2.861 to 34.830 ms and 3.478 to 38.311 ms respectively. Small unrelated searches took about 5 ms warm. No broad latency or fully warmed large-cache claim. End-to-end conversation latency was not benchmarked.

## Protected sequential native run

Darwin arm64 M3 Pro, Metal, llama-cpp-python 0.3.38. Independent Gemma 4 E4B QAT UD-Q4_K_XL, 4,096 context, thinking off, 499 combined Markdown tokens, 256 ordinary, 64 acknowledgment, 384 delivery. Qwen3.5-9B Q4_K_M, 2,048 context, thinking on, 1,024 private, 256 final, 72 s private and 120 s execution. Seeds 320 and 84121. Default automatic and async delegation and lazy loading stayed enabled. The default requests concurrency. Test processes explicitly disabled it. No simultaneous residency, model changes, extra inference passes or saved private reasoning.

1. Controlled the initial route only. Approved “The Juniper workshop budget is $65 and we need at least 9 seats.” Earlier offers were Elm 8 seats for $40 and Ash 10 for $60. Asked which room qualified and how much was left. Gemma acknowledged. Qwen used 392 input tokens, 1,023 private and 51 final. It chose Ash, excluded Elm and found $5 left. Gemma delivered “Ash qualifies with 10 seats for $60. You'd have $5 left over.” Revision 4, version 5. Both models closed. Reopening found no pending work.
2. Added two unrelated fruit exchanges and committed a synthetic aggregate covering the first four exchanges without the answer. Asked “Which room did we settle on for the Juniper workshop, and how much was left?” The 1,192-token Gemma prompt included the raw attributed finding. Gemma replied directly, “Ash qualified. It cost $60 for the 10 seats, which fits within the $65 budget, leaving you with $5 left over.” No worker loaded.
3. Asked “Please delegate a new comparison of the Juniper workshop rooms in the background. There is now a mandatory $7 fee per room. Using the approved budget and seat requirement, which room qualifies now? Give the totals and margins briefly.” Gemma chose delegation at 1,279 tokens. Qwen's 550-token prompt matched that task exactly, with the prior conclusion, approved quote and both offers. It found neither qualifies, Elm $47 with eight seats and Ash $67 with ten. It omitted explicit margins. This is a worker completeness issue.
4. The follow-up was published, then synthesis failed before sampling. The legacy prompt was already 4,265 tokens. The finding added 460, within the 1,024 attachment limit. Removing repeated history metadata reduced the same prompt from 4,725 to 1,570 plus the unchanged 384 reserve. Reopening just Gemma delivered “With the mandatory $7 fee, neither room qualifies. Elm costs $47 for 8 seats, failing the seat requirement of at least 9. Ash costs $67 for 10 seats, exceeding the $65 budget.” The missing explicit margins remained. Revision 8, version 10. Another reopen found zero pending deliveries and selected the newer result with the prior L2 reference.
5. The first attempt had stopped after initial delivery on a fixture path assumption. The corrected harness uses the locked archive reader. The integrated evidence spans the subsequent native run and recovery. Final vocabulary replay reproduced the 1,192, 1,279 and 550 input counts and historical content. The first delivery ran before metadata removal. The final uninterrupted journey was not repeated. No observed unforced recall or follow-up routing error in this sample.

## Verification and scope

Run from the repository root on the qualified Mac with the two files free. Let each command exit first. The synthetic native driver sets sequential operation before loading settings. The maintained tests need host loopback and memory counters.

```sh
.venv/bin/python -m scripts.evaluate_step7s5d
.venv/bin/python -m scripts.evaluate_step7s5b
.venv/bin/python -u -m scripts.native_step7s5d
.venv/bin/python -m pytest -q tests
node --test tests/*.cjs
```

Focused run passed 337 tests and 256 subtests. Maintained Python passed 943 tests and 464 subtests, up from 915 tests. Node passed 15/15. The staged source export passed 204 tests and 215 subtests with one local-model probe skipped there and passed in the workspace. The older unmaintained frontend fixture lacking POPUP_ROLE was not restored or rerun. No test fixtures restored or existing assertions weakened. Negative tests covered zero returned historical results across three terminal failures and eight malformed archive variants, explicit skip and exclusion, one supersession, one deletion, forged queued content and invalidated ancestry. Both layers received no unauthorized finding in the other session, foreign profile or replacement session. Cross-profile mismatched handles and old incarnations were rejected. No historical read changed approval or delivery state.

Production **+286/−56, net +230** across these 12 paths.

| Files under app/ai | Responsibility |
| --- | --- |
| contracts.py, context_contracts.py | Typed historical evidence and bounded source binding |
| continuity/task_findings.py | Shared receipt validation, consumption filtering, withdrawal and dependency checks |
| continuity/json_store.py, continuity/semantic.py, continuity/retrieval.py | Bounded vector cache, shared encoder and ranking |
| continuity/context.py, host.py | Authorized selection and worker evidence |
| background/native.py, background/scheduler.py | Optional fitting, serialization and durable withdrawal hook |
| conversation/context.py, conversation/interaction.py | Optional foreground evidence and compact continuation metadata |

Removed duplicated recovery-only validation and redundant prompt metadata from continuation synthesis. No alternate storage backend, dialog rules or solver. Tests add 253 lines across tests/test_step7s5d.py and tests/test_automatic_finding_delivery.py. Evaluation adds 275 lines across scripts/evaluate_step7s5d.py and scripts/native_step7s5d.py. The 122 measurement rows are synthetic. Existing unrelated edits, local-only suites, UI work, real stores, preferences, models and raw native logs remain outside the checkpoint.

**Stop at 7S5D.** Continue with 7S5E critical evaluation of worker findings, especially the incomplete inventory, contradictory seating, invented clock, workshop arithmetic and missing margins. Carry the crate miss and native limitations into 7S5G. Preserve 7S5F cross-session work, then 7S5G, 7S6 simplification, 7S7 conversation, 7S8 memory and heterogeneous inference, Phase 8, Phase 7C and Phase 9 in their existing order.
