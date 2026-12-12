# Phase 7S5B · Contextual retrieval for L1 and L2

**ISSUES · December 11, 2026.** Both fitted prompts contained all 23 required evidence items across 23 cases. Each previously contained six flagged distractors or stale values and now contains none. Actual Gemma used approved recall and earlier dialogue correctly, then answered an explicit background request itself and got the budget comparison wrong. With the delegation signal controlled, actual Qwen solved it and Gemma delivered the correct finding automatically. The broader regression suite still has baseline failures.

## Acceptance

| Area | Verdict | Evidence and limit |
| --- | --- | --- |
| L1 retrieval | PASS | 17/23 → 23/23 required items. The pressure case recovered the older buffer size while retaining both latest exchanges. |
| L2 retrieval | PASS | 12/23 → 23/23. Implicit comparisons, pre-compaction originals, limits and support reached the fitted worker input. |
| Required evidence | PASS | Exact task and explicit support checked after fitting. Both native constraints matched their user statements byte for byte. |
| Semantic relevance | PASS on this set | Existing English embedding recovered the intended beverage over a lexical distractor and abstained on an unrelated bicycle question. |
| Corrections and supersession | PASS for linked records | The active 72 GB replacement was found through its predecessor's subject. Both consumers omitted the superseded 42 GB. The held-out 31-seat update displaced 22. |
| Context efficiency | PASS | L1 mean fell by 14.82 tokens. L2 mean rose by 17.13 tokens while recovering eleven missing items. Every measurement preserved the tested reserves. |
| Retrieval latency | PASS for these profiles | Warm medians remained under 0.4 ms. More weak-match queries now pay for embedding. No large-profile latency claim. |
| Native utilization | ISSUES | Three foreground checks and controlled automatic delivery passed. Unforced reasoning and delegation failed on the same comparison. |
| Authorization and isolation | PASS on tested boundaries | Denied credentials, pending or revoked approval, foreign session/profile, skip-memory and queued revocation tested. Worker provenance and cold-load revalidation remain in force. |
| Production regressions | ISSUES | Same eight Python failures before and after. One recovered frontend fixture also fails. All 16 new tests passed. |

## Starting point and audit

Base `b98be847`. The consolidated 7S4F closure is in `469b478d:docs/STEP7S4CD_HANDOFF.md`. The latest available 7S5A handoff was the incomplete local `/private/tmp/akane-7s5a/handoff-draft.md`. Its routing, repeat protection and delivery discussion was checked against live source. The later private route-label handling is present. No changes to routing, sampling, the compact UI, delivery, model ownership, storage schema or permissions.

The working tree already contained edits to character and conversation instructions and three UI files. These stayed local. The measured prompt files had SHA-256 values `5f055e7dff7fa87a0102d98c2280c71dac6cee218616b64efcb9c4922de439ac` (character) and `b6ff6df559c550c68a97e035afe92754cd90e80fb0b6416030c7027d391b5304` (conversation). A clean checkout alone therefore has different prompt wording. The matched baseline used the base AI sources with these same local prompt files.

- L3 validates profile, session creation time, revisions, summary ranges and exact approved user spans under the store lock. Snapshot history overrides the transient dialogue buffer. Unfinished assistant text stays out. Manual selection, approval, exclusion, follow-up expiry, redaction and source validation remain application-owned.
- One shared word previously prevented sentence recall. Weak singleton matches in longer queries now yield to the existing encoder, with explicit labels, shared names, nearby support, pins and updates protected. Stems also pass through the stop list. The macOS 512-dimensional sentence vectors remain profile-local with 64 candidates, eight new records per search, a 512-character bound, 0.52 floor and 0.10 separation. Strong matches retain lexical ranking. The encoder can abstain or be unavailable.
- Superseded records can supply search terms for their active successor. They cannot supply the returned quote. A whole superseded user turn and its reply are omitted from automatic history, and affected aggregate segments are withheld conservatively. Mixed turns retain unrelated information and can still contain obsolete spans. Deleting a memory removes its approval and content from the memory store. It does not erase independent transcript history. Unlinked contradictory statements still require interpretation.
- L1 previously dropped all but the newest four segments and, on overflow, started with the last eight turns. It now ranks segments and protects matching original exchanges after the latest protected turns, retaining chronological order. A fitting relevant quote can displace older unrelated dialogue. Approval metadata can refer to a retained original. Explicit attachments keep their exact quoted text and the earlier assistant response separately attributed. Native fitting still checks every candidate and preserves the current user message.
- L2 previously examined only eight entries and suppressed all additional dialogue with an attachment. It now selects up to two relevant completed pairs, including strongly matched originals from validated covered ranges. Short plural references can recover two adjacent exchanges with a shared subject. The host excludes the attachment itself, pending task origins, credentials and exact approved duplicates. Approval-backed evidence goes through worker revalidation. The metadata-only task anchor, 1,000-character optional allowance, two-memory cap and exact source binding are unchanged. Summaries, receipts and findings grant no work authority.
- Native prefix reuse still requires compatible scope, layout, token IDs and valid KV positions. The normal short path keeps the original chronological prefix. A changed earlier segment may invalidate part of it. No added model call, persistent analytical search or new cross-session access.

## Matched retrieval measurements

Run `.venv/bin/python -m scripts.evaluate_step7s5b` from the project root. The 14 development and nine separate held-out cases use disposable JSON stores, the actual local embedding implementation, both GGUF vocabularies and embedded templates, production L1 assembly and L2 selection/fitting. The driver measures selection independently of generated answers. It evaluates both paths for each query without requiring a route decision. The held-out cases stayed separate from development assertions. The compact set checks designated strings in the fitted prompt, so zero flagged items does not imply every other word was useful.

| Split | Required found before → after | Flagged unwanted before → after | Duplicated targets before → after | Mean input tokens before → after |
| --- | --- | --- | --- | --- |
| L1 development | 8/13 → 13/13 | 3 → 0 | 2 → 0 | 1736.93 → 1721.43 |
| L1 held-out | 9/10 → 10/10 | 3 → 0 | 2 → 0 | 1546.56 → 1532.78 |
| L2 development | 7/13 → 13/13 | 3 → 0 | 0 → 0 | 277.50 → 293.21 |
| L2 held-out | 5/10 → 10/10 | 3 → 0 | 0 → 0 | 242.11 → 261.44 |

The L1 maximum was 3,768 → 3,597 tokens, with 256 reserved in 4,096. The memory-pressure case went from 3,768 without the requested trackball to 3,554 with it. Qwen's maximum was 734 both times. The dense case retained the current task and 53-space constraint, dropping an oversized optional pair to preserve 1,024 private and 256 final positions in 2,048. The existing source-only handling of larger required inputs was unchanged. Segment fixtures exercise storage and fitting with synthetic aggregate content and metadata. Their compression quality was not measured.

Each case used one first read and five warm reads. Timing includes validated assembly and, for L2, host selection, excluding setup, fitting and generation. Median of the 23 per-case warm medians was 0.356 → 0.374 ms for L1 and 0.372 → 0.399 ms for L2. Worst warm case medians were 4.605 → 4.904 and 4.610 → 5.060 ms respectively. Maximum first read was 82.162 → 82.586 ms across both roles. Semantic search accounted for the slow cases. Local transient rows are in `/private/tmp/akane-7s5b.UbGra1/{base,verified}.jsonl`.

## Actual models

Run `.venv/bin/python -m scripts.native_step7s5b` on the qualified Mac with both files free. The script uses an isolated store and process-only sequential configuration. Startup otherwise resolves to concurrent scheduling. Gemma 4 E4B QAT UD-Q4_K_XL used thinking off and foreground seed 320. Qwen3.5-9B Q4_K_M used qualified thinking, 72 seconds private and 120 seconds execution. Both retained production sampling. The first run allowed the model to route freely. The reproducible script controls only the task's initial decision. No private reasoning was collected.

- Approved preference, 1,382 input tokens. Gemma said “Your favorite warm drink is jasmine tea.” The distractor trail was absent.
- Topic switch, 1,287 input tokens with 1,240 reused. Neither approved quote was present. Gemma said “A ripe lemon is typically a bright, vibrant yellow.”
- Earlier reference, 1,432 input tokens with 1,354 reused. Gemma said “The cheaper room, Elm, has 8 seats.”
- Unforced comparison, 1,487 input tokens with 1,425 reused. Gemma repeated its earlier incorrect claim that $60 exceeded $65 and chose neither room. The user limits and both prices were present. This is a routing and model interpretation failure.
- Controlled delegation used a real Gemma acknowledgment. Gemma closed before Qwen sampled. The native 445-token worker input matched the exact task, $65 cap, nine-seat minimum and both offers. Qwen returned “The Ash room qualifies with 10 seats for $60, leaving $5 of the budget remaining.”
- Qwen closed before Gemma restored. The 3,120-token delivery produced “Ash qualifies with 10 seats for $60, leaving $5 of the budget remaining.” The consumed receipt and one assistant-only continuation were observed at revision 4, version 5. The native journey preceded final deduplication and ranking refinements. The final code was rechecked with native tokenizers and integration tests, without another weight benchmark.

## Regressions and checkpoint

The checkout lacks the previously removed application tests and GGUF fixture. Plain pytest initially had 11 collection errors. For the full comparison, recover `app/tests` and `scripts/gguf_fixture.py` from `469b478d` into a temporary tree, with the working UI, docs and audit helper linked there. Add that tree to `PYTHONPATH` and its app directory to `app.__path__` for the loopback imports. Run pytest on both `tests` and the recovered app tests with host loopback and pressure counters. No tracked test assertions were changed.

- Matched base had 933 passes and eight failures. Final had 949 passes and the same eight failures. Both had 464 passing subtests. Five legacy registry, expiry or queue tests expect another task for a repeated request. The other three concern the lazy warm-start count, local conversation wording and a 5,000-byte mock tokenizer capacity. Failure names matched exactly.
- Focused retrieval, memory, compaction, routing privacy, cancellation, budget and native-adapter tests passed 324 tests and 269 subtests. The recovered application suite plus three scoped worker and revocation cases passed 61 tests. No-model startup, CLI help and empty-profile listing succeeded.
- Node passed 17/18 including the recovered tests. The recovered compact indicator VM fixture lacks the current UI's `POPUP_ROLE` global. The live popup was not requalified.
- Production changes are `app/ai/continuity/context.py` (+23/−3), `app/ai/continuity/retrieval.py` (+55/−14), `app/ai/conversation/context.py` (+72/−19) and `app/ai/host.py` (+37/−22), totaling +187/−58. New `scripts/evaluate_step7s5b.py`, `scripts/native_step7s5b.py` and `tests/test_step7s5b.py` add 205, 106 and 105 lines. With this handoff the checkpoint totals +671/−58 (net +613). It excludes local prompt and UI edits, private state, settings, model files and logs.

**Stop at 7S5B.** Next is 7S5C. Start with the supplied Juniper comparison and the prior inventory arithmetic miss. Preserve exact inputs, vary reasoning only in that phase, and distinguish a direct routing miss from worker constraint loss. Continue with 7S5D, E, F and G, then 7S6, 7S7, 7S8, Phase 8, 7C and 9 in the existing order.
