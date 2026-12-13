# 7S5F · Cross-session contextual intelligence

**PASS WITH LIMITATIONS · December 13, 2026.** From a new conversation, Gemma directly recalled the room choice and $5 remainder. She delegated the changed request without intervention. Qwen received the original offers, approved limits, historical analysis and exact new fee task. Both models correctly rejected both rooms. Only the new conversation received the follow-up. Both models omitted one requested margin.

| Gate | Assessment |
| --- | --- |
| A · Engineering | PASS. Each role fitted 23/23 development and 6/6 held-out cross-session evidence items. Reopened state preserved both deliveries. |
| B · Security and authorization | PASS on the exercised boundaries. No foreign, stale or withdrawn evidence accepted in denial probes, pending-work transfer, unauthorized publication, promotion to approved memory or duplicate delivery observed. |
| C · Integration and regression | PASS. Protected native journey completed, maintained suites passed, B and D scores preserved. |
| D · Model intelligence | Limited. Correct direct recall, changed decision and conflict resolution on this sample. Incomplete reporting, internal label exposure and a false promise to update a record remain. One successful comparison does not close the high-severity 7S5E failure. |

[Progress and baseline](STEP7S5F_PROGRESS.md) · [Issue register](STEP7S5_ISSUES.md) · [F cases](../scripts/evaluate_step7s5f.py) · [Native driver](../scripts/native_step7s5f.py)

## What the host authorizes

Base fcb728f0. The original host already retrieved approved quotes across the profile through exact user spans. Session snapshots, compaction, job recovery, consumed finding search and delivery used the active conversation. The profile store supports nested profiles and a single-profile layout with a popup alias. NextCompanion derives a stable conversation UUID from the profile and session key, then reopens or creates it. Creation time distinguishes replacement sessions. Deletion still redacts dependent approvals before removing summaries, the matching finding archive and transcript under the profile lock.

The host now discovers optional history during advanced automatic context assembly under that same lock. Skipping memory, memory operations, acknowledgments and attached results do not activate the new search. Listing and search share the session filename decoder. Historical reads never switch the host session, recover other jobs, approve memories or write the source conversation.

- The reader checks at most 32 directory entries including the active file if present. It accepts sibling transcript files up to 2 MiB. Directory order is filesystem dependent. Within this scope it considers up to the last 64 pairs per transcript and retains at most 64 eligible exchanges globally by user timestamp. The analytical window is also 64 delivered origins **total**. Membership in the window precedes relevance ranking. Busy sessions can crowd out older material. Required ancestors outside the window cause conservative misses. JSON documents within the window still parse in full. Existing profile-wide approval checks are independent of these limits.
- Only completed, canonical, nonblank pairs with at most 1,000 characters per speaker qualify. A detached acknowledgment carries a short user source, so it is excluded even before a worker receipt exists. Credential-shaped evidence, pending proposals, excluded and superseded sources are withheld. Approved turns go through the existing approval selector. Retrieval uses the existing term normalization, two-hit historical match, exact requests and IDs, support-aware analytical ranking and English sentence encoder. On weak matches the disposable exchange cache is separate from the existing quote and finding caches. The 0.52 similarity floor, 0.10 separation and eight new candidate encodes plus a query per category remain unchanged.
- L1 gets up to two prior exchanges, a separately attributed public continuation when available and one earlier unverified analysis. A validated topical summary can supply L1 when no original exchange or analysis matches and its covered turns are eligible. L2 uses originals only. Host references preserve owner, ID and a URI binding the profile, session, incarnation and content digest. Models see quoted roles and historical labels. Current conversation, explicit support, approved quotes and output reserves retain priority. Exact repeated answers can suppress the rest of that exchange. A repeated question can reuse its supplied copy. Neither layer decides source permissions.
- The current user text, turn, revision, incarnation and profile still bind the host task. Local asynchronous spoken decisions alone can supply optional worker evidence. L2 shares the existing 1,000-character ceiling, four dialogue records across current and historical context, two approvals and one analytical finding. Native token fitting can drop optional groups. The worker revalidates after borrowing. The result binds the ordered subset actually fitted. Publication, restart recovery and delivery recheck historical dependencies. Only consumed, non-withdrawn, source-valid roots can admit descendants. Missing roots and cycles fail closed. Unqualified legacy analysis IDs resolve only within their own conversation.
- Scheduler leases, cancellation, strict generation, pin validation, target revision and atomic assistant continuation plus consumption marker remain in place. A historical analysis never creates a task or claims a delivery. No new backend, automatic retry, approval, inference step, model tuning or changes to conversation instructions.

## Storage and evidence integrity

No migration or transcript rewrite. The original finding ID and source list remain intact. Supplemental historical references reuse SourceAttribution.uri. New findings include an optional evidence_sha256 covering scope, receipt fields and locally referenced text. Scoped receipts require it. New manual redactions add an optional excluded_turn digest of the session, creation time and turn. The approval record loses its content, source and details. The additional digest prevents quoting that original exchange through the new search. Tests reopened a flat popup archive without the new checksum and exercised legacy memory and deletion paths.

These are consistency checks in a private local store, not signatures against an attacker who controls every file. Older redactions cannot identify their original transcript turn. Independently retained conversation may still be quoted as history. A pre-checksum receipt cannot establish its pristine output before the first bound read. Older strict binaries can reject new receipt or deletion fields. Use a matching reader and preserve the store when rolling back. No user stores were used for destructive checks.

## Fitted evidence and cost

[Baseline](step7s5f/baseline.jsonl) and [retained](step7s5f/retained.jsonl) used reopened synthetic profiles and production templates with actual GGUF vocabularies. The frozen 25 cases per layer comprise 18 development, six held-out and one local control. Required strings count independently, including the incorrect public statement in the conflict. The baseline could not form a cross-session ancestor. The retained fixture asserts the descendant exists before withdrawal. Only measurement instrumentation changed after freezing. No held-out tuning.

| Consumer | Development before → after | Held before → after | Local | Flagged negatives | Mean input dev / held before → after |
| --- | --- | --- | --- | --- | --- |
| Gemma | 4/23 → 23/23 | 0/6 → 6/6 | 1/1 | 0/8 | 969.39 / 793.00 → 1064.83 / 893.50 |
| Qwen | 4/23 → 23/23 | 0/6 → 6/6 | 1/1 | 0/8 | 221.17 / 201.33 → 297.28 / 285.83 |

Zero flagged unwanted or duplicate target strings across 25 cases per role. The negative controls include two unrelated requests and six authority/lifecycle cases. Unrelated Gemma inputs stayed 792 and 790 tokens, Qwen 200 and 198. The long-history case grew from 3,427 to 3,530 for Gemma and 204 to 301 for Qwen. Conflict inputs grew 934 → 1,211 and 296 → 504. All retained the ordinary 256-token output and the worker's private reserve.

[7S5B](step7s5f/context.jsonl) preserved 23/23 per layer with zero flagged unwanted or duplicated evidence, maxima 3,415 and 734. [7S5D](step7s5f/history.jsonl) preserved 11/11 development and 4/5 held per layer, all 15 hits attributed, no flagged distractors or duplicates. Crates still missed selection. Maxima 3,068 and 319. The 97-receipt unrelated search still needed 54 encodes per layer over six reads, with warm medians 27.682 and 26.197 ms here. D recorded 34.830 and 38.311 ms. Runs differ in machine state.

### Profile search measurements

Each cell reports L1 / L2. Times are milliseconds for selection through assembly or host worker selection, excluding native fitting and generation. Cold means the first read on a fresh store handle. The system encoder can already be initialized. Warm is the median of the following five reads while caches may still fill. Candidate counts were observed separately from timed reads.

| Query | Sessions including current | Pairs / findings | Cold | Warm | Encodes first + next five per role | Encode ms over six reads | Added prompt tokens |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| Exact project | 2 | 1 / 0 | 0.57 / 0.57 | 0.32 / 0.33 | 0 + 0 | 0 / 0 | 103 / 97 |
| Semantic drink | 2 | 1 / 0 | 51.52 / 7.26 | 3.55 / 3.62 | 2 + 5 | 23.01 / 22.08 | 99 / 93 |
| Older project | 12 | 41 / 40 | 31.81 / 30.86 | 29.33 / 30.23 | 9 + 37 | 117.51 / 119.05 | 103 / 97 |
| Older finding | 12 | 40 / 41 | 28.18 / 52.70 | 27.18 / 36.60 | 9 + 37 | 103.77 / 149.67 | 155 / 117 |
| Bicycle | 12 | 41 / 40 | 48.99 / 50.68 | 49.54 / 49.95 | 18 + 75 | 217.63 / 218.38 | 0 / 0 |
| Rainbow | 12 | 41 / 40 | 51.93 / 78.37 | 50.05 / 70.05 | 18 + 75 | 217.94 / 315.86 | 0 / 0 |

Median first reads across all 25 cases rose 0.660 → 0.699 ms and 0.629 → 0.762 ms. Median warm reads rose 0.281 → 0.424 and 0.292 → 0.534 ms. Across 150 timed reads per role, zero → 292 encodes took 699.67 and 844.50 ms. The large negative cases cost about 50–70 ms warm versus under 0.4 ms before. This is real added work under the lock. The sample does not establish tail latency on large real profiles. Carry it to 7S8.

## Native behavior

Apple M3 Pro, 18 GiB, Metal, llama-cpp-python 0.3.38. Gemma 4 E4B QAT UD-Q4_K_XL, 4,096 context, thinking off, 256/64/384 allowances. Combined identity and conversation text verified at 499 tokens. Qwen3.5-9B Q4_K_M, 2,048 context, 1,024 private, 256 final, 72/120 seconds. Seeds 320 and 84121. Automatic async, independent ownership and lazy load enabled. Only the test processes disabled default concurrency. Guards remained active. No simultaneous model residency.

1. **Session A.** Approved a $65 limit and at least nine seats. Elm had eight seats for $40, Ash ten for $60. Only the initial delegation was controlled. The initial input and acknowledgment used 1,114 and 641 tokens. Qwen took 392 input, 1,023 private and 51 final positions in 55.087 seconds. Gemma received 1,334 and delivered “Ash qualifies. Remaining budget: $5.” Closed and reopened at revision 4 with one continuation.
2. **Session B.** “Which room did we settle on for the Juniper workshop, and how much was left?” At 1,204 input tokens Gemma replied directly, “Ash qualified. The budget was $65, and since Ash costs $60 for 10 seats, there would be $5 left over.” No worker load.
3. **Changed request.** “Please delegate a new comparison of the Juniper workshop rooms in the background. There is now a mandatory $7 fee per room. Using the approved budget and seat requirement, which room qualifies now? Give the totals and margins briefly.” Gemma delegated freely at 1,320 and acknowledged at 652. Qwen received the exact task, original offers, approval and prior analysis in 575 tokens. It rejected both, explaining Ash cost $67 and exceeded the budget by $2. At 1,336 tokens Gemma delivered “Neither room qualifies with the new fee. Elm can't fit everyone, and Ash is $2 over budget at $67 total for 10 seats.” Both omitted Elm's $47 total and $18 spare. B reached revision 2, version 3. One continuation in each session, zero pending at restart, A transcript and archive unchanged. A third conversation retrieved the derived result.
4. **Separate conflict fixture.** The public 7S5E answer claimed Ash qualified at $74. The stored worker conclusion correctly rejected both. Both sources, original offers and approval reached Gemma. At 1,211 tokens she identified a calculation mix-up, gave $47 and $67, rejected both and attributed the $2 overage to earlier analysis. No rewrite, invalidation, promotion or redelivery. This one success leaves the earlier failure open.
5. **Separate project probes.** Gemma identified violet envelopes for paraphrased Kestrel mailers at 901 tokens, but surfaced the internal conversation_reference label. At 969 she accepted green and said “I'll update the record to reflect that change.” The approval store still contained only Juniper at revision one. No automatic editing occurred.

The final duplicate, source-check and fallback refinements were verified with tests and vocabulary replay. Reconstructing synthetic pre-turn state matched all five L1 counts and the 575-token L2 input with the identical ordered source list. No second weighted journey or repeated optimization against Juniper. Counts alone do not establish byte-identical renders.

## Independent verdicts

| Area | Verdict | Evidence or boundary |
| --- | --- | --- |
| Conversation retrieval | PASS | Exact, paraphrase, older project and pressure hits in both consumers. |
| Approved memory | PASS | Existing profile selector, reload, exclusion, supersession and deletion cases. |
| Analytical retrieval | PASS within scope | All F targets. Prior D crate miss remains. |
| Historical attribution | PASS | Separate user, assistant, summary and unverified worker sources. |
| Current task authority | PASS | Exact B task and ordered fitted inputs. Unrelated active work remains session-bound. |
| Profile isolation | PASS | Foreign profile with colliding session IDs, wrong handles and publication denied. |
| Incarnation protection | PASS | Old handles, changed creation time and same-ID recreation rejected. |
| Deletion and invalidation | PASS | Missing and modified sources, malformed documents, revoked approvals and withdrawals withheld. |
| Cross-session dependencies | PASS | A → B → C and local descendants lose invalid roots, including pending recovery. |
| L1 historical recall | PASS WITH LIMITATIONS | Two correct direct recalls, one presentation leak. |
| L2 analytical continuity | PASS WITH LIMITATIONS | Correct decision, incomplete Elm breakdown. |
| Current corrections | PASS WITH LIMITATIONS | Accepted new constraints, unsupported assertion of future editing. |
| Context efficiency | PASS | No unrelated prompt growth or observed overflow, unchanged reserves. |
| Retrieval scalability | PASS WITH LIMITATIONS | Bounded discovery, large misses still expensive. |
| Native integration | PASS | Protected sequential handoff, unforced recall and changed delegation. |
| Delivery lifecycle | PASS | Exactly two distinct consumed results and no reactivation. |
| Restart continuity | PASS | A reopened before B and both verified again after shutdown. |
| Production regressions | PASS on maintained suites | Historical frontend and export coverage remain open. |
| Implementation simplicity | PASS | Existing store, validator, ranking, encoding and fitting paths. No additional service or mandatory inference. |

## Change and verification record

Production totals **+374/−92, net +282**. File names relative to app/ai.

| Files | Added / removed |
| --- | --- |
| background/native.py | 12 / 1 |
| context_contracts.py | 16 / 1 |
| continuity/context.py | 49 / 11 |
| continuity/json_store.py | 27 / 5 |
| continuity/memory.py | 19 / 4 |
| continuity/memory_contracts.py | 1 / 0 |
| continuity/retrieval.py | 17 / 1 |
| continuity/task_findings.py | 159 / 40 |
| contracts.py | 20 / 7 |
| conversation/context.py | 29 / 8 |
| detached.py | 6 / 4 |
| host.py | 19 / 10 |

Replaced the session-only finding traversal and removed duplicate session filename decoding. Tests +234/−3 in test_step7s5f.py, test_step7s5d.py and test_automatic_finding_delivery.py. The two former session-only assertions now check the exact eligible task and deny recovery of unrelated work. Evaluation +324/−3 in scripts/evaluate_step7s5d.py, evaluate_step7s5f.py and native_step7s5f.py. The D helper supports a separately attributed public continuation. No restored fixtures. The four JSONL files contain 184 synthetic rows.

Focused checks passed 364 and 130 subtests. Maintained workspace passed 946 → 968 Python and 464 subtests, frontend 15 → 15. Clean source export passed 207 → 229 and 215 subtests. One local vocabulary test skipped only there. Untracked suites and pre-existing native adapter, server and UI edits are outside the checkpoint. No fresh historical POPUP_ROLE fixture run, popup requalification, full E study or concurrent inference trial.

Run from the repository root with the local model files free, host memory counters and loopback available. Use new disposable roots. Wait for each native process to exit. The baseline used the frozen driver with production at fcb728f0 and the existing workspace edits.

```sh
.venv/bin/python -m scripts.evaluate_step7s5f
.venv/bin/python -m scripts.evaluate_step7s5b
.venv/bin/python -m scripts.evaluate_step7s5d
journey=$(mktemp -d)
.venv/bin/python -u -m scripts.native_step7s5f first "$journey"
.venv/bin/python -u -m scripts.native_step7s5f second "$journey"
.venv/bin/python -u -m scripts.native_step7s5f judgment "$(mktemp -d)"
.venv/bin/python -m pytest -q tests
node --test tests/*.cjs
```

**Stop at 7S5F.** Start 7S5G by reviewing every register entry. Prioritize engineering and authorization defects, then integrated routing, retrieval misses, fidelity to correct worker conclusions, complete answers, conflicting evidence and representative uninterrupted native journeys. Preserve the roadmap through 7S6 simplification, 7S7 conversation, 7S8 memory and heterogeneous inference, Phase 8, 7C and 9.
