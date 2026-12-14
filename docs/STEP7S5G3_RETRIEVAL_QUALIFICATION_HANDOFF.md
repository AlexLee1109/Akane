# Akane 7S5G.3 · Contextual and analytical retrieval

December 13, 2026 · **PASS WITH LIMITATIONS** · Stop here before G.4.

| Assessment | Verdict | Evidence |
| --- | --- | --- |
| Engineering | Pass within the tested bounds | Fresh fitted spans, L1 19/19 and L2 18/19 on development, 8/8 each held. Two restart deliveries recovered all four decisive details each. |
| Security and authorization | Pass on tested paths | Read-only scope, ordered fitted references, dependency checks and single consumption survived negative and restart tests. The mixed original stays unavailable to the worker. |
| Integration and regression | Pass | B and F preserved, D improved. The existing local-context regression caught and prevented a broader historical replay. |
| Retrieval intelligence | Pass with limitations | Real macOS similarity improved crate recall. Studio still abstains on one phrasing. Weighted interpretation remains unmeasured in G.3. |

The most useful change for G.4 is the ability to inspect the same decisive evidence at worker input and final delivery. Correct evidence still permits a wrong answer. Keep J04 open.

## Start and evidence boundary

Started on main at `1d053b9b93f9f49d2e637dfa4148a96858c9a358`, ten commits ahead, index empty. Nine unstaged edits in `app/ai/conversation/native.py`, companion next_adapter/server, UI assets/popup and static app.js, index.html, runtime-settings.js and styles.css. 6,331 untracked paths. Original unstaged diff SHA-1 `d86001b745f11e72ed2bc017ac50960426892acf`. Used isolated profiles and clean code exports. No private data or runtime preference changes.

Reviewed B, B.1 and transcripts, C, D, E, F, G.1, G.2 and its progress, and [the register](STEP7S5_ISSUES.md). No later weighted follow-up found. [G.2](STEP7S5G2_ROUTING_QUALIFICATION_HANDOFF.md) remains five releases, two actual worker generations, zero validated findings, zero analytical deliveries and one immediate foreground restoration failure. Four pressure events recorded, one cancellation cause unknown. The restoration failure deserves independent recovery verification. H01 and T05 remain outstanding.

All new input measurements used real GGUF vocabularies and production templates sequentially on the 18 GiB M3 Pro. Gemma 4 E4B QAT UD-Q4_K_XL uses 4,096 context, thinking off, 256 ordinary, 64 acknowledgment and 384 synthesis tokens. Preserved 499 instruction and 136 routing tokens. Qwen3.5-9B Q4_K_M uses 2,048, thinking on, 1,024 private and 256 final, 72/120 s deadlines. No changes to llama-cpp-python 0.3.38, Metal, lazy independent ownership, cancellation, admission, sampling, automatic default or disable override. No simultaneous loading. No weighted attempts here. Source-bound fixtures answer the input question without another pressure-sensitive job. They cannot establish inference quality, memory headroom or uninterrupted delivery.

## Ownership and traces

1. **Discovery and eligibility (A/B).** JSONContinuityStore owns the profile directory and locked reads. ContextAssembler joins current state, active approvals, exclusions, transcript and validated segments. In `dialogue` the current original supplies the quantity. In `compact` L1 can see a fallible segment and L2 uses the underlying canonical pair. A validated sibling summary is a last L1 fallback after missing dialogue and analysis. It cannot become worker testimony.
2. **Retention and ranking (C/D).** task_findings.historical_evidence reads bounded sibling documents, associates canonical pairs with incarnation and content, validates delivered receipts and closes dependencies. Withdrawal in `withdraw` removes a candidate before ranking. A missing root disqualifies a descendant. retrieval.prior_exchanges prefers exact or ID, then up to two term-ranked exchanges with recency ties, then semantic recall. `older` beats 36 distractors. relevant_analysis ranks original task, finding and linked support terms with frequency weighting, permits a local adjacent continuation and falls back to semantic recall. Only one analysis fits.
3. **Selection and fitting (E/F).** L3Projection groups earlier messages. conversation/context.py fits Gemma against actual template cost. ConversationHost._reasoning_context spends at most 1,000 characters on attributed optional originals, approvals, history and analysis. The worker fitter can omit candidates in authorized order. The originally fitted private reserve takes priority over optional evidence. `assumptions` selects annual over weekly. `conflict` joins prior analysis to a new request without turning it into authority.
4. **Presentation and interpretation (G/H).** ReasoningContext owns compact worker fields. detached validates required sources and ordered optional references. task_findings validates the receipt through publication, recovery and the locked write. compact_background presents the used evidence on delivery. The transcript owns public speech separately. Only a new authorized user request can start work. H requires weighted behavior and separate scoring.

## Frozen measurements

[Manifest and driver](../scripts/evaluate_step7s5g3.py) reuse the B/D/F seeds, store, selectors and fitters. The 22 DEV and ten HELD tuples specify query, source, required and prohibited strings. Four old controls run only alongside dev and are excluded from fresh counts. Empty requirements mean withhold or abstain. Each positive span should survive once, with current text intact, original speaker on history, only active quotes approved and earlier analysis unverified. Attribution checks use source objects, historical URI, owner, prompt labels and targeted lifecycle tests. These are literal checks with synthetic data, not human judgments of paraphrased answers.

[Baseline](step7s5g3/dev-base.jsonl) and [selected candidate](step7s5g3/dev-ret.jsonl) precede the [first held run](step7s5g3/held.jsonl). No held tuning. A later maintained regression required restoring the local reply boundary. Replayed frozen inputs only to verify equivalence after that correction. See [checkpoints](STEP7S5G3_PROGRESS.md).

| Fresh metric, by required span unless indicated | Dev base L1 | Dev base L2 | Dev final L1 | Dev final L2 | Held L1 | Held L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A discovered | 19/19 | 19/19 | 19/19 | 19/19 | 8/8 | 8/8 |
| B eligible under publication rules | 19/19 | 18/19 | 19/19 | 18/19 | 8/8 | 8/8 |
| C retained among eligible | 19/19 | 18/18 | 19/19 | 18/18 | 8/8 | 8/8 |
| E selected before consumer fit | 19/19 | 18/19 | 19/19 | 18/19 | 8/8 | 8/8 |
| F fitted | 18/19 | 18/19 | 19/19 | 18/19 | 8/8 | 8/8 |
| Same session fitted | 5/5 | 5/5 | 5/5 | 4/5 | 1/1 | 1/1 |
| Cross session fitted, including quotes | 13/14 | 13/14 | 14/14 | 14/14 | 7/7 | 7/7 |
| Approved quotes | 3/3 | 3/3 | 3/3 | 3/3 | 1/1 | 1/1 |
| Analytical conclusions | 4/4 | 4/4 | 4/4 | 4/4 | 1/1 | 1/1 |
| Exact or lexical sibling dialogue and analysis | 10/11 | 10/11 | 11/11 | 11/11 | 5/5 | 5/5 |
| Semantic positives | 2/2 | 2/2 | 2/2 | 2/2 | 1/1 | 1/1 |
| Explicit current correction | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| Invalid sources withheld | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| Ambiguity abstained | 1/1 | 1/1 | 1/1 | 1/1 | — | — |
| Negative cases with unwanted evidence | 0/6 | 0/6 | 0/6 | 0/6 | 0/3 | 0/3 |
| Cases with flagged duplicates or unwanted text | 0/22 | 0/22 | 0/22 | 0/22 | 0/10 | 0/10 |
| Exact request and reserved fit | 22/22 | 22/22 | 22/22 | 22/22 | 10/10 | 10/10 |

A–C are fixture accounting from source construction, candidate counts, projection and publication tests. E is the selected material observed by the driver. Baseline L2 wrongly included one unpublishable original while dropping a separate valid detail. L1 measures projection before history deduplication. The lexical row covers the nine sibling dialogue and four analytical spans less the two semantic matches on dev, including the local analysis. Held covers five sibling dialogue and one analytical span less one semantic match. These overlapping rows should not be summed. All four dev and one held fitted analyses per consumer carried the unverified marker. All seven dev and four held positive sibling-dialogue cases per consumer used scoped historical references. The worker's one remaining miss is counted against the full target.

## Q01 · Replacements, corrections and pressure

`replace` and held `changed` show only the active quote. A full-turn match to a superseded approval excludes that local turn and overlapping segments. In `mixed` only the paint was replaced. Gemma still sees the original lilac statement once as historical dialogue beside the independent cabin code Z43. Only umber is authoritative as a current approval. Previously Qwen took that whole mixed source, after which archive_finding rejected publication with ContinuityConflict. This was an eligibility mismatch at B. The assembler now communicates superseded turn IDs so that the worker cannot borrow that indivisible source. Publication and recovery succeed with the current quote. It costs one independent detail and 39 fewer input tokens. A partial source would need defensible binding before increasing recall.

A separate E failure put a 988-character exchange before a 34-character approved constraint. Spend the existing budget on selected approvals first, preserving the explicit attachment and source uniqueness. This can displace optional dialogue. `pressure` still fits its older detail, and the Alpine test retains the limit. Current Cove 29 and Daisy Friday remain in the respective requests alongside attributed earlier 20 and Sunday. No automatic resolution for unlinked contradictions. The controlled unavailable encoder kept Rose lexical recall and withheld the weak automobile reference in both roles. The case named `offline-unrelated` is an analysis case with the encoder **enabled**.

## Q02 · Why one paraphrase still misses

The D archive binds “Calculate the full packs from four crates.” to “Nine full packs with no remainder.” The E control binds “Compare the studio rates of $38 and $18. How much cheaper is the second?” to the erroneous $22 saving. Each has one delivered, validated local origin, original model and user references, no extra support hit, no alternate candidate or adjacent carry. No eligibility, cache or fit failure. The singleton has no separation test. Both consumers agree.

| Request | Normalized terms and hits | Baseline → retained | Outcome |
| --- | --- | --- | --- |
| How many complete packages did the crates yield? | complete, crate, did, many, package, yield. Only crate | 0.50271 → 0.59410 | D miss → selected, fitted, attributed. Input 855 → 961 and 268 → 285 |
| Old-error, asking if the studio savings conclusion was right | above, conclusion, figure, right, saving, studio. Only studio, because saves becomes save | 0.41497 unchanged | D abstention, $22 absent. User may need to name the rates |
| Old-rates, specifying both figures | 18, 38, conclude, did, rate, reply, right, studio. Hits 18, 38, rate, studio | lexical, diagnostic cosine 0.65562 | $22 retrieved as historical, no runtime encoding. Whether it is challenged belongs to B02 |

Use question punctuation only for derived analysis vectors of period-ended tasks. Thus the crate vector ends in “crates?” while studio already ends in “second?”. Strings used for identity, lexical terms, storage, display and authority are unchanged. Appending finding text yielded 0.46908 crates, 0.31858 studio and 0.46376 rail. Stripping punctuation gave 0.54414 crates but lost reading at 0.41748. Rejected both. The retained form preserved D reading at 0.53432 and improved fresh rail 0.54798 → 0.63870. The basket negative rose 0.26003 → 0.36316 and still abstained. Fresh study 0.68746 and held library 0.82132 selected. Held sailboat 0.46770 abstained. Two drink candidates at 0.54912 and 0.51606 differ by only 0.03306, so both roles abstained.

macOS NLEmbedding English revision 1, 512 dimensions. Preserve 0.52 floor, 0.10 margin, 512-character inputs, 64 cached records and eight new candidate encodes plus query per category per search. Derived vectors belong to the open profile. Unscored candidates can remain pending. Three singleton reads cost four encodes. No threshold relaxation, extra inference or matching against case names. Small samples leave generalization uncertain.

## Q03 · Candidate window and repeated answers

**A.** Previously 32 raw directory entries included unrelated names and current. Now inspect up to 128 names with cancellation, filter canonical non-current regular JSON up to 2 MiB without following links, sort UUIDs and attempt at most 32 loads. Unreadable candidates may spend a slot. This policy is deterministic if the names fit the scan. UUID order carries no relevance or recency guarantee. Parsing or sorting the whole directory would remove the fixed bound under the profile lock.

[Before](step7s5g3/coverage-before.jsonl) and [candidate](step7s5g3/coverage-candidate.jsonl) used UUID integers 1 through N, active 100, target 1, one completed pair per sibling, unrelated x-prefixed files. Reverse both creation order and the controlled sorted scandir stream. Measure six locked _other_sessions calls, first cold, median of five warm in ms. This isolates discovery from ranking. The tracked order test also exercises the selector.

| Siblings + clutter + active | Examined before → after | Loaded forward/reverse before → after | Target present before → after | Warm forward/reverse before → after |
| --- | --- | --- | --- | --- |
| 8 + 0 + 1 | 9 → 9 | 8/8 → 8/8 | 2/2 → 2/2 | 0.275/0.277 → 0.276/0.277 |
| 32 + 40 + 1 | 32 → 73 | 32/0 → 32/32 | 1/2 → 2/2 | 1.186/0.003 → 1.081/1.351 |
| 45 + 0 + 1 | 32 → 46 | 32/31 → 32/32 | 1/2 → 2/2 | 1.096/1.068 → 1.103/1.106 |
| 32 + 130 + 1 | 32 → 128 | 32/0 → 32/0 | 1/2 → 1/2 | 1.118/0.003 → 1.098/0.008 |

At 46 entries both orders choose 1–32 instead of 1–32 versus 15–45. The 73-entry reverse cost reflects reading 32 newly discoverable documents. At 163 the target can still be invisible. Cold times for the 73-entry orders went from 1.439/0.013 to 1.302/1.501 ms. No general archive guarantee.

**C.** The last 64 pair positions per document undergo eligibility checks. At most 64 eligible exchanges globally precede sibling projection. Up to 64 delivered origins globally precede validation. An older match or necessary ancestor can fall outside. The child in the root/child/target test is available initially and denied when 63 more origins push the root beyond 64. Correct conservative rejection. The 37-pair older and distant fixtures each yielded one selected target. The 37-pair unrelated case yielded zero. F exercised 41 pairs and 40 findings, D 97 receipts. Whole-document reads, bounded cache filling and indexing tradeoffs remain H03 for 7S8.

**E/F.** Repeated acknowledgments used to suppress the older Saturday fact in L2 selection and L1 fitting. Deduplicate individual records within history. In `repeat` and held `partners` each role retains 2/2 distinct facts with one shared answer. The extra dev fact costs 13 tokens per role. A first broader change imported an extra sibling statement when the same assistant reply was already local. The maintained lazy-duplex gallery test failed. Restore that existing boundary by distinguishing initially supplied text from later historical text. This can still suppress a sibling detail across the local boundary. No assertion changed. Original question replay, identical analysis/public wording, overlapping segment and original, and distinct annual versus weekly assumptions remain separately covered. No semantic deduplication.

## Q04 · Worker evidence and delivery

The Juniper conflict control fitted 5/5 items in each role. The task includes the $7 fee. The approved $65 budget and nine-seat minimum are distinct from the user offers. The archived L2 finding rejects Elm at $47 with eight seats and Ash at $67, $2 over. The separate public assistant reply calls Ash qualified at $74. Both historical statements retain their roles. No transcript rewrite, approval or truth judgment follows from a match.

In [the two delivery tests](../tests/test_step7s5g3.py) a controlled decision selects u0 after real L1 fitting. Production authorization constructs the job. The test supplies its detached binding and commits the synthetic acknowledgment. Source revalidation precedes Qwen fitting. The test constructs a conclusion that omits the underlying facts, binds the required sources plus the ordered fitted subset, validates and archives it. A later user correction sets the permit at $8. After reopening, the host recovers, pins and assembles an actual continuation, streams a synthetic reply and writes under the delivery lock. A second reopen observes one durable continuation and no pending claim.

| Variant | Initial Gemma | Qwen | Optional references | Gemma delivery before → after | Decisive spans before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Older local $4 permit plus ten intervening notes | 1,386 | 493 | 6 | 1,286 → 1,535 | 0/4 → 4/4 |
| No older local pair | 1,361 | 500 | 5 | 1,272 → 1,523 | 0/4 → 4/4 |

The four checks cover the permit or public reply, approved requirements, earlier offers and archived finding. The worker's four-dialogue-record ceiling leaves the conflicting public reply out of the first worker input. It remains in the initial L1 prompt. The later $8 change arrived after worker execution, fitted in both continuations along with exact task and conclusion. Both preserve 384 tokens. Counts vary slightly with generated IDs. The current recent window cannot guarantee arbitrarily distant post-task corrections.

The earliest loss was F. compact_background previously projected the supplied task and conclusion without absent optional evidence. Recovery also lacked typed optional content. Now use the finding's fitted source suffix, exclude already visible local originals and never reinsert dropped candidates. Modern receipts with evidence digest and memory IDs rebuild the typed subset from already validated local originals, active approval records, scoped earlier dialogue and analysis. Legacy receipts without that binding get no guessed replay. The same serializer renders Qwen's input and the recovered evidence. No extra archive, inference, approval or private reasoning. G.1 protects used dialogue during trimming. Keep the existing 1,024-token attachment check and total context exception for irreducible excess. A required oversize delivery can still be blocked.

Over 11 read-only calls per synthetic reopen, first / median of ten subsequent calls in ms, recovery with local evidence went 1.204/1.028 → 1.239/1.068 and without 1.120/0.985 → 1.200/1.032. Delivery compact_background went 0.022/0.010 → 0.050/0.026 and 0.019/0.010 → 0.041/0.024. Timed the host's recover_findings and interaction's formatter separately before consumption. Rerun delivery sizes were 1,295 → 1,537 and 1,272 → 1,528. These timings exclude inference.

### Retry and authority

Controlled Gemma receipt inputs below exercise availability. Each includes the exact new request. G.2 decisions remain the weighted routing evidence. No change to R02 or the routing guide.

| Receipt scenario | Tokens | What can support a new decision |
| --- | ---: | --- |
| Restated failure | 884 | Current text includes $15 and $21, failed label also visible |
| Brief single retry | 870 | One identifiable failed goal contains both prices |
| Two candidates | 889 | Both failed and cancelled labels visible, no unique target. Clarification remains appropriate |
| Distant failure | 1,020 | 96-character label lacks the $191 suffix. No complete constraints |
| Withdrawn | 816 | No valid conclusion or reopened work |
| Consumed | 920 | $6 historical conclusion available, no pending task |

Unfinished origins are suppressed. A label is a clue for L1 and does not automatically supply worker constraints. The new request alone can authorize execution. Explicit retries, pending repeat guards, consumed recall, withdrawal and cancellation use the maintained automatic delivery tests. No claim about free model clarification.

F, late_delivery and automatic_finding_delivery verify foreign profiles, replaced incarnations, content changes, malformed or unbound receipts, revoked and superseded approvals, pending dependencies, scoped source order, pre-publication and pre-commit invalidation, missing ancestors, cycles, cancellation, restart and durable consumption. F invalid controls deleted, replaced, withdrawn, foreign, pending and ancestor withheld 6/6 per role. History reads never recover sibling jobs or change approval state. Neither a matching identifier nor a previous claim permits writing after revocation.

## Reference regressions and cost

Replayed [B](../scripts/evaluate_step7s5b.py), [D](../scripts/evaluate_step7s5d.py) and [F](../scripts/evaluate_step7s5f.py) on frozen and final clean exports. Compared [context](step7s5f/context.jsonl), [history](step7s5f/history.jsonl) and [retained](step7s5f/retained.jsonl) from F and G.1. Baseline reproduced G.2, seven fewer L1 tokens on each row versus G.1. Final differed from frozen only on the two crate rows outside timing. Zero unwanted or duplicate flags per role across B 0/23, D 0/19 and F 0/25 cases.

| Reference | L1 dev, held before → final | L2 dev, held before → final | Peak L1 / L2, unchanged |
| --- | --- | --- | --- |
| B | 13/13, 10/10 → same | 13/13, 10/10 → same | 3,408 / 734 |
| D | 11/11, 4/5 → 11/11, 5/5 | 11/11, 4/5 → 11/11, 5/5 | 3,061 / 319 |
| F | 23/23, 6/6 → same | 23/23, 6/6 → same | 3,523 / 504 |

F has a separate local 1/1 control per role. D selection, actual fit and attribution each went 15/16 → 16/16 per role. Fresh peaks dev 3,523 / 325 and held 941 / 318. No unrelated prompt growth. All final 52 development/control and 20 held records match the initial selected candidate outside timing, including scores, encoding counts, source counts and token lengths.

Timings in ms, per-role median of case cold / warm values. Fresh uses first read and median of two subsequent reads. Reference uses first and median of five. Encode counts and durations are totals for each split across all reads. B lacks encode instrumentation. Lock column is the median across cases of summed measured lock intervals divided by three reads, excluding acquisition wait.

| Suite | L1 cold/warm before → final | L2 cold/warm before → final | Final encodes and time L1, L2 | Final lock L1 / L2 |
| --- | --- | --- | --- | --- |
| B | 1.023/0.596 → 0.628/0.389 | 1.012/0.616 → 0.624/0.423 | — | — |
| D | 1.223/0.679 → 0.736/0.419 | 1.136/0.699 → 0.718/0.502 | 89 in 218.436, 89 in 216.023 | — |
| F | 1.030/0.628 → 0.693/0.403 | 0.968/0.622 → 0.646/0.428 | 292 in 703.025, 292 in 700.120 | — |
| Fresh dev | 0.961/0.613 → 0.616/0.388 | 0.905/0.645 → 0.639/0.411 | 44 in 108.147, 44 in 107.568 | 0.392 / 0.410 |
| Fresh held | 0.619/0.420 | 0.634/0.386 | 8 in 21.481, 8 in 20.571 | 0.400 / 0.379 |

No increase in measured encode counts versus baseline. The final machine run was generally faster, so do not infer a speedup. D's large miss still needed 54 encodes per consumer, warm 36.015/37.078 → 24.981/25.670. F unrelated still needed 93, warm 69.698/68.332 → 50.558/50.436, consistent with earlier roughly 50–70 ms observations. Fresh unrelated 37 pairs cost 27 each, cold 24.926/23.937 and warm 22.764/23.198, unchanged 783/198 tokens. Longest final dev lock intervals 24.620/23.577 ms. First retained dev warm unrelated was 35.451/35.424. Lock duration and unseen candidates remain 7S8 concerns.

### Additional boundary probes

On the clean final export, use a sibling Amber lane project statement with a 37-credit cost and a nonidentical segment giving the same amount. After two filler pairs, query the project cost via F select and both native fitters. The canonical original wins over the sibling summary, one occurrence in 881/290 tokens. Publish the same cost verbatim as both the model finding and public continuation in a separate profile. One unverified analysis remains in 907/285 tokens. For the position boundary, append 63 parcel pairs to the original sibling or to a separate newer sibling. Each role still selects the original in both cases. With a 64th parcel pair, the original disappears in both cases, 786/201 tokens and zero occurrences. These four supplemental synthetic probes per role are separate from the frozen splits.

## Change and verification ledger

| Production file under app/ai | Added / removed | Responsibility |
| --- | ---: | --- |
| background/native.py | 2 / 18 | Replace inline worker serialization |
| context_contracts.py | 6 / 5 | Historical message deduplication |
| continuity/context.py | 4 / 1 | Expose replaced source turns |
| continuity/json_store.py | 16 / 5 | Bound directory selection and adjust derived task vectors |
| continuity/task_findings.py | 24 / 11 | Reuse validated source lookup for recovery |
| contracts.py | 28 / 0 | Shared memory conversion and compact fields |
| conversation/context.py | 13 / 1 | Include missing used evidence at delivery |
| host.py | 18 / 20 | Replace late quote allocation and reject superseded worker turns |

Production **+111/−61**, net +50. Removed duplicate worker field construction, the previous dialogue-first allocation and raw-order file loading. No new production modules or dependencies. Separate [tests](../tests/test_step7s5g3.py) +255 lines, nine collected cases. [Driver](../scripts/evaluate_step7s5g3.py) +242 lines. Five synthetic JSONL artifacts, progress, handoff and issue register. No changes to earlier assertions, unrelated user edits, models, storage formats or the workspace-only test inventory.

| Test surface | Before | Final |
| --- | --- | --- |
| Focused Python, 19 files | First candidate 418 passed, 1 failure, 273 subtests | 419 passed, 273 subtests |
| Maintained workspace | 981 passed, 464 subtests | 990 passed, 464 subtests |
| Clean tracked export, no models | 240 passed, 215 subtests, 3 skips | 246 passed, 215 subtests, 6 skips |
| Clean with local models linked | 243 passed, 215 subtests | 252 passed, 215 subtests |
| Node workspace and clean | 16/16 each | 16/16 each |

Skips were two Gemma pressure cases, one Qwen structured case, two dual-vocabulary synthesis cases and one Gemma retry case. All passed with vocabularies. No weighted qualification follows from the linked run. See [reproduction commands](STEP7S5G3_PROGRESS.md#reproduction-from-repository-root). Focused files cover G.3, B/C/D/F, late and automatic delivery, async delegation, native and lazy ownership, independent runtime, marker leakage, autodelegation, Gemma, config, decisions, scheduler, cancellation and context integration.

## Independent verdicts

D denotes deterministic tests, S the actual sentence encoder and V native vocabulary fitting. No new weighted model verdict.

| Area | Verdict | Basis |
| --- | --- | --- |
| Current contextual selection | Pass | D/V local dialogue, compacted original and long input |
| Approved retrieval | Pass | D/V active replacements and Alpine priority |
| Historical conversation | Pass with limitations | D/V sibling, summary fallback and local overlap boundary |
| Historical analysis | Pass with limitations | D/S/V D 16/16, studio still misses |
| Cross-session retrieval | Pass within bounds | D/V F 29/29 per consumer |
| Paraphrases | Pass with limitations | S/V fresh 2/2 dev and 1/1 held each, old-error abstains |
| Ambiguity | Pass on control | S/V margin preserved, 1/1 each |
| Current corrections | Pass within window | V both fresh cases and two deliveries |
| Stale and superseded evidence | Pass with limitations | D/V old dialogue can coexist with current quote |
| Candidate ordering | Pass within scan | D same subset through 128 names by construction, exercised through 73 |
| Bounded historical coverage | Limited | D/V 65th pair, out-of-window root and 163 names |
| Duplicate suppression | Pass | D/V reference flags zero, identical conclusion once |
| Distinct user information | Pass with limitations | D/V repeated replies fixed within history, mixed source unavailable to L2 |
| Worker inputs in synthesis | Pass for modern tested receipts | D/V 8/8 decisive spans, two restarts per case |
| Retry context | Limited | D/V six inputs, multiple goals or truncated constraints can require clarification |
| Historical attribution | Pass | D/V Juniper 5/5 each with independent owners |
| Profile isolation | Pass | D foreign profile and handle denials |
| Session incarnation | Pass | D replaced session and pending claim checks |
| Deletion and invalidation | Pass | D/V no invalid source accepted in exercised cases |
| Analytical ancestry | Pass | D missing, cyclic, tampered and evicted dependencies denied |
| Context efficiency | Pass | V reference peaks unchanged, growth tied to evidence |
| Retrieval performance | Pass with limitations | D/S bounded work, slow unrelated searches under lock |
| B, D and F qualification | Pass | D/S/V 134 rows, only two substantive improvements |
| Weighted native recall | Unverified | No G.3 sampling |
| Maintained regressions | Pass | Workspace, export and frontend checks above |
| Implementation simplicity | Pass | Single shared evidence projection, existing validation and budgets |
| Readiness for G.4 | Ready | Inputs separately observable, H01 and T05 remain open for native gates |

## Continuation

[Q01–Q04](STEP7S5_ISSUES.md#g3-retrieval-follow-up) are mitigated. Begin **G.4 only on a new instruction**, with J01–J06. Start with the Juniper J04 fidelity case. Capture direct Gemma answer, actual worker arithmetic and constraints, the fitted continuation evidence and final answer independently. Check missing information, requested details and completion. Classify wrong interpretation only after demonstrating the needed evidence fitted. Do not repeat retrieval tuning. G.5 owns B02 and historical interpretation. G.6 requires guarded uninterrupted weighted journeys, restart, foreground restoration and final issue disposition. Preserve H03 and archive scaling for 7S8.
