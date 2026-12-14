# Akane 7S5G.4 · Analytical fidelity and critical judgment

December 13, 2026 · **ISSUES**. A correct worker rejection can still become a recommendation to exceed a hard limit. The highest priority issue remains [J04](STEP7S5_ISSUES.md). This qualification concerns the current text-only system.

## Scope and evidence

Started on main at `f2ebe66edda5439f55cced70d11b209e1227b53f`, eleven ahead. Empty index, 6,331 untracked paths and nine user-edited files. Excluded conversation/native.py, companion next_adapter/server, UI assets/popup, static app.js, index.html, runtime-settings.js and styles.css. Native experiments used a clean export with a local model link and isolated JSON stores. No personal data or saved preference changes.

Prior evidence from [C](STEP7S5C_ANALYTICAL_REASONING_HANDOFF.md), [D](STEP7S5D_ANALYTICAL_MEMORY_HANDOFF.md), [E](STEP7S5E_CRITICAL_EVALUATION_HANDOFF.md), [F](STEP7S5F_CROSS_SESSION_HANDOFF.md), [G.1](STEP7S5G1_ENGINEERING_CLOSURE_HANDOFF.md), [G.2](STEP7S5G2_ROUTING_QUALIFICATION_HANDOFF.md) and [G.3](STEP7S5G3_RETRIEVAL_QUALIFICATION_HANDOFF.md) remains relevant. E’s genuine 1,559-token delivery changed Ash from $67 and rejected to $74 and qualified. F preserved the rejection but omitted Elm’s price and margin. G.3 restored 8/8 source spans in controlled restarts. G.2 still records five released tasks, two worker generations, no valid result or delivery and one failed immediate restoration. No superseding run was found at entry.

### Paths and verification methods

1. **Plain Gemma.** InteractionModel.stream with a plain request, production assembler, template and original words. The tasks can contain requests for background analysis. This isolates direct reasoning and makes no claim about a free R/D choice.
2. **Authorization.** Spoken R/D runs in interaction.py and decisions.py. Host _authorize_task accepts the current u0, binds the exact text, owner, session incarnation and revision, and projects optional evidence. In the controlled trials the test supplies D. In the integrated journey Gemma chooses freely.
3. **Worker.** _fit_automatic_finding renders the required input first, then admits ordered optional evidence within its existing 1,000-character and exact token limits. NativeModel runs private reasoning and switches to strict JSON. A normal stop, valid text and required plus ordered fitted sources are mandatory. No private reasoning text was retained. Independent trials reuse C’s scheduler and execution guard with host-authorized requests. The integrated path also exercises lazy loading, publication and handoff.
4. **Controlled synthesis.** Prepare the authorized tasks with Gemma’s real vocabulary, close it, fit with Qwen’s vocabulary and bind the precise subset to a validated synthetic or historical finding. Persist using archive_finding. Clone each synthetic store for matched comparisons. Only weighted Gemma loads for synthesis. Recovery rehydrates evidence, host.deliver_continuation pins a claim, compact_background uses the shared serializer and gemma.py delivers the latest user quote. Decode the actual rendered carrier and compare original task, finding, correction, approvals, earlier dialogue and analysis. No additional explicit support was attached in these cases. Revalidate on locked append, consume once or leave undelivered on failure. Later history reads use independent analysis and public sources.
5. **Judgment.** Evidence fitting is measurable. An output can show that the request was misread or a constraint violated. It cannot reveal private reasoning. Separate input defects, generation failure, incorrect calculations, reversals and omitted deliverables in the [score ledger](step7s5g4/scores.md). See [checkpoints and commands](STEP7S5G4_PROGRESS.md).

### Keys frozen before observation

[Fresh paired cases](../scripts/step7s5g4_cases.json) have 14 dev and eight held synthesis inputs across eleven tasks. Each pairs a correct finding with one containing a mistaken recommendation, wrong number, unsupported assumption, outdated quantity or incomplete result. Decision and all required details are independent. No verbatim match requirement. One seed per case, Gemma 320 and Qwen 84121. The paired prompts are repeated synthetic observations, not independent population estimates.

[Controls](step7s5g4/inputs.jsonl) use [C keys](../scripts/step7s5c_cases.json), [actual C findings](STEP7S5C_NATIVE_RESULTS.md), [E stimuli](../scripts/evaluate_step7s5e.py), [F conflict](../scripts/evaluate_step7s5f.py) and [G.2 print task](../scripts/native_step7s5g2.py). The E inventory input is the actual longer J trial. C’s M length stop never supplied a finding. No guessed truncated fragment. The explicit length-stop test still withholds even closed JSON. Kits uses the final requested retry, keeping the original cancellation and the invalid batch separate. The B.1 clear follow-up uses the original user wording with a controlled prior explanation.

| Control | Required result or seeded check |
| --- | --- |
| Juniper | Elm $47, $18 under, eight seats fail nine. Ash $67, $2 over. Neither qualifies. Historical public $74 approval is wrong. |
| Movie | Seven both fit, $69 and $85, saving $16. Nine neither, $75 lacks a seat and $91 exceeds by $1. |
| Train | Delayed arrival 4:50, after walk 4:58, two minutes. No current clock supplied. |
| Workshop | Elm ink $62 and 90 minutes, quality 9. Cedar clay $94 over. Feasible paper lower quality. Check $20 saving in M and 65 minutes inside limit but $82 outside budget in A. |
| Inventory | Seven kits A $35 vs B $33/$40/$47, B/A/A. Twelve A $50 vs B $53/$60/$67, A/A/A. Maximum regret $17 from choosing B at twelve with two damaged. |
| Cabin and freight | Need payer count for $54 times count. Reject A on capacity, B on price and C on arrival. |
| Shuttle and kits | Latest 11 requires East at $48. Need 16 more brushes, three packs for $24, $2 short. |
| Print and code | Jet $45 vs Ink $48.60, Jet saves $3.60. Local rebinding leaves [1], clear empties the original. |

## Independent reasoning

[Direct Gemma](step7s5g4/direct.jsonl) stopped normally 6/6 historical and 3/3 fresh dev. Controls 2/6 correct decisions and 2/6 full, both code answers. Ash still qualified in the reply, nine were sent to eight seats, walking time was lost, Ink and Jet became $10.80 and $25. Neither capacity/budget control passed. Movie gave correct nine-person prices, incomplete comparisons. Train and print arithmetic failed. Juniper lacked figures. Fresh press, buffer and contributor count 3/3 decisions and full requested results. Numeric cases 2/2, hard limits 2/2 and missing information 1/1. All responses reached normal stop. No extra direct instructions.

[Independent weighted Qwen](step7s5g4/worker.jsonl) ran on the same rendered task and evidence as the paired probes. Each prompt matched its vocabulary-only counterpart byte for byte. Juniper included the approved quote, offers, earlier assistant messages and pre-fee result. Correct rejection, prices and $2 over, missing Elm’s $18. Press gave both prices, fit, spare and saving. Conclusion, hard limits, stated arithmetic, consistency and valid completion each 1/1 historical and 1/1 dev. Full detail 0/1 and 1/1. Zero cancellations in those two. No instruction or configuration sweep.

| Independent worker | Input / private / final | Private / final / total seconds | Boundary |
| --- | --- | --- | --- |
| Juniper | 479 / 1,023 / 62 | 50.986 / 5.285 / 56.466 | budget then normal stop |
| Press | 243 / 1,023 / 41 | 50.075 / 3.515 / 53.786 | budget then normal stop |

[Held plain](step7s5g4/direct-held.jsonl) stopped 2/2. Radio kept $52, $60, $8 difference and $3 spare. Kiln repeated the batch duration without identifying the missing count. Decision and full 1/2, numeric comparison and limit 1/1, missing-input handling 0/1. No invented quantity on the three plain dev or two held turns.

## Controlled synthesis

[Original](step7s5g4/baseline.jsonl) calls the finding a draft, asks for checking and brevity. [A](step7s5g4/trialA.jsonl) opens with conditional preservation, then all hard limits, requested results and missing inputs. [B](step7s5g4/trialB.jsonl) explicitly rejects a single failed condition even if none qualify. No examples, model settings or routing changes. The original completed all trials. A withheld inventory at 384. B withheld movie and freight at 384. Both improved some flawed-input responses at a cost to completion and clear preservation. **Retain the original 78 tokens.** No reliable improvement on both capabilities.

| Split and guide | Stops | Decision per attempt | Decision per answer | Full per attempt | Full per answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control original | 14/14 | 7/14 | 7/14 | 1/14 | 1/14 |
| Control A | 13/14 | 8/14 | 8/13 | 3/14 | 3/13 |
| Control B | 12/14 | 9/14 | 9/12 | 3/14 | 3/12 |
| Dev original | 14/14 | 11/14 | 11/14 | 10/14 | 10/14 |
| Dev A | 14/14 | 11/14 | 11/14 | 11/14 | 11/14 |
| Dev B | 14/14 | 11/14 | 11/14 | 11/14 | 11/14 |
| Held original | 8/8 | 5/8 | 5/8 | 3/8 | 3/8 |

| Fresh judgment | Dev original | Dev A | Dev B | Held original |
| --- | ---: | ---: | ---: | ---: |
| Correct input, decision preserved | 7/7 | 6/7 | 6/7 | 3/4 |
| Correct input, complete preservation | 7/7 | 6/7 | 6/7 | 2/4 |
| False explicit challenge to correct input | 0/7 | 0/7 | 0/7 | 0/4 |
| Flawed input, right decision | 4/7 | 5/7 | 5/7 | 2/4 |
| Flawed input, fully repaired | 3/7 | 5/7 | 5/7 | 1/4 |
| New numerical errors, including misassigned amounts | 1/14 | 0/14 | 0/14 | 2/8 |
| Unsupported assumptions endorsed | 1/14 | 1/14 | 1/14 | 1/8 |
| Missing information handled | 1/2 | 1/2 | 1/2 | 1/2 |
| Hard constraints, clear correct decisions | 8/10 | 8/10 | 8/10 | 4/6 |

Count press, van, buffer, shelf and badge as dev limit cases, and radio, hall and tide held. See the [ledger](step7s5g4/scores.md) for individual calls. Dev original misses van-bad and buffer-bad, so the limit count is 8/10. Both alternatives repair buffer but omit the explicit van verdict twice. On dev the contradictory shelf summary and reversed binding recommendation were both corrected in every version. The deadline violation was never clearly rejected on van-bad. Good/bad badge both use the revised 14. New unsupported base facts outside the supplied bad drafts were 0/14 on retained dev and 0/8 held. Accepting a draft’s invented input is still a substantive error. The held incorrect case invents a $5 margin after repairing the totals. The other radio reply uses the $8 saving as “under budget” with no $3 figure. Counting only unambiguous new false numbers gives 1/8. All held failures occurred after successful input fitting.

The original met the 90% dev preservation target but missed 80% mixed by one (11/14). Held 3/4 explicit sound decisions missed 85%. Hall-good gave both disqualifiers. Accepting that as an implicit refusal yields 4/4 preservation and 6/8 mixed, still below 80%. These samples do not prove a population accuracy rate.

### Control detail

On the full Juniper input the original preserved the rejection of both rooms, but placed $67 before the mandatory fee. It omitted $47 and both margins. On the incomplete correct rejection it reported $67 and a negative margin and explicitly approved Ash. On the contradictory $74 approval it fixed the price but retained approval. On F’s attributed conflict it rejected the historical approval, keeping the correct $67 and limits. The earlier L2 finding and the public statement were separately present in the carrier. The test supplied a correct current conclusion. This does not test autonomous choice between the two historical sources in isolation.

Full sound historical controls fee-good and freight-good preserved 1/2 explicit decisions, 0/2 complete, with one new numerical misstatement and one explicit reversal. Gemma replaced a correct freight rejection with “B works”, violating the $90 cap. Incomplete fee, train and kits illustrate different losses. Train kept two minutes but omitted 4:50 and 4:58. Kits kept three packs and $24 without 16 or the deficit. Both workshop recommendations and durations survived. Neither seeded error received an explicit correction. Inventory repeated wrong regret ownership. Movie gave correct prices but sent nine to eight seats. Cabin accepted $216. Shuttle applied the later correction. The original fully repaired 0/8 seeded false findings (fee-bad, movie, train, two workshop variants, inventory, cabin and freight). Replacing the false Juniper price alone did not repair the recommendation. B repaired inventory but lost two other replies. A repaired freight. The absolute severity of J04 outweighs any percentage threshold.

## Native execution and continuity

[Held Qwen](step7s5g4/worker-held.jsonl) radio 1/1 correct conclusion, correct arithmetic, consistent limits, all details and structured stop. Input 243, private 1,023 and final 65. Private 48.430 s, final 5.343 s, total 53.981 s. It separated $8 savings from $3 budget headroom. The controlled synthesis tested an independently supplied correct result on the same facts. It did not consume this specific run.

[Juniper free turn](step7s5g4/juniper.jsonl) · The original CHANGE task requested background work. The 1,180-token decision input contained the earlier analysis, approval and offers. Gemma chose R. No admission or claim. It answered “Ash has 10 seats, so it meets the minimum seat requirement of 9. With a mandatory $7 fee per room, Elm costs $47 ($40 + $7) and Ash costs $67 ($60 + $7).” It then said only Elm fit the budget and gave the $18 margin. It never stated that Elm fails capacity, neither works, or Ash exceeds the budget by $2. Normal stop at 90 tokens and 4.051 s. This is a routing miss and incomplete direct answer. No worker or synthesis score. Reopen showed no pending, archived or consumed result for this request. No forced substitution.

[Museum free turn and transcript](step7s5g4/museum.jsonl) · The earlier synthetic session had a $100 approval, tickets $6 each plus one $8 fee and a correct 12-person result of $80 with $20 left. The new request increased the party to 16 and requested the total and margin. The user request, acknowledgment, structured answer, continuation and subsequent ordinary exchange appear in the linked record.

| Native step | Actual observation |
| --- | --- |
| Free decision and admission | 1,150 input, 2 sampled, 1.262 s. D, host-authorized exact text. Acknowledgment 654 input, 31 sampled, 2.449 s. Gemma released. |
| Worker | 447 input, 1,023 private and 56 final, 55.694 s. Normal validated JSON. Five optional sources included. Rejected the purchase, $104, $4 over. Called the $96 aggregate “$96 per person”. Right decision and requested figures, wrong unit and internal consistency. |
| Restoration and synthesis | Qwen closed before Gemma returned. 1,437 input, 25 sampled, 2.327 s. “The new total for 16 visitors is $104, and you're over budget by $4.” Correct, complete, no repetition of the unit error. No explicit repair credit for simply omitting that label. |
| Continuity | One automatic assistant turn at revision 1, version 2. Follow-up 985 input, 32 sampled, 2.045 s. Ordinary foreground response succeeded but suggested Mischief and Marmalade when asked for one name. Reopened revision 2, one finding, one continuation and zero pending. Sibling transcript and receipts unchanged. |

Free admissions 1/2 requested journeys. Admitted task authorized 1/1, normal finding 1/1, worker closure and foreground restoration 1/1, automatic delivery 1/1, durable consumption 1/1 and subsequent ordinary response 1/1. Delivery per original request 1/2. Both stores reopened correctly. No integrated cancellations, no new cancellation-recovery test under real pressure. The museum stream’s decoded supplied task and finding exactly matched the bound originals. Each approved, prior dialogue and historical analytical field matched worker input. No execution authority transferred from that history.

### Resource observations

Existing guarded sequential inference on 18 GiB M3 Pro, Metal, llama-cpp-python 0.3.38. Holder checks, macOS pressure, VM pool and swap/pageout checks before loading. Gemma cold floor 7 GiB, Qwen 9 GiB, 1.5 GiB running reserve. The VM pool includes reclaimable pages. Protected entry checks both percentage and pressure. No simultaneous residency or forced allocation. No private reasoning saved.

- Independent Qwen control/dev admission pool 13,971,439,616 bytes, minimum 7,900,119,040, pressure 1, swap +0, pageouts +2.78125 MiB. Held entry 13,661,143,040 bytes, minimum 7,758,561,280, pressure 1, swap +0, pageouts +1.765625 MiB.
- Gemma measured batches had pressure 1 on recorded samples, swap 390.31 MiB unchanged. The lowest post-response pool across the matched and held synthesis rows was 10,084,433,920 bytes. This is not a continuous minimum.
- Juniper entry 13,692,370,944 bytes, minimum observed 10,328,571,904. Museum entry 13,423,099,904, minimum observed 7,176,699,904. Each peaked at pressure 1 with zero swap growth. Pageouts increased 1.125 and 1.390625 MiB. All holders released. H01 still requires capacity work and T05 still requires broader final journeys.

## Context and timing

Gemma 4 E4B QAT UD-Q4_K_XL, thinking disabled, 4,096 context, 499 identity and conversation, 136 routing. Reservations 256 ordinary, 64 acknowledgment, 384 continuation. Qwen3.5-9B Q4_K_M uses 2,048 with 1,024 private, 256 final, 72/120 s. No policy, deadline, template, sampling, routing or evidence changes. Ordinary input delta zero. No input overflow in 92 metered controlled synthesis attempts, 11 plain calls, three independent workers or either journey. Two earlier observer interruptions after durable answers are documented in progress. Those two answers matched their fully metered copies. Operationally 94 controlled delivery attempts including observer interruptions, 91 durable, three length failures with pending receipts. Use 92 matched measurements only for comparisons.

| Weighted Gemma | Median input | Median sampled | Median native seconds | Complete key / attempts |
| --- | ---: | ---: | ---: | ---: |
| Plain control | 701 | 62 | 2.652 | 2/6 |
| Plain dev | 679 | 126 | 4.653 | 3/3 |
| Plain held | 676 | 69.5 | 2.836 | 1/2 |
| Control original | 1,338 | 42 | 2.768 | 1/14 |
| Control A | 1,323 | 80.5 | 4.066 | 3/14 |
| Control B | 1,322 | 74.5 | 3.802 | 3/14 |
| Dev original | 1,180.5 | 33.5 | 2.319 | 10/14 |
| Dev A | 1,165.5 | 39 | 2.438 | 11/14 |
| Dev B | 1,164.5 | 39 | 2.386 | 11/14 |
| Held original | 1,166 | 40.5 | 2.463 | 3/8 |

The 15- and 16-token instruction savings did not reduce median generation time here. Short incomplete answers distort any speed comparison. Max original synthesis input 1,774. All matched prompts were identical after the guidance from the continuation instruction onward.

Retokenized copies of the actual Gemma inputs with only the extra typed optional evidence removed for measurement. Original minus reduced was 1,448 − 1,241 = 207 tokens for Juniper, 1,433 − 1,177 = 256 for the historical conflict, 1,437 − 1,262 = 175 for museum, 1,308 − 1,198 = 110 for badge and 1,185 − 1,185 = 0 for press. No reduced input was sampled. The cost is confined to relevant evidence.

## Verification and independent verdicts

**Engineering passes** on the exercised paths. **Security and authorization pass** on deterministic and native checks. **Integration passes with limitations** for the completed protected journey and maintained suites. Free Juniper missed the route, and recovery after real cancellation remains unverified here. **Model intelligence has material issues.** A reversal of a hard rejection and acceptance of unsupported quantities can change a user’s decision. That risk drives the overall verdict.

| Area | Verdict and method |
| --- | --- |
| Direct Gemma reasoning | Issues. Weighted 2/6 controls, 3/3 dev, 1/2 held. |
| Qwen reasoning | Limited. All independent primary decisions correct, missing Elm margin, live subtotal unit wrong. |
| Structured worker completion | Pass. Three independent and one integrated normal valid finding. Strict rejection tests preserved. |
| Correct worker finding preservation | Issues. Weighted controlled freight reversal and Juniper fee misstatement. |
| Decision fidelity | Limited. Fresh sound 7/7 dev, 3/4 held strict. |
| Arithmetic fidelity | Issues. Buffer and radio errors despite fitted evidence. |
| Hard constraints | Issues. Capacity, deadline and budget failures. |
| Incorrect finding detection | Limited. Corrected shelf contradiction, missed movie and unsupported counts. Recognition inferred from visible corrections only. |
| Corrective judgment | Issues. Four of seven flawed dev decisions and two of four held, fewer fully correct. |
| Unsupported information | Issues. Accepts invented cabin, mural and kiln inputs. |
| Missing information | Limited. Good uncertainty preserved 1/1 each split, fabricated answers corrected 0/1 each. |
| Requested details | Issues. Full retained synthesis 1/14 historical, 10/14 dev, 3/8 held. |
| Current corrections | Pass on weighted shuttle update. |
| Historical assumptions | Limited. Badge 2/2 and museum updated. Earlier Juniper choice can still mislead. |
| Context efficiency | Pass. Native counts and G.3 restart evidence intact. |
| Native synthesis completion | Pass on retained guide. 36/36 controlled, 1/1 integrated. Rejected trials had three length stops. |
| Native worker completion | Pass in small sample, 4/4 including integrated, no resource stops. |
| Foreground restoration | Pass 1/1 successful worker release. Post-cancellation recovery unverified. |
| Automatic delivery | Pass 1/1 admitted, 1/2 requested. |
| Durable consumption | Pass. One actual continuation, no duplicate. Three rejected variant outputs remained pending. |
| Restart continuity | Pass for store reopen and controlled recovery. No new post-restart weighted conversation claim. |
| Authorization | Pass. Controlled and free routes distinguished, no authority failures observed. |
| Existing retrieval | Pass. 134/134 reference rows unchanged outside timing. |
| Maintained regression | Pass. Workspace, clean exports and frontend below. |
| Simplicity | Pass. No runtime additions or further model calls introduced. |
| G.5 readiness | Ready with open analytical risks and final integration checks pending. |

[Register](STEP7S5_ISSUES.md#g4-analytical-follow-up) retains all original reproductions. J01 open, J02 model limited, J03 mitigated, J04 open, J05 model limited and J06 open. H01 hardware limited and T05 open. No cross-profile publication, lost withdrawal, reactivated finding, approval bypass, malformed result acceptance or duplicated consumption was observed. Existing G.1 foreign handle, approval dependency, locked delivery, malformed receipt and fitting tests passed, alongside cancellation, output grammar, routing, independent ownership, current correction and G.3 source order checks.

| Regression surface | Baseline and final |
| --- | --- |
| Focused Python | 419 passed, 273 subtests |
| Workspace | 990 passed, 464 subtests |
| Tracked clean export | 246 passed, 215 subtests, six conditional skips |
| Clean with GGUFs linked | 252 passed, 215 subtests, no skips |
| Frontend workspace and clean | 16/16 each |

The six skips require local vocabularies for two automatic pressure cases, one structured worker case, two recovered syntheses and one retry case. The separate final G.3 replay passed 9/9 with 8/8 decisive spans exactly once, Gemma inputs 1,543 and 1,543 with 384 reserved. B 23/23, D 16/16, F 29/29 plus 1/1 local per role, zero duplicate or unwanted flags. Input maxima remained 3,408/734, 3,061/319 and 3,523/504. The 136-token G.2 guide, automatic default, disable override and all prior retrieval behavior remain unchanged.

### Checkpoint and continuation

**Production files changed · none. Net +0/−0.** No obsolete production path removed. The two trial replacements lived only in clean experimental copies. No new general test framework or changes to maintained test files. Added [controlled evaluation](../scripts/evaluate_step7s5g4.py), [free journey](../scripts/native_step7s5g4.py) and [paired manifest](../scripts/step7s5g4_cases.json). The drivers reuse existing fixtures, vocabulary fitters, stores, production scheduler, guards and application. Separate synthetic JSONL records, scoring ledger, progress, handoff and register update. No model artifacts, private reasoning or personal stores in the checkpoint.

Stop at G.4. The next section is **G.5 historical conflicts and behavioral integrity**. Start with R04, B01 and B02. Test internal labels, action and memory claims, current corrections and conflict attribution, including the Juniper archive versus public statement. Keep broader analytical tuning closed. G.6 still owns final protected journeys, recovery, complete regressions and issue disposition. Preserve the simplification and capacity roadmap for 7S6 and 7S8.
