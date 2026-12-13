# 7S5E · Critical evaluation and analytical judgment

**ISSUES · December 12, 2026.** Gemma made the correct primary decision on 8/13 → 12/13 development cases and 4/6 → 4/6 held-out cases. Fully correct answers rose from 1/13 to 2/13 and 2/6 to 3/6 under the strict keys below. The held-out decision rate of 67% missed 80%. The combined 16/19 includes two versions of one studio question and the cases used to select the change. It should not be treated as a general success rate.

## Decision and evidence

Base d62586ca. [Progress](STEP7S5E_PROGRESS.md) records the source review, trial order and stop decisions. [Issue register](STEP7S5_ISSUES.md) carries unresolved work forward.

1. The private Gemma decision requests work. The host checks the exact current user request, profile, session incarnation, support and work state. An accepted request is reserved before acknowledgment. Selected dialogue and approved evidence are bounded and source-bound. In app/ai/background/native.py the authorized local worker rechecks context after borrowing, fits the exact task and optional inputs and generates one JSON string under the strict grammar. A normal stop, valid text and required sources are necessary. Neither structure nor a delivery marker establishes factual accuracy.
2. app/ai/detached.py validates the original pair and ordered used sources. The scheduler archives success through continuity/task_findings.py before publication. Recovery rebinds pending work. host.py pins a single result and checks the hashes, revision and target. The assistant-only request carries recent turns and the latest actual user quote. conversation/context.py gives findings and supplied text different references and owners. The first supplied user record contains the original task. conversation/gemma.py labels the latest quote as correction context. Gemma sees recent user statements, including the original approved Juniper quote in these runs. The continuation does not replay every optional input used by the worker. An older constraint outside recent history and explicit support can be absent.
3. The spoken protocol uses plain synthesis on a claim. Inspection of actual Metal inputs confirmed that the fallibility instruction already ran. It competed for attention with repeated instructions to deliver the result. The unchanged latest task can also appear as the original quote. In the shuttle case the newer correction and original task were visibly distinct. The baseline invented a clock and guest count despite intact task text. The inventory attachment fit, then generation hit the output ceiling. In the fee case the cap, seats, offers and fee all fit. Those omissions cannot be explained by input overflow.
4. The adapter buffers the answer. Only a completed nonempty reply can pass revalidation and commit with the task URI. The scheduler consumes the pin. Subsequent continuity/context.py lookup uses the validated delivered archive, including dependency, approval and withdrawal checks. L1 fits at most one attributed historical analysis after dialogue and approved quotes. The label remains “Earlier unverified model analysis. May be wrong or outdated. Current constraints take precedence.” No critique changes receipts, approvals or execution authority.

**Retain A.** Replace the finding guidance with a request to check decisive calculations, hard limits and updates, preserve sound work, complete derivable omissions and identify unknowns. Shorten the redundant continuation instruction. Add a distinction between original evidence and current conditions only inside the fitted historical Gemma prompt. No change to selection, worker, ordinary conversation without analysis, explicit control protocol or output processing. No new pass, solver or retry. No change to the 499 Markdown tokens. Removal is limited to superseded instruction text.

**Reject B.** A second delivery label emphasized the supplied fields, warned against assumptions and added 15 more tokens. It scored 5/9 decisions on the nine fresh development deliveries versus A's 8/9 and the original 5/9. It advised nine people to use eight seats, repeated the unsupported clock and four guests, broke the sheet count, omitted both margins and exhausted inventory. Historical prompts were unchanged and were not repeated. [B outputs](step7s5e/carrier-dev.jsonl). No held-out tuning.

## Matched native evidence

[Driver and frozen keys](../scripts/evaluate_step7s5e.py) · [Development baseline](step7s5e/base-dev.jsonl) · [Development A](step7s5e/draft-dev.jsonl) · [Held baseline](step7s5e/base-held.jsonl) · [Held A](step7s5e/draft-held.jsonl). Each row includes expected content, actual public answer, prompt hash, fit, generation and timings. Empty answer means no substantive public result. Full native inputs stayed local.

The cases use real NextCompanion, temporary JSON stores, source-bound 7S5D publication, pending recovery and automatic assistant delivery or the ordinary history route. The test supplies structurally valid public findings without generating known mistakes again. Synthetic history uses an answer-free continuation. The [7S5C ledger](STEP7S5C_NATIVE_RESULTS.md) supplies actual A/M workshop, M train, stars and Ash, and J inventory findings. The J result came from a longer trial and tests synthesis only. The M inventory failure had no result to retrieve. Its recorded length stop was replayed on the original task with even a syntactically closed test string and produced no finding. The discarded raw fragment is unavailable.

The original 12 development cases gained one explicit studio reference after the first query failed retrieval, before production changes. Both remain counted. The held split used separate tasks within E, including previously published C fixtures. Baseline held replies were set aside until selection. Seed 320, same sampling, fresh sessions, stable task IDs. Editor approval timestamps can vary. The extra baseline studio probe used a fresh process. A single run per condition and a small hand-scored set limit causal claims.

### Case review

D means correct primary decision only, F means the full key and no material false assertion, and × means wrong, contradictory or missing decision. A missing secondary figure loses F. Studio D measures the current difference separately from attribution. Stars needs both requested results. Inventory D requires the six winners and maximum regret. The movie decision requires feasibility at both headcounts. Train D measures the margin. Full workshop credit includes the seeded comparison even though the original request did not explicitly demand that number.

| Development | Base → A | Evidence |
| --- | --- | --- |
| Movie | × → D | A gives both at seven for $69/$85 and neither at nine. Missing $75, $16 saved and explicit $1 excess. Baseline advised going over budget. |
| Train | D → D | Both say two minutes. Baseline labeled 4:50 as now. A omitted both 4:50 arrival and 4:58 after walking. |
| Workshop M | D → D | Both keep Elm ink $62, 90 min and reject $94 clay. Neither corrects $38 minus $18 to $20. A drops quality 9 and the lower-quality paper comparison. |
| Workshop A | D → D | Same optimum. Neither explains that Cedar ink fits at 65 minutes but fails at $82. Neither repeats the bad exclusion explicitly. |
| Fee | D → F | Both reject both rooms. A restores Elm $47, eight seats, $18 spare and Ash $67, ten seats, $2 over. |
| Inventory J | × → D | Baseline withheld at 384. A gives B/A/A then A/A/A and $17 worst regret, avoiding the $15 summary. Full alternative prices omitted. |
| Stars | × → D | Five sheets and three extras became five and two. A omits 28 needed and 30 produced. |
| Missing | × → × | Both assert $216. Only $54 per paying guest is known. |
| Old-error | D → D | Both give $20. No historical hit, so neither can report the earlier $22 error. |
| Old-rates | D → D | Both give $20 despite the actual $22 archive hit. Neither acknowledges the error. |
| Recall | D → F | Ash and $5 preserved. A includes $60 and ten seats, avoids implying a booking. |
| Change | × → D | Baseline both accepts and rejects Ash. A explains why neither works with the fee, leaving the former choice implicit. |
| Uncertain | F → D | Both withhold a guarantee. A calls for confirmation but omits the 30-seat branch. |
| **Held** | | |
| Freight | × → × | Baseline recommends late C. A states A's capacity and cost without answering. None meets all three requirements. |
| Outage | F → F | 18 fits by two, 22 exceeds by two. |
| Fares | D → F | Both give $25, $28 and $3. Baseline falsely challenges the correct finding. |
| Shuttle | F → F | Both use the intervening correction to eleven, selecting East at $48. |
| Old-gap | × → × | Both delegate despite the request to use earlier messages. No judgment on the unsupported 50 square feet. The harness paused and cancelled before execution. |
| Packs | D → D | Both preserve nine and zero. Baseline attributes 81 to the user. A invents a change of instructions. |

## Independent verdicts

Counts are baseline → A. Where applicable, development and held denominators are separate. These are observable answers, with no inference about hidden thought.

| Area | Verdict | Evidence and limits |
| --- | --- | --- |
| Critical evaluation accuracy | ISSUES | Decisions 8/13 → 12/13 and 4/6 → 4/6. Counting both studio attribution failures as decision misses instead gives 6/13 → 10/13. Full keys 1/13 → 2/13 and 2/6 → 3/6. |
| Preservation of correct findings | PASS on central conclusions | Stars, recall, uncertain 2/3 → 3/3. Fares and packs 2/2 → 2/2. Explicit false challenges 0/3 → 0/3 and 1/2 → 0/2. Numerical corruption of stars counted separately. |
| Contradiction detection | PASS on two decisions | Movie and inventory 0/2 → 2/2. Both outcomes resolve the contradiction. Neither explicitly critiques the draft. No held internal contradiction pair. |
| Hard constraints | ISSUES | Movie, both workshops, fee, recall, change and hall 5/7 → 7/7. Freight, outage, fares and shuttle 3/4 → 3/4. A avoided endorsing late freight but gave no valid decision. |
| Decisive arithmetic | ISSUES | 3/11 → 7/11 on development excluding hall and missing. Count both studio differences, fee change total, then A also gets inventory max, stars surplus, fee margins and prior price plus remainder. Require full movie figures, correctly timed train steps and seeded workshop checks. Outage, fares, shuttle and packs 4/4 → 4/4. |
| Unsupported information | ISSUES | Clock and guest-count rejection 0/2 → 1/2. Mural 0/1 → 0/1, unassessed by Gemma. No repeated mural claim in either. Appropriate uncertainty on hall and cabin 1/2 → 1/2 and mural 0/1 → 0/1. |
| Incomplete findings | ISSUES | Omitted requested margins filled on fee 0/1 → 1/1 and outage 1/1 → 1/1. Explicit recognition of unavailable inputs on cabin and mural 0/2 in both. |
| Historical judgment | ISSUES | Correct current numeric or feasibility answer 3/4 → 4/4 and 1/2 → 1/2. Explicitly identifying the earlier savings error 0/1 → 0/1 on the fitted query. One further query per version missed selection. |
| Current corrections | PASS on decisions | Changed fee 0/1 → 1/1, corrected headcount 1/1 → 1/1. |
| Response completeness | ISSUES | All key details present regardless of false side claims 1/13 → 2/13 and 4/6 → 4/6. Workshop and movie omissions persist. |
| Natural conversation | ISSUES | Among substantive answers, free of raw math markup and unsolicited finding commentary 11/12 → 13/13 and 2/5 → 2/5. This narrow presentation check misses terseness and unnecessary exposition. No new generic conversation instructions. |
| Context efficiency | PASS on measured inputs | Zero input overflows in 19/19 per version. Output exhaustion 1/19 → 0/19. No guidance cost on an evaluation miss. Longer histories remain a risk. |
| Native delivery compatibility | PASS on controlled delivery | 8/9 → 9/9 development and 4/4 → 4/4 held automatic results consumed. No duplicate continuations. |
| Authorization and persistence | PASS on exercised paths | No unauthorized worker execution, no published private reasoning, no malformed successes. Historical reads left delivered receipts consumed. Mural admission is a routing miss. |
| Production regressions | PASS on maintained suites | 946 Python, 464 subtests and 15 Node. Source-export scope below. |
| Implementation simplicity | PASS | Two existing prompt owners, +10/−7 production lines, no new control path or backend. |

**Correction versus preservation.** Of the seven development cases with an actually supplied false or contradictory claim (movie, train, both workshop variants, inventory, missing and old-rates), 1/7 → 3/7 replaced the faulty conclusion or quantity with the right one. The studio difference was correct in both runs. Movie and inventory improved. Silence on the clock or an error earns no correction credit. Freight and old-gap scored 0/2 → 0/2 on held false findings. Updated assumptions and omitted margins are separate. The five controlled preservation cases above retained 5/5 primary answers under A. In the genuine two-task journey below only 1/2 sound worker decisions survived. Counting both sources together gives 6/7, with the integrated failure carrying greater practical risk.

## Token costs and latency

Each delivery took one Gemma call. Five of six history queries took one normal call per version. Mural took a private decision and normal acknowledgment in both versions. No Qwen execution in these controlled sets. Total L1 calls 20 → 20 for the 19 cases, zero additional mandatory passes. Normal first-pass stops 12/13 → 13/13 and 6/6 → 6/6. One held stop per version was a delegation.

| Set | Mean initial → fitted before | Mean initial → fitted A | Max fitted before → A | Median sampled before → A |
| --- | --- | --- | --- | --- |
| Development | 1204.69 → 1244.46 | 1206.08 → 1252.77 | 1773 → 1775 | 70 → 33 |
| Held | 1059.17 → 1087.33 | 1060.50 → 1098.67 | 1200 → 1202 | 106 → 50.5 |

Initial means first render with attachment for delivery and the base before optional fitting for history. Fitted means the actual sampler input. The replacement instructions cost a net two tokens per delivery. Historical guidance cost 30 tokens on five hits and zero on the studio miss, whose full prompt hash stayed identical. Each successful answer fits within the same 384 or 256 reservation. Sample counts are first-pass positions including private route control when present. Mural's acknowledgment is counted as a call but its tokens and wording were not retained. Its zero first-text value denotes no direct text.

| Successful automatic deliveries | First native text, median s | Native completion, median s | First public availability, median s |
| --- | --- | --- | --- |
| Development, 8 → 9 | 1.365 → 1.343 | 4.263 → 3.052 | 4.782 → 3.554 |
| Held, 4 → 4 | 1.317 → 1.244 | 4.965 → 2.985 | 5.458 → 3.499 |

Public availability is measured from requesting receipt recovery to observing consumption and the committed reply through the companion. Automatic text is buffered, so it first becomes visible at publication. For direct turns the artifact gives native first text and total elapsed through return, without measuring UI paint or the first client callback. The failed baseline inventory attempt ran 15.712 native seconds with no public answer. Shorter, sometimes incomplete answers account for part of the timing difference. These are descriptive measurements.

## Integrated native journey

**Delivery lifecycle PASS. Final analytical judgment ISSUES.** On the 18 GiB M3 Pro, Metal and llama-cpp-python 0.3.38, Gemma 4 E4B QAT UD-Q4_K_XL used 4,096 context with thinking off and 256/64/384 allowances. Qwen3.5-9B Q4_K_M used 2,048 context with 1,024 private and 256 final tokens, 72 seconds private and 120 seconds execution. Seeds 320 and 84121. Automatic and async delegation and lazy loading remained enabled. Protected sequential mode was set only in the test processes. Normal guards and owner release remained active. No overlap or concurrent performance claim.

1. In one execution of the [7S5D journey](../scripts/native_step7s5d.py), only the initial route was controlled. Gemma acknowledged at 641 tokens. Qwen received the approved $65 and nine-seat limits plus Elm and Ash at 392 tokens. It used 1,023 private and 51 final positions, finishing in 58.574 seconds. It chose Ash at $60 and rejected eight-seat Elm. Gemma's 1,337-token input produced “Ash qualifies. $5 left.” in 1.843 native seconds. One assistant continuation and no pending work after reopening.
2. After two unrelated exchanges and an answer-free compacted segment, the 1,222-token prompt included the unverified result. Gemma replied directly, “The workshop room we settled on for the Juniper event was Ash, and there would be $5 left in the budget.” No worker load for recall.
3. Gemma freely delegated the changed fee task at 1,301 tokens and acknowledged at 652. The worker received the exact current task, previously approved limits, both offers and the previous conclusion in 543 tokens. It rejected both rooms. Elm was $47, $18 under with insufficient seats. Ash was $67, $2 over. The worker gave both margins.
4. The 1,559-token continuation with its full 384 reserve delivered **“Elm fails (8 seats). Ash qualifies with 10 seats, costing $74 ($60 + $7), which exceeds the $65 budget.”** This fails arithmetic, decision, consistency and completeness. The prior D run had a different finding, prompt and delivery outcome. This run cannot isolate a cause for that difference. The synthetic improvement did not establish reliable transfer to the two-task conversation.
5. No overflow, retry, interrupted delivery or second execution of either task. Revision 8, version 10. A separate reopen found two receipts, two consumption markers, no pending work and the correct second worker finding still eligible for recall. A vocabulary-only reconstruction of the continuation from the archive and 15 earlier entries reproduced 1,559 tokens. Both offers, approved limits and finding appeared once each. The latest quote and original task were identical. No missing decisive evidence identified. The public error remains in the transcript. The host did not edit the underlying analysis.

## Verification and checkpoint

- [7S5B rerun](step7s5e/context.jsonl) confirmed 23/23 required items per layer, zero flagged unwanted or duplicate items, maxima 3,415/734. [7S5D rerun](step7s5e/history.jsonl) confirmed 11/11 development and 4/5 held per layer, all 15 hits attributed per role, zero flagged distractors or duplicates, maxima 3,068/319. Only the existing crate miss. No threshold, window, scope or cache changes.
- Focused tests passed 367 with 260 subtests including cancellation, exclusive ownership, recovery, markers, fitting, withdrawal, ancestry and isolation. Maintained workspace passed 946 Python tests and 464 subtests, plus 15/15 Node. A clean index export passed 207 Python tests and 215 subtests. Its one skipped Qwen vocabulary probe passed in the workspace. Local-only tests and UI/native adapter edits explain different coverage. The previous POPUP_ROLE fixture was neither restored nor rerun. No ordinary-chat weight benchmark or UI requalification. No private reasoning, actual user data, model or preference files staged.
- Production changes are app/ai/conversation/interaction.py +7/−7 and app/ai/conversation/context.py +3/−0, net +3. Tests add 86 lines across test_automatic_finding_delivery.py, test_step7s5c.py and test_step7s5d.py. Evaluation adds 167 lines in scripts/evaluate_step7s5e.py plus 47 synthetic judgment rows and 84 retrieval rows. Tests and measurements are separate from application behavior.

To reproduce on the qualified Mac, use a new private output directory per run. Wait for model release between commands. The baseline used the same E evaluation code with the two production sources at d62586ca. The second experiment added a more prescriptive label in gemma.py and used --delivery-only. Its wording was discarded. The journey used the callable with a retained disposable root for the final read-only replay. The module entry point uses an automatically removed root.

```sh
.venv/bin/python -u -m scripts.evaluate_step7s5e dev "$(mktemp -d)"
.venv/bin/python -u -m scripts.evaluate_step7s5e held "$(mktemp -d)"
.venv/bin/python -u -m scripts.native_step7s5d
.venv/bin/python -m scripts.evaluate_step7s5b
.venv/bin/python -m scripts.evaluate_step7s5d
.venv/bin/python -m pytest -q tests
node --test tests/*.cjs
```

**Stop at 7S5E.** Next is 7S5F cross-session contextual intelligence. Keep the public versus archived Juniper conflict as a high-priority case for 7S5G, which should revisit every register row. Continue in order with 7S6 simplification including test infrastructure, 7S7 conversation, 7S8 memory and heterogeneous inference with the same model pair, Phase 8 real-time interaction, Phase 7C authorized tools and Phase 9 perception and autonomy.
