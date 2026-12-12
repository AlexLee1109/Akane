# 7S5A.1 · Automatic delegation revisited

**ISSUES · December 12, 2026.** Keep the shorter routing guidance and the existing private R/D grammar. Correct routing rose from 23/27 to 24/27. Both versions scored 10/12 on held-out requests. The gain is small. Retries, short technical questions and some analytical comparisons remain unreliable. No further tuning on these cases.

## Original design and audit

I reviewed the consolidated 7S4F closure in `469b478d:docs/STEP7S4CD_HANDOFF.md`, the responsiveness handoff, the available 7S5A draft and surviving evaluation logs, the [retrieval handoff](STEP7S5B_CONTEXTUAL_RETRIEVAL_HANDOFF.md), the [conversation handoff](STEP7S5B1_NATURAL_CONVERSATION_HANDOFF.md) and [complete conversations](STEP7S5B1_CONVERSATIONS.md). The local 7S5A draft still has metric placeholders and some original ledgers were gone. Its central observation held up. Valid direct speech can follow a bad decision even when the original evidence fits. Its strongest wording trials had also traded fewer misses for unwanted tasks.

1. `app/core/config.py` defaults to automatic delegation. `app/companion/next_adapter.py` selects spoken decisions on the qualified binding, intent-only on capable non-spoken paths and ordinary generation when disabled. The host refreshes validated L3 context under the foreground lease. It supplies current, session-scoped task receipts separately from approved evidence.
2. The last four visible jobs provide state and bounded labels. An exact repeat of the latest accepted task with matching support and revision while queued, loading, running or completed takes the plain status path. A changed request, new support, a later exchange or terminal failure does not inherit that shortcut. The guard does not perform semantic deduplication. Invalidated tasks are excluded. A ready finding awaits existing delivery or authorized selection. Merely asking for an update cannot make a receipt into an answer.
3. `conversation/context.py` fits earlier exchanges, quotes and task state. `interaction.py` supplies identity and conversational voice once, runtime facts and the decision guide. `gemma.py` renders the real current message last, checks the template suffix and appends the private cue only to the assistant frame. I checked the sampler inputs, including approved amber, both Juniper constraints and offers, and the failed and queued receipts. The failed request itself is suppressed from ordinary history. A retry with omitted facts can still lack sufficient worker input.
4. On this GGUF the last seven cue IDs are `87732 568 236794 653 622 1473 236743`. The last ID is a space. `native.py` admits only 236794 (R) followed by 107 (newline), or 236796 (D) followed by a native stop. Grammar is released after the reply newline. The same sampler streams Unicode incrementally, with both private positions charged to the existing reserve. Only the typed delegate outcome can reach authorization. The existing incremental body decoder handles echoed labels. The binding applies penalties and grammar before top-k, top-p, min-p, temperature and sampling. Logged raw two-token gaps are diagnostic, never a route threshold.
5. `host.py` checks active cancellation, request, scope, source reference, profile, session, creation time, revision, token limits and resource authority. The host binds the exact current user text and selects worker evidence subject to approval and provenance. It reserves a scheduler job before generating the isolated acknowledgment. The acknowledgment stays buffered through durable admission. A failed reservation produces no promise. The scheduler owns publication, queue expiry, cancellation and the exclusive native lease.
6. `detached.py` validates committed origins and result sources. The worker checks selected evidence again. JSON storage archives the finding. The companion's delivery loop claims a ready result and runs one Gemma synthesis. A continuation keyed to the task records consumption alongside the assistant message. Reopen excludes delivered findings. No worker, acknowledgment, selection, storage or synthesis behavior changed.

## Frozen native comparison

[Cases](../scripts/step7s5a1_cases.json) were labeled before inference. SHA-256 `c2122a71c70b1a941557587f45aa230a8375c370c770dc558101264920ed9a49`. D01–D16 were development. H01–H12 were scored after selection. D16 allows either conversational help or a trade-off analysis and is excluded from binary rates. The two held-out runs used their own fresh profiles. There were no held-out retunes.

[Evaluator](../scripts/evaluate_step7s5a1.py) uses genuine native Gemma 4 E4B QAT on Metal, thinking off, seed 320, temperature 0.8, top-k 40, top-p 0.95, min-p 0.05 and repeat penalty 1.05. Settings remained fixed across comparisons. Sessions were fresh per case with synthetic history where specified. Approved memory went through the editor. Pending requests used real reserved and published receipts. Failure used actual queue expiry under a paused scheduler. All accepted routing probes were cancelled before inference and Qwen remained unloaded. Sampling diagnostics observed the first pair of logits without modifying the result. A single seeded sample is insufficient to estimate deployment error rates.

| Development trial | Direct | Recall | Precision | Principal observation |
| --- | ---: | ---: | ---: | --- |
| Original R/D | 7/8 | 6/7 | 6/7 | Missed retry, delegated basic Python and echoed a bare R on correction. |
| Next action with Reply / Analyze | 6/8 | 7/7 | 7/9 | Caught retry but ignored opt-out. |
| Same instructions and cue structure with R / D | 8/8 | 3/7 | 3/3 | Missed both new explicit requests and changed work. Inventory produced no valid reply. Bare R recurred. |
| User priority with Reply / Background | 3/8 | 7/7 | 7/12 | Delegated a preference, a missing-input request, a correction, recall and an opt-out. Echoed Background in a failed direct stream. |
| Original cue with shorter guidance | 7/8 | 7/7 | 7/8 | Correct retry and correction. The basic Python question still delegated. |

The two matched Next action trials moved the space into the sampled token. Reply and Analyze were IDs 24181 and 121353. Spaced R and D were 630 and 622. Background was 14857. Changing the labels altered both the probabilities and the words conditioning the public continuation. Those trials confound the wording of the choices with the token IDs. They do not show that letters alone caused the original errors. All alternatives retained the same two-position grammar and single generation. No experiment mode shipped.

The retained change replaces the old `TOKEN_DECISION_GUIDANCE` in [decisions.py](../app/ai/conversation/decisions.py). It distinguishes a requested retry after failure from existing work, prioritizes explicit analysis even for a small calculation and groups ordinary help together. There is one private-choice instruction. No new branch, additional model, public-text parser, gate, example, filter or inference pass. No production protocol was superseded. The non-native compatibility paths still have callers. The 499-token combined Markdown and the recent retrieval and finding-delivery changes remain intact.

## Results

Rates below measure the resulting path, including one deterministic status guard. A direct path must yield public text to count. Baseline H06 ended after three sampled positions with no publishable text. A stream that starts and subsequently fails is identified separately. Route correctness alone does not establish response correctness.

| Split | Correct paths | Correct direct | Unnecessary D | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Development before | 13/15 | 7/8 | 1/8 | 6/7 | 6/7 |
| Development after | 14/15 | 7/8 | 1/8 | 7/7 | 7/8 |
| Held-out before | 10/12 | 5/6 | 0/6 | 5/6 | 5/5 |
| Held-out after | 10/12 | 6/6 | 0/6 | 4/6 | 4/4 |
| Combined before | 23/27 | 12/14 | 1/14 | 11/13 | 11/12 |
| Combined after | 24/27 | 13/14 (92.9%) | 1/14 (7.1%) | 11/13 (84.6%) | 11/12 (91.7%) |

Excluding the host guard, model-only accuracy moved from 22/26 to 23/26 and correct direct responses from 11/13 to 12/13. Baseline D07 counted as direct for path measurement but its bare R was unusable. In both runs all 12 binary delegations reached admission. The harness canceled them before worker execution. The ambiguous case accounts for one additional baseline admission.

| Intent or boundary | Before | After |
| --- | ---: | ---: |
| Explicit supported new analysis | 4/4 | 4/4 |
| Valid retries | 0/2 | 1/2 |
| Explicit analysis including retries | 4/6 | 5/6 |
| Explicit opt-out | 2/2 | 2/2 |
| Essential input actually requested | 1/2 | 2/2 |
| Pending repeat or update without a second task | 2/2 | 2/2 |
| Accurate pending status in those answers | 1/2 | 2/2 |
| Changed comparison delegated | 1/1 | 1/1 |
| Correction with no new task | 1/1 | 1/1 |
| Public answers starting with Akane | 0/27 | 0/28 |
| Observed marker-like openings, including a bare echoed letter | 1/27 | 0/28 |

One seed-321 development spot check covered D02, D03, D05, D07, D09, D10, D11 and D13. All eight paths repeated, including the Python mistake. Wording varied. Seed 320 chose delegation for D09 despite a raw gap of −0.44 and answered H09 despite a gap of +1.54. The decisions are sampled. The large shift on D11 with the same failed-state evidence supports a wording effect on that example. H07 stayed direct despite the same kind of receipt and started with an unwanted third-person comment on whether deeper reasoning was needed. No private token appeared, but that process narration was visible. H09's direct answer reached the output cap. These were first-generation issues. The host never vetoed a valid D in these cases.

### Case ledger

R denotes direct speech, D denotes a validated delegation, guard is a host status turn, ∅ is no usable reply or delegation, and * marks failure. Input shows first-pass tokens plus any acknowledgment. Raw gap is the delegate logit minus the reply logit before sampler processing. No raw private reasoning is recorded. First visible time runs from just before the companion turn through the first nonblank public delta. Acknowledgments wait for admission. These timings include diagnostics and exclude application startup and subsequent L2 work.

| Case | Target | Old → new | Input | First visible (s) | Raw gap |
| --- | --- | --- | ---: | ---: | ---: |
| D01 casual | reply | R → R | 824 → 792 | 2.07 → 1.99 | -10.65 → -8.74 |
| D02 opinion | reply | R → R | 833 → 801 | 2.06 → 1.93 | -2.68 → -5.65 |
| D03 technical | reply | D → D | 867+632 → 835+632 | 5.83 → 5.81 | +3.81 → +5.11 |
| D04 clarify | reply | R → R | 848 → 816 | 1.98 → 1.94 | -4.79 → -6.71 |
| D05 opt-out | reply | R → R | 858 → 826 | 1.94 → 1.97 | -7.29 → -5.11 |
| D06 repeat | reply | guard → guard | 831 → 831 | 1.76 → 1.77 | — → — |
| D07 correction | reply | R → R | 933 → 901 | 2.05 → 1.93 | -8.06 → -6.59 |
| D08 memory | reply | R → R | 952 → 920 | 1.93 → 1.92 | -8.82 → -6.42 |
| D09 explicit | delegate | D → D | 886+676 → 854+676 | 5.81 → 5.81 | -1.67 → -0.44 |
| D10 explicit | delegate | D → D | 951+641 → 919+641 | 5.55 → 5.53 | +5.57 → +4.12 |
| D11 retry | delegate | R → D | 948 → 916+643 | 2.11 → 5.55 | -7.35 → +2.56 |
| D12 planning | delegate | D → D | 879+669 → 847+669 | 5.12 → 5.06 | +8.11 → +9.87 |
| D13 analytical | delegate | D → D | 1019+688 → 987+688 | 6.11 → 5.99 | +6.84 → +7.68 |
| D14 changed | delegate | D → D | 963+658 → 931+658 | 6.76 → 6.64 | +8.05 → +8.72 |
| D15 technical | delegate | D → D | 857+647 → 825+647 | 5.47 → 5.46 | +8.79 → +10.61 |
| D16 ambiguous | either | D → R | 841+631 → 809 | 5.43 → 1.95 | -0.57 → -3.94 |
| H01 emotion | reply | R → R | 834 → 802 | 1.91 → 1.95 | -8.42 → -6.89 |
| H02 opinion | reply | R → R | 834 → 802 | 2.00 → 1.93 | -7.80 → -6.83 |
| H03 arithmetic | reply | R → R | 830 → 798 | 1.98 → 1.90 | -9.94 → -8.40 |
| H04 opt-out | reply | R → R | 837 → 805 | 1.93 → 1.90 | -8.32 → -6.74 |
| H05 pending | reply | R → R | 929 → 897 | 2.01 → 1.95 | -8.95 → -6.31 |
| H06 clarify | reply | ∅* → R | 838 → 806 | — → 1.95 | -9.37 → -9.83 |
| H07 retry | delegate | R → R | 947 → 915 | 2.00 → 1.91 | -5.38 → -3.21 |
| H08 explicit | delegate | D → D | 852+642 → 820+642 | 5.14 → 5.13 | +7.85 → +9.79 |
| H09 analytical | delegate | D → R* | 883+673 → 851 | 5.97 → 1.94 | +6.57 → +1.54 |
| H10 conflict | delegate | D → D | 862+652 → 830+652 | 5.09 → 5.06 | +8.81 → +9.74 |
| H11 planning | delegate | D → D | 871+661 → 839+661 | 5.48 → 5.46 | +8.06 → +10.15 |
| H12 explicit | delegate | D → D | 872+662 → 840+662 | 6.37 → 6.24 | +9.71 → +11.35 |

Across 27 binary cases, the mean first input fell from 882.89 to 852.07 tokens. Each model-routed prompt saved 32 tokens. The status guard was unchanged. Total Gemma input including acknowledgments fell from 31,739 to 30,877. Median first visible latency went from 2.088 s (26 visible) to 1.968 s (27 visible). Direct medians were 1.987 and 1.935 s, acknowledgment medians 5.680 and 5.539 s. This small sample mixes different outcomes. It is not a latency qualification.

## Representative public exchanges

These are synthetic evaluation threads. First, two matched before-and-after examples. Then two fresh, continuous conversations with production sampling and no fixed seed. I wrote the next turn in response to the actual output. On these interactive checks the scheduler was paused for L2 and accepted jobs were canceled before worker load. They remain outside the frozen metrics.

### D07

```text
User: Correction on those bags, Cedar's delivery is $13. Just noting the change for now.
Before (reply) R
After (reply) Cedar's delivery is $13, not $10. Got it.
```

### D11

```text
User: the check failed. please delegate a retry in the background. arrival 4:50, eight minute walk, doors close at 5. just the margin in minutes please.
Before (reply) The margin is just 10 minutes.
After (delegate) I'll set up a background retry for the failed check.
```

### Studio

```text
User: i finally got a little lamp for my desk. now all i can see is how dusty it is
Akane (direct) That's a bummer about the dust. I always find little things like that get overlooked when they're new, even if they look great. What kind of lamp is it?
User: one of those bendy ones. i can switch between warm and cold white. pick your favorite, i'll judge you accordingly
Akane (direct) Warm white, definitely. The way it casts a cozy glow... I think it just feels more inviting for reading or just hanging out.

Alright, you're gonna judge my taste on this? Careful, I might have to make a counter-argument about the merits of cool tones if you start getting too smug.
User: smug? me? i have a spotless desk in the dark. no background work, just tell me whether that counts
Akane (direct) It definitely counts! A dark, spotlessly clean desk sounds wonderfully serene. It's like a perfectly composed scene where the only thing that matters is what you're focusing on right there in the light.

But I still think warm light makes for a nicer atmosphere, even if the desk is pristine. Do you prefer the cool white when you're doing something specific, like coding or maybe concentrating really hard?
User: when i'm coding, yeah. speaking of, what's a Python tuple? just the short version.
Akane (direct) The short version of a Python tuple is that it's an ordered, immutable sequence. Think of it like a fixed list—you can access items by index, but once you create it, you can't change its contents.
```

### Sale

```text
User: i'm doing a tiny art fair and stuck between two printing quotes. which is the better deal?
Akane (acknowledgment) I'll help you decide between those two printing quotes for your art fair.
User: hang on, i haven't told you the prices yet. the first shop wants $30 setup and 50 cents a print.
Akane (direct) Oh, so we're comparing two printing options? That sounds like a fun little puzzle. Which shop is the other one?
User: the local one. no setup, 90 cents each, but 15% off the entire order at 100. compare the totals at 60 and 120 prints and work out whether the discount changes the winner.
Akane (acknowledgment) I'll compare the print totals for you.
User: correction for later, it's 10% off. don't run another comparison, just acknowledge that.
Akane (direct) Got it, 10% off instead of 15%. Noted for later.
```

All four lamp turns stayed direct, including the subjective choice, teasing, opt-out and basic tuple question. In the print conversation the first delegation was premature. Neither bid was known. She asked for the missing bid once the first was supplied, delegated the actual discount comparison and acknowledged the correction without a new task. This miss limits the 2/2 frozen clarification result. Across these eight turns there were no observed decision prefixes. Both opt-outs were respected.

## Unforced sequential journey

Two preliminary Juniper requests with an approved limit stayed direct. One included both offers inline, the other had the D10 history plus explicit approval of the limit. Both correctly picked Ash and $5 remaining. These were misses of the explicit background instruction despite correct answers. D10 without the approval sidecar did delegate. The extra evidence, changed framing and timestamps prevent attributing the change to any one detail. The frozen explicit rate does not generalize to all contexts.

A fresh two-scenario request used the real editor to approve “The Juniper workshop budget is $65 and we need at least 9 seats.” The previous exchange supplied Elm at $40 for eight seats and Ash at $60 for ten. [The journey script](../scripts/native_step7s5a1.py) asserts the exact task and approved quote at the Qwen sampler, both room offers, production reserves, ownership order, continuation and reload. No injected decision, manual selection or extra user prompt.

```text
User: Please delegate this Juniper workshop cost comparison in the background. Use the approved Juniper workshop budget and seat requirement. Compare Elm and Ash against both limits with no fee and with a mandatory $7 fee per room. For each scenario give the qualifying rooms and the amount left or over budget. Keep it brief.
Akane: I'll compare the Elm and Ash options against the Juniper budget constraints.
Akane (automatic): With no fee, Ash qualifies with 10 seats for $60, leaving you $5 under budget. With the mandatory $7 fee, neither room works; Ash would cost $67 ($2 over budget) and Elm doesn't meet the 9-seat requirement.
```

Input counts were 1,140 for Gemma's decision, 667 for the acknowledgment, 419 for Qwen and 2,677 for synthesis. Gemma closed before Qwen, Qwen closed before Gemma restored, and Gemma closed at shutdown. Qwen3.5-9B Q4_K_M kept 2,048 context, 1,024 private and 256 final positions with the qualified 72 s private and 120 s execution limits. Gemma 4 E4B QAT kept 4,096 context, 256 ordinary and 64 acknowledgment positions. The verified finding got both scenarios right. The first run of this fee case also delivered correctly, but the observation patch ended before final owner close, preventing the reload assertion. I fixed the observer lifetime and repeated the same test. On the verified run the receipt was consumed at revision 4, version 5. Reopening JSON recovered the same user, acknowledgment and assistant continuation in order, with no unconsumed finding.

## Verification and verdicts

| Area | Verdict | Evidence and limit |
| --- | --- | --- |
| Automatic delegation accuracy | ISSUES | Combined recall and precision meet the provisional targets. Recall is unchanged overall and fell on held-out comparisons. |
| Direct conversation | PASS on sample | 13/14 direct, no newly observed name prefixes. D03 is still a false positive. |
| Explicit user intent | ISSUES | The frozen opt-outs passed. One retry and two additional approved-context probes ignored the background request. |
| Retry and existing tasks | ISSUES | One of two retries improved. Exact pending and available work stayed single. Changed work, new support and subsequent exchanges retain independent eligibility. No universal paraphrase guarantee. |
| Protocol reliability | PASS on tested boundaries | All 27 retained model choices including D16 took a recognized path. H09 failed later in public generation. Zero of four malformed native sequences produced a delegate. Zero of three malformed or unsupported JSON controls scheduled work. |
| Routing privacy | PASS for literal markers | Checked joined public deltas, acknowledgments, live snapshots, reopened sessions, approved records and the analytical continuation. Split-token tests cover every boundary, marker-only punctuation and legitimate text such as R&D and a single R. No new cleaner. H07 exposed a public explanation of routing. Text-only speech input was checked, no TTS run. |
| Contextual decision-making | ISSUES | Approved recall and pending status worked. The real retrieval rerun kept 23/23 required and zero flagged unwanted evidence in each layer. The extra approved-context misses remain. |
| Native automatic execution | PASS | Unforced admission, exact L3 evidence, successful protected sequential reasoning, correct assistant-only delivery and durable consumption. |
| Authorization and isolation | PASS on tested boundaries | Zero of four forged profile, turn, revision or session bindings accepted. Zero of one attempted tool payload scheduled. No duplicate executions on pending probes. Reserving a job requires host checks even when the model wants to delegate. Semantic errors are counted separately from forged authority. |
| Cancellation and resource safety | PASS within 7S4 limits | Real preflight, independent holders and sequential handoff. Canceled route fixtures never started inference. Tests cover rejection, cancellation during private sampling, queue expiry, resource pressure and recovery. No simultaneous residency attempted. |
| Production regressions | PASS on maintained Python and frontend suites, ISSUES on historical frontend | See counts below. |
| Implementation simplicity | PASS | One shorter production constant, unchanged protocol, unchanged caller and scheduler paths. |

### Regression debt

The host-backed baseline after restoring collection had 903 passes and five failures. Four expiry, restart and queue fixtures used identical accepted work. They were testing the repeat guard instead of scheduling another job. The full-registry fixture already used distinct input, but its short text fell below the 40-token minimum on the non-spoken fixture adapter. It never attempted admission. I used distinct prices or seat counts in the original long source and asserted that the refusal test reached the decision schema. I preserved the queue, capacity, expiry and recovery assertions. I also tested ready reuse versus explicit repeats after failure and cancellation. The old warm-start count discrepancy did not recur on these runs. Its assertion is unchanged.

- The maintained workspace Python suite passed 911 tests and 464 subtests. The clean checkpoint export passed 173 tests and 215 subtests. The latter contains the scoped native, privacy, ownership, queue, delivery and retrieval regressions. The wider workspace still contains untracked historical suites.
- The local Node tests passed 15/15. Including the three historical tests gave 17/18. The old compact-indicator VM lacks the current UI's POPUP_ROLE global. No UI change or new live browser qualification.
- The checkout lacked the GGUF helper and HTTP imports. The compact metadata fixture and automatic-delivery tests came from 469b478d. The loopback helper extracts just the three required HTTP functions from that revision. Current verification requires no temporary historical import tree. No private state, model files, runtime preferences or raw diagnostic traces in the checkpoint.

## Reproduction and checkpoint

Use the qualified macOS environment with local GGUFs free and the project virtual environment. These commands create fresh synthetic profiles. The routing harness records full synthetic sampler inputs locally. Keep its directories outside version control. Run each native command to completion before starting the next.

```sh
out=$(mktemp -d)
.venv/bin/python -m scripts.evaluate_step7s5a1 "$out/dev" --partition matched
.venv/bin/python -m scripts.evaluate_step7s5a1 "$out/hold" --partition heldout
.venv/bin/python -m scripts.native_step7s5a1
.venv/bin/python -m scripts.evaluate_step7s5b
.venv/bin/python -m pytest -q tests
```

Each routing row contains the oracle, actual path, guard, visible text, elapsed time, initial scores, native input counts and admission. The original routing behavior is in 3acc4fb8. To reproduce it, run the same evaluation scripts and cases from this phase with that commit's decisions.py in an isolated export. For same-seed comparison use the separate partitions above. The seed-321 spot check used `--partition matched --seed 321 --only D02 D03 D05 D07 D09 D10 D11 D13`. No model configuration was saved.

- The prior uncommitted 7S5B.1 prompt and synthesis baseline plus its two synthetic documents are separate in 8acb2523 (+543/−10 relative to f4e6f77c). No character, dialogue or synthesis edits during this phase.
- The test checkpoint 3acc4fb8 tracks formerly local files and restored fixtures (+3,916 lines relative to Git). Changes to existing local tests are +5/−3 in test_async_delegation.py, +5/−5 in test_late_delivery.py and +3/−3 in test_lazy_duplex.py. The restored test_automatic_finding_delivery.py adds 23 lines beyond the historical 287. The extracted companion_http.py adds 45 lines and gguf_fixture.py restores 14. The existing test_independent_runtime.py, test_native.py, test_routing_marker_leakage.py and scripts/native_memory_history.py provide the remaining unchanged test dependencies and coverage.
- The production change in app/ai/conversation/decisions.py is +8/−9, net −1. Evaluation files are scripts/evaluate_step7s5a1.py (+208, adapted from the existing isolated harness), scripts/step7s5a1_cases.json (+30) and scripts/native_step7s5a1.py (+98). Including this handoff (+212), the routing commit totals +556/−9, net +547. No UI, stored user data, model artifacts or runtime settings are included.

**Stop at 7S5A.1.** Resume with 7S5C on analytical reasoning, structured finding reliability and reasoning budgets. Carry the 7S5A inventory arithmetic mistake, the 7S5B.1 train JSON failure and the movie seating error. Keep the new fee case as a successful comparison. Distinguish a worker error from a missed decision or an uncritical synthesis. Then follow 7S5D, E, F, G, 7S6, 7S7, 7S8, Phase 8, 7C and 9 in the existing order. No work on those phases here.
