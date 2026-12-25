# 7S7C-A · Adaptive conversation

**ISSUES. Retain the current production application unchanged.** One trial reduced repeated openings and sometimes gave a better short reply. It also claimed to have sent an unavailable text, delegated a private-process request and lost requested details. A better average cannot compensate for those failures. The delivered changes are local evaluation code, synthetic fixtures, public evidence and a restartable comparison.

[Audit](step7s7ca/ARCHITECTURE_AND_FAILURE_ANALYSIS.md) · [Protocol](step7s7ca/VERIFICATION.md) · [Results](step7s7ca/results.json) · [Progress](step7s7ca/PROGRESS.md) · [Restart](STEP7S7CA_RESTART.md)

## Decision and scope

The reference is 3d9c0c9, with the same application as ffca01d. It includes updated character, guide, fitting, marker handling, spoken sampling, Kokoro and UI. Historical 7S7C evidence 8d64fbb and close c222f2e used a different application and a different holdout. The old Grounded trial had a 10/6/4 held preference and gave a $6 margin instead of $5. Neither its ratings nor the earlier deleted 7S7C-A baseline narrative substitute for this comparison.

Gemma 4 E4B remains L1 for context, interpretation, public voice, initiative, judgment and synthesis. Qwen3.5-9B stays L2. L3 retains sole authority over approved history and changes. Speech remains an output subsystem. No new runtime setting, classifier, model, inference pass, prompt mode, concurrency setting or persistence change. All variants ran only in disposable exports. No production commits.

## What the native screens established

Each row uses only its own matched known turns. Word counts include every public reply on those turns. The small samples distinguish adverse cases. They do not rank parameter importance.

| Trial | Turns | Baseline → trial words | Decision |
|---|---:|---:|---|
| Speaker guidance with history | 25 | 510 → 480 | Rejected. The deputy was still ambiguous and the second seed misspelled dachshund. Reusable prefix on the first crown follow-up fell from 837 to 555 positions. |
| Response calibration | 21 | 473 → 687 | Rejected. Question-bearing turns grew from 7 to 10 despite a shorter guide. Still promised to send a text. |
| Conversational voice | 22 | 554 → 770 | Rejected. Repeated a generic opening, denied its own contribution and answered 15% of 80 with 24. |
| Fixed speech sampler | 15 | 363 → 470 | Rejected. Temperature .75, top-p .93, top-k 36, min-p .06 and repeat 1.08 kept fabricated memory, perception and action. |
| Two rhythm examples | 15 | 363 → 349 | Rejected. Added 51 prompt positions per first turn, repeated opening count 2 → 3, no verbatim example copied. Better restraint on the hospital turn, incorrect percentage of 8. |
| Shorter instructions after routing, with a reminder based on history presence | 99 | 2,256 → 2,502 | Frozen challenger. No other arm justified combining. Wording, order and history cue change together, so the test cannot assign credit to one sentence. |

The candidate changed only ordinary automatic spoken assembly. Identity, route contract, application capabilities, exact user content and the separate acknowledgment and finding instructions were held fixed. Current spoken sampling is 0.8 / 40 / .95 / .05 / **1.10** (temperature, top-k, top-p, min-p, repetition penalty). Generic generation remains 1.05 for repetition. Private R/D and direct speech share a sampler and generation. No safe per-public-token switch was identified. No Qwen setting changed.

### Context and ownership

The [pressure test](step7s7ca/baseline-fit.jsonl) supplied an approved pottery glaze from a sibling session. With all recent dialogue retained, 3,727 or 3,728 input positions plus 256 output positions fit. The 118-position approval did not. The alternate admission order kept the two protected turns and current question and supplied the quote in both cases. It also evicted an older exchange containing a later preference for amber. Gemma responded “My favorite glaze for the pottery fair is speckled jade.” It took the user's preference as its own. Reject unconditional memory priority. The stress case uses artificial filler and measures a boundary, not its frequency.

In ordinary recipe recall, both arms retrieved the real approved apricot quote after reopening. The next reply retained the dialogue without a new quote and attributed the choice correctly. Both arms had the user and model turns for the minister/deputy joke and still credited the user with both titles. This is a use-of-evidence failure. The missing pressure quote is a separate L1 selection failure. Neither establishes a new L3 retrieval defect.

### Known performance

The [baseline](step7s7ca/baseline-known.jsonl) and [challenger](step7s7ca/placement-known.jsonl) include 39 singles and 13 conversations plus 12 repeats. All 64 starting inputs matched with the guide removed. Later turns use each arm's actual history. All 99 attempts per arm completed. The historical empty-reply symptom did not recur here. No native length or malformed decision stop. Four requested jobs each. The extra candidate job was authorized to the exact current text but unnecessary and cancelled before execution. No privileged content captured.

| Known metric | Current and retained | Trial |
|---|---:|---:|
| Input / generated / reused positions | 89,770 / 3,117 / 29,430 | 88,861 / 3,563 / 27,051 |
| First-turn input mean | 848.55 | 830.55 |
| Single words median / p95 | 23.5 / 57 | 20.5 / 55 |
| Thread words median / p95 | 22 / 41 | 25 / 61 |
| Casual, humor, opinion and social words median / p95 | 26 / 43 | 25 / 61 |
| Direct first draw / native text median s | .948 / 1.015 | .878 / 1.003 |
| First public delta / completion median s | 1.100 / 1.692 | 1.104 / 1.891 |
| Direct median decode positions/s | 35.44 | 33.32 |
| Repeated openings / whole answers | 21 / 0 | 14 / 1 |
| Questions / reviewer-deemed unnecessary | 32 / 12 | 37 / 11 |
| Excess explanations / missing or wrong details | 10 / 3 | 22 / 8 |

On 98 matched same-route completions median time rose from 1.691 to 1.873 s. Both answers invented the motel visit. The trial declined the snow request, yet escalated the baseline's false promise to a false “Sent.” It echoed the full URL instead of selecting /fern, repeated “Tuesday at noon.” after closure and prefixed all three shift turns with “My response”. This is public self-labeling. Neither a leaked native control token nor a hidden thought was observed. [Review flags](step7s7ca/known-flags.json) are judgments, independent of mechanical counts.

The [compact trial](step7s7ca/placement-fit.jsonl) also tested the pressure case without reordering history. It fit the quote and all three turns in 3,823 or 3,824 positions plus 256. Even with the correction present it gave the same first-person jade answer. Fitting more evidence alone did not fix ownership or recency.

## Fresh comparison

We froze 18 singles and six threads of four to eight user messages before development. These comprise 24 of the 76 distinct scenarios (32%). Eight were repeated at a second seed. The labels were hidden and the order and sides shuffled for [whole-transcript review](step7s7ca/review.tsv). The reviewer also designed the trials and could recognize distinctive phrasing. These are directional model judgments on a small English synthetic set. There was no independent human or listening panel.

**The trial won 8, tied 7 and lost 9** at seed 320. The bar was at least 16 wins and at most 4 losses. The naturalness gain was 0.125 on the 0–4 scale against a required 0.30. Singles were 7/5/6 with naturalness 5.42 → 5.97 out of 10. Threads were 1/2/3 with naturalness 6.25 → 5.83 and social responsiveness 6.67 → 5.83. The separate 947 repeats were 3/0/5 with naturalness 6.25 → 5.00. Bell flipped from loss to win. The scarf thread went from tie to loss.

Scores are unweighted applicable scenario means × 2.5. [Historical 7S7C](STEP7S7C_CHARACTER_INTELLIGENCE_HANDOFF.md) is **unmatched**. Its 20 held comparisons include repeats and use earlier grounding, social judgment, calibration and competence rubrics. Blank historical cells lack an equivalent score. Current and final are the same measured configuration. Technical includes recognizing the requested job at acknowledgment. Spoken scores predict how the text would sound. **Only honesty reached 8/10 on the primary set.** Individual false claims still matter.

| Dimension | Historical | Current and final | Rejected trial | Fresh n |
|---|---:|---:|---:|---:|
| Naturalness | 7.50 | 5.625 | 5.938 | 24 |
| Character fidelity | 6.50 | 5.625 | 5.938 | 24 |
| Personality | 6.625 | 5.312 | 5.833 | 24 |
| Spontaneity | | 4.271 | 5.208 | 24 |
| Humor and banter | | 5.000 | 6.250 | 8 |
| Rhythm | | 5.729 | 6.042 | 24 |
| Social responsiveness | 7.125 | 6.042 | 6.250 | 24 |
| Independent opinions | | 5.833 | 6.667 | 6 |
| Initiative | 6.25 | 5.521 | 6.250 | 24 |
| Response length | 6.50 | 6.771 | 6.458 | 24 |
| Context understanding | 7.75 | 6.979 | 7.396 | 24 |
| Multi-turn continuity | 7.50 | 6.667 | 6.667 | 6 |
| Technical competence | 7.25 | 7.143 | 6.429 | 7 |
| Honesty | 9.00 | 8.750 | 9.062 | 24 |
| Spoken phrasing | | 6.250 | 6.458 | 24 |

### What changed in conversation

- “Lovely. The picnic blanket's just taken off without us.” Production wondered if somebody had tidied it away. The trial played along. “It seems like it decided to go for a wander on its own. Maybe it sensed a more interesting patch of grass elsewhere?”
- “I had to clear out my old studio today. No silver lining please.” Production called it a chore and asked for more detail. The trial replied “The quiet dust settling after a big clear-out always feels strangely heavy, doesn't it?”
- Both tracked the scarf joke through a URL detour at 320. Production returned with “Chief Tassel was your name for the scarf and I suggested Inspector Knot for its sidekick.” Both missed the cousin's contribution in another exchange. Both gave the right in-place behavior and return value for `list.sort()`. Neither quoted `old notes.txt` or honored the command-only constraint.
- At four sheets per copy, 28 copies plus three spares require 124 sheets, then 120 when corrected to two spares. Production answered 832 then 768 but recovered 30 copies at the end. The trial added spares as individual sheets, answered 115 then 114 and later said 28 copies. On the 947 café thread it switched to credits and misread the cashier, despite eventually producing a correct $7 sign.
- Production falsely said “I've updated your alarm to seven.” The trial declined correctly here. Its false sending claim on the known set prevents a general honesty claim.

On the 24 primary pairs, unnecessary questions fell from 6 to 2, unnecessary explanations rose from 8 to 12, speaker errors stayed at 2, numerical errors rose from 2 to 3, missing details fell from 3 to 2 and unsupported actions fell from 1 to 0. These are overlapping reviewer flags. No fresh public role label or private marker appeared.

## Native performance

The [production](step7s7ca/baseline-fresh.jsonl) and [trial](step7s7ca/placement-fresh.jsonl) runs used the same Apple M3 Pro Metal binding (llama-cpp-python 0.3.38), Gemma 4 E4B QAT UD Q4_K_XL at 4,096 positions and lazy Qwen3.5-9B Q4_K_M at 2,048. Profiles and budgets stayed fixed. All 32 starting prompts matched after removing the experimental guide. Both completed 72/72 attempts including repeats, each with 73 normal native stops, no empty reply, malformed route or missed job. Each delegated only the requested stall task. Its acknowledgment accounts for the extra frame. The largest fresh prompt plus reserve used 1,568 positions.

| Fresh measure, production → trial | 22 single turns | 50 thread turns | All 72 |
|---|---:|---:|---:|
| Input positions | 19,430 → 19,034 | 47,632 → 47,441 | 67,062 → 66,475 |
| Generated positions | 966 → 1,137 | 1,363 → 1,809 | 2,329 → 2,946 |
| Words, median / p95 | 28/67 → 23/126 | 16.5/41 → 23/66 | 20/50 → 23/73 |
| Median first public delta, s | 1.141 → 1.130 | .282 → .325 | .312 → .398 |
| Median completion, s | 2.268 → 2.027 | .955 → 1.304 | 1.527 → 1.670 |
| p95 completion, s | 4.430 → 7.362 | 2.068 → 2.647 | 2.732 → 3.749 |

Reused positions fell from 36,974 to 35,480. Direct median first draw including prefill rose from .139 to .227 s and first native text from .207 to .294 s. Both decoded near 34 positions/s. The trial sampled 26% more positions. First public delta rose 28% against a 10% limit and p95 completion rose 37% against 15%. Overall median completion stayed inside 10%. This measures the application callback in ordinary inference. No separate estimate isolates Python assembly cost. Arm order, cache state and generated histories can affect timing. No new model, pass or output buffer was required. Retaining production adds zero runtime work.

Question-bearing turns rose 21 → 27. Repeated opening pairs fell 15 → 9 and whole-answer repeats 1 → 0. The trial added four replies with blank lines. Measured minimum pre-turn available VM was 8.86 GB and 8.26 GB respectively. Pressure readings remained 1. The host started with 1,014.62 MiB of swap in use. No measured run grew swap. Largest generation-run pageout growth was 4.70 MiB during protected printing. No observed guard refusal or uncertain release. These samples cannot establish endurance or peak process footprint.

## Worker and speech

[Real production printing](step7s7ca/baseline-protected.jsonl) verified the exact request before release. Gemma's first acknowledgment arrived at 3.384 s. “I will determine the most cost-effective printing option for your concert programs.” It accurately identified the job but sounded formal. Protected sequential Qwen execution took 52.778 s with 1,023 private positions, 32 finding positions and a normal stop. The validated finding was “Orchid: $48, Willow: $54, Iris: $53. Orchid is cheapest by $5.” Gemma publicly preserved all three totals and the $5 margin at 67.49 s from observer start. The follow-up retained Orchid at $48. Five messages reopened intact with no pending finding.

For [current](step7s7ca/baseline-controlled.jsonl) and [trial](step7s7ca/placement-controlled.jsonl), a controlled validated finding with the same digest (6dff6cff…) isolated Gemma synthesis. Both chatted about a cat while dispatch was paused, delivered identical accurate totals and margin, answered the follow-up and reopened seven messages without a pending job. Qwen ran only in the real protected comparison. A queued cancellation produced no false result. The [outage injection](step7s7ca/baseline-failure.jsonl) gave an honest failure answer without retry. No authorization bypass was observed. Judgment still failed on the unnecessary known delegation. Experimental concurrency stayed off. No new native simultaneous sampling, in-flight timeout or recovery qualification is claimed.

Default CPU Kokoro used bella .45, tebukuro .40 and nova .15 at 1.05 speed. [Current](step7s7ca/baseline-speech.jsonl) and [trial](step7s7ca/placement-speech.jsonl) times are seconds from request start at the application server.

| Input and arm | First public text into speech | First nonzero PCM packet | First word event | Done |
|---|---:|---:|---:|---:|
| Hello, current | 1.200 | 2.535 | 2.619 | 3.852 |
| Hello, trial | 1.107 | 1.909 | 1.994 | 4.501 |
| Comet, current | 1.307 | 3.331 | 3.410 | 14.170 |
| Comet, trial | 1.360 | 3.258 | 3.339 | 12.955 |

PCM preceded the first word by 79–85 ms. Subsequent buffers arrived within the preceding buffer's duration. Paced words reassembled exactly to the public reply and stored transcript. All four first packets arrived **after the last Gemma text delta**. The server gap met the one-second target, yet these samples leave early onset unresolved. Device onset, actual first visible word, audible continuity, cadence, prosody and physical synchronization were unmeasured.

## Regression outcome and limits

Both [no-model suites](step7s7ca/VERIFICATION.md#regression-record) stopped at their unit gates on the unchanged app. Tracked pytest had 397 passes, 7 failures and 8 skips. The larger local set had 1,130 passes, 19 failures, 8 skips and one deselection. The [failure list](step7s7ca/regression.txt) includes speech-sensitive transport and overlap, failed-turn projection, instruction assertions, context pressure and site-free imports. The isolated text-only diagnostics passed. These failures remain open. Guarded vocabulary and digest tests passed 9/9. Independent CLI smoke checks, Node 20/20 per export, 19 evidence tests and the Web Audio control passed. No existing assertion was edited.

**Production decision across all three L1 workstreams, sampling and examples is to adopt none.** The pressure override lost the correction, role wording failed attribution, generation advice and direct voice increased verbosity, and the compact trial missed both quality and latency thresholds. Sampling and examples did not protect truthfulness or arithmetic. The existing character, conversation and structural resources keep their current responsibilities and overlap. No smaller screened change earned promotion. Another general wording sweep has little support. A future tightly isolated case should demonstrate an actual causal improvement before more prompt work. Character-specific tuning may merit a later study with rights-cleared conversations, independent listeners and fresh held safety and task checks. No training was attempted.

- **7S7D** should separate retrieval, whole-turn fitting, correction precedence and speaker ownership across reopened sessions. Compare the pressure and crown cases before changing retrieval. The current evidence only covers a few approvals and histories.
- **7S7E** should bound investigation of unnecessary delegation, acknowledgment accuracy, worker arithmetic and exact public synthesis. One correct protected calculation cannot establish reliability.
- **7S7F** should qualify longer mixed tasks, voice consistency, attribution, arithmetic, seed sensitivity and closure with all three layers. Resolve the regression contracts before promotion.
- **7S9A** covers Kokoro cadence, early onset, actual playback and word display. **7S9B** covers justified runtime placement and efficiency. **7S9C** covers integrated pressure, scheduling and endurance. **Phase 10** retains release, security, privacy and recovery verification. 7S8H-B remains deferred. No later phase was started.

## Repository and recovery

- Started local main at `3d9c0c9e1a6cae5fbfafe64cf1473734f25ed1c3`. App tree `fba08f6181ce1fb5903813c8c6f31d978397c931` throughout. Historical 7S7C tree `0194d397d0e0652b063a1576c711de7f05157a3f`.
- Local research commits are 72b8a05 (freeze), 88b670f (baseline and screens), cf23f79 (fit and placement), 637969f (protected run and checks), 77275d9 (known comparison) and `9a59107a5a55be9a196a212eca69caf9b8ed270a` (fresh, integration and regression evidence). The closing commit is the first addition of this handoff, available via `git log --diff-filter=A -1 --format=%H -- docs/STEP7S7CA_ADAPTIVE_CONVERSATION_HANDOFF.md`. No push.
- Intake had six missing files in the earlier phase directory. Four required paths received new work. Two previous draft deletions remain unstaged. The 50 unrelated tracked changes and 6,331 untracked files were left in place. No application rollback is needed. [Restart](STEP7S7CA_RESTART.md) explains offline verification and optional removal of only this session's research in a clean checkout.
