# 7S5B.1 · Natural conversation

**Partial improvement.** The retained prompt mostly helped presentation and some callbacks. Technical consistency, independent judgment and emotional timing remain unreliable. The [full conversation log](STEP7S5B1_CONVERSATIONS.md) includes failed turns, rejected drafts and both sides of every exchange. All scenarios were invented for evaluation.

## Starting point and method

I used the local edits present after 7S5B (f4e6f77c), the [7S5B handoff](STEP7S5B_CONTEXTUAL_RETRIEVAL_HANDOFF.md) and the available 7S5A draft. The checkout lacked a final 7S5A handoff. The baseline below uses the user's edited Markdown, so a diff against HEAD alone gives the wrong change size.

I took the user side in live NextCompanion conversations, choosing each next turn after reading the reply. The greeting, snack recall, Python distinction and movie problem give points of comparison. Other dialogue varies, including the responses to mistakes. Sampling was stochastic. The counts describe these conversations only.

- Gemma 4 E4B QAT ran locally through llama.cpp on Metal with thinking off, temperature 0.8, top-k 40, top-p 0.95, min-p 0.05 and repetition penalty 1.05. Context was 4,096 tokens with 256 for replies and 64 for acknowledgments.
- Automatic and asynchronous delegation stayed enabled. Qwen3.5-9B Q4_K_M used the configured deliberate worker with a 2,048-token context, up to 1,024 private reasoning tokens and 256 final tokens. I used lazy, protected sequential loading with host memory and model-holder checks. No simultaneous-residency or latency claim.
- I used disposable data roots and the real editor to approve snack statements. For ordinary chat the evaluation harness paused background execution and canceled unwanted tasks after observing the actual route. Analytical requests let the scheduler proceed normally. No route was forced. The harness recorded native input text and token counts at the sampler boundary, without changing generation.
- Normal replies and acknowledgments were compared with concatenated public stream deltas and the session snapshot. Automatic delivery was checked separately in the session continuation and task state. The driver read the last visible message on failed delivery, which was still the acknowledgment. The log counts it once.

## Production changes

- In `character.md` I kept the calm, bright, independent personality, understated mischief, interest in clever fixes and comfort with silence. The avatar section is byte-identical. I moved turn-taking out of identity and made the VTuber influence a trait, without imitating a performer.
- In `conversation.md` I removed the question quota, lists of example endings and repeated instructions to stop. A brief reaction can be a complete turn. The opening now makes the spoken-text boundary explicit. The guidance keeps room for real curiosity, disagreement, specific emotional responses, corrections and detailed help.
- I inspected full Gemma inputs for ordinary routing, approved recall, acknowledgment and delivery, plus the worker's attributed dialogue. The rendered delivery told Gemma to evaluate a fallible finding and also to keep its conclusion. I removed the latter instruction from `gemma.py` and shortened the shared finding guidance in `interaction.py` to check constraints, speak plainly and retain decisive details. The application still distinguishes a continuation from a new request.
- The normal runtime owns capability and action limits. The decision protocol owns routing and current-user authorization. L3 supplies attributed evidence. No changes to those paths, output processing, retrieval, scheduling, model budgets or inference count. No transcript text entered production prompts.

## Listening across turns

**Baseline.** All six late-night replies began with a speaker label. When teased about selling a stapler, Akane defended the principle of mechanical sound. She liked mechanical keyboards until the user objected, then called office noise the “primary constraint” and repeated “silence wins, no contest.” The canceled movie conversation was gentler but explained what making popcorn signified to the person who had made it. The final salt-and-vinegar callback worked.

**Drafts.** The first cut reduced the opening to 816 tokens but put a question mark in all four guitar replies. Even a joke about being interviewed elicited more questions. In another draft the matched stapler exchange sounded more playful, but Gemma delegated a keyboard preference, called a bereavement-related moment a “little hiccup” and failed to complete the last turn. Both drafts were discarded. Their complete threads remain in the log.

**Retained revision.** In the dryer exchange, a rebellious sock became a running joke and a reason to pick a white shirt for a date. The resulting “residual dye transfer” callback was specific to the exchange. “Accidental sartorial blending” and repeated “a certain” still sounded mannered. On the train she offered a window-seat preference after endorsing the user's aisle argument, then riffed on suspicious cows. This was more responsive to teasing than the stapler defense. It took prompting to elicit her own choice. She still often mirrors the last opinion, and some of the humor leans on artificial references to data or an internal clock. Neither sample showed habitual user-name repetition or a recurring explanation of the routing architecture.

**Emotional timing.** She noticed how much the forgotten gig mattered once the brother's absence was explicit, but drifted into unsolicited wording advice, produced “I don'm” and described the significance of the song back to the user. The opening also shifted attention to the quality of the set. There is no convincing improvement in emotional sensitivity. These exchanges need more work in 7S7.

**Continuity and technical accuracy.** In the baseline, chips at a coding desk became computer parts. The three longer prompts lacked the approved snack quote, so the early misses cannot be attributed solely to voice. The short question brought it back. With the retained prompt and an approved movie-night preference in a different thread, the same short question got “Salt and vinegar, if I recall correctly.” This shows natural use when evidence is present. It does not establish better retrieval. The same-session “That's a consistent preference” remained stiff.

Both runs gave a misleading yes to the Python rebinding question. In the revision an executable example elicited a substantially correct explanation with a misleading aside about defaults. The next one-line prediction for `xs.clear()` was wrong until challenged. I verified in Python that local rebinding leaves the caller's list at `[1]` and in-place clearing changes it to `[]`. Gemma also unnecessarily delegated a familiar Python question. An acknowledgment alone was insufficient, and the harness canceled this task before worker load.

## Background results and recovery

- **Movie night.** Both versions missed the first explicit background request. Both delegated on a follow-up. The baseline direct answer invented seating capacity. On automatic delivery it correctly ruled out the small room for nine and computed the large room at $91, $1 over budget. It discussed eight instead of seven. On follow-up it correctly compared $69 and $85 for seven, saving $16.
- **Same problem, revised.** The first direct reply had better arithmetic but treated the hard budget as flexible. Qwen then incorrectly marked eight seats sufficient for nine. Gemma hit its 256-token ceiling twice, on the initial delivery and a normal restart. The stored finding survived, with no partial public answer. After the delivery instruction edit, a second restart consumed that same finding without rerunning Qwen. The result was shorter but report-like, and it repeated the seating mistake. Neither room qualifies for nine under $90. When challenged she entertained floor seating. Once the user ruled it out and raised the budget to $91, she correctly identified the large room, ten seats and $27 in snacks. The changed wording and stochastic retry cannot be separated as causes of completion.
- **Train.** Qwen's output contained an invalid JSON control character. No analytical reply was delivered. A user-requested retry stayed on L1, which invented 4:37 and a 13-minute margin. After correction it gave the right walk interval of 4:50–4:58 before 5:00 doors. The user supplied the two-minute margin. The conversation then picked up the earlier cow joke. There was no real clock observation.
- **Paper stars.** A fresh delegation with the final guidance completed without a restart. The worker and Gemma got five sheets, 30 new stars and two extras right. The delivery repeated the setup before the answer, but used conversational prose. She picked blue for one spare because of her ribbon, conceded gold at the first objection and correctly tracked that making one of each used both extras. This was the clearest transition from calculation back to play.

## Measurements

The retained sample combines the two runs of the same character and conversation files. The delivery wording changed during the second movie recovery. Counts include completed acknowledgments and automatic replies once each, excluding discarded drafts, failed attempts and worker payloads. Words are whitespace-delimited. Question marks include rhetorical questions.

| Observed behavior | Local baseline | Retained revision |
| --- | ---: | ---: |
| Threads / user turns / public replies | 4 / 22 / 23 | 6 / 34 / 36 |
| Replies starting with Akane | 8 / 23 | 0 / 36 |
| Replies containing a question mark | 8 / 23 | 11 / 36 |
| Replies ending in a question mark | 6 / 23 | 7 / 36 |
| Median words, range | 36, 9–121 | 32, 7–159 |
| Delegations selected / actual worker runs | 1 / 1 | 4 / 3 |
| Observed private routing prefixes in public replies | 0 | 0 |

Fewer closing questions proportionally is weak evidence. Both six-turn opening chats still ended two replies with questions. Asking about the train gave the user an opening to play. Asking the user to explain the social signal of a pink shirt interrupted a joke. The retained run had a shorter median and a longer technical outlier. Removing the recurrent self-label was the clearest change. There is no strong evidence here that overall answer quality or routing improved.

### Tokens and change size

The Gemma tokenizer counted the combined Markdown before runtime instructions. Other counts are actual rendered inputs, including the native frame and any history or attributed evidence. The first two full prompts use identical user input across versions. Later turns differ in context and wording.

| Input | Baseline | Retained |
| --- | ---: | ---: |
| Character / conversation / combined Markdown | 415 / 521 / 936 | 294 / 205 / 499 |
| Greeting, empty history | 1,261 | 824 |
| First movie request, empty history | 1,323 | 886 |
| Movie acknowledgment | 1,077 | 641 |
| Movie worker, Qwen tokens | 507 | 582 |
| Movie delivery | 2,473 | 2,132 before delivery edit, 2,108 after |
| Paper stars, routing / acknowledgment / Qwen / delivery | — | 935 / 655 / 354 / 1,756 |

The two matched openings each saved 437 tokens. The delivery edit saved 24 tokens on the identical pending finding. Markdown fell from 719 to 375 whitespace-delimited words. Relative to the starting files, character changed +3/−3 lines, conversation +5/−10, Gemma labeling +1/−2 and interaction guidance +6/−1. Production totals are +15/−16 lines, net −1, all instruction text or string formatting. No executable behavior, fixtures or test files were added. This handoff and the transcript are separate documentation.

## Privacy and regressions

I checked the emitted replies, including acknowledgments, and reloaded the disposable JSON files for all five runs. I found no private decision labels in the joined public deltas, visible replies, ordinary history, analytical continuations, stored findings or approved records. The control cue exists in the private model input. A speaker name is a separate style problem. The existing split-boundary tests cover fragmented markers and preserve legitimate words and plain text. There is no second output cleaner. Future speech should use the same public reply stream and committed delivery text. Akane is text-only, so no audio path was exercised.

- The focused run went from 171 passed and two failed to **173 passed, 208 subtests passed**. The initial failures involved packaged conversation wording and a diagnostic prompt fit. Coverage included character loading, conversation evaluation, instruction ownership and consolidation, prompt diagnostics, Gemma and native adapters, routing privacy, automatic delegation, advanced memory, 7S5B, cancellation and automatic finding delivery.
- Adding late delivery, asynchronous delegation, automatic context and context integration produced **304 passed, 211 subtests passed, three failed**. The prior 7S5B logs also show these failures. Two late-delivery tests expect a second task for registry capacity and restart recovery. The asynchronous registry test expects refusal but receives an ordinary direct reply. No registry or routing changes were made.
- As in 7S5B, the checkout lacked `scripts/gguf_fixture.py` and `app/tests/test_automatic_finding_delivery.py`. Tests used isolated historical fixtures from 469b478d on the import path. No fixtures were copied into the checkout. Production conversation runs used the actual local models. Diff whitespace checks passed. The full suite, simultaneous model loading, UI and audio were outside this targeted run.

**Stop at 7S5B.1.** This is a limited conversation improvement with unresolved correctness issues. For 7S5C, keep the earlier Juniper and inventory cases and distinguish a missed route, an invalid worker response, a wrong finding and a failed or uncritical delivery. Broader dialogue work remains in 7S7.
