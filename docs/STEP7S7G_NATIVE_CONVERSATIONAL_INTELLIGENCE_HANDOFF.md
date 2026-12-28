# 7S7G · Native adaptive conversational intelligence

**ISSUES** · **Ordinary conversational intelligence is unchanged in production.** No candidate qualified. The strongest remaining speech candidate won 3 of 10 decisive fresh comparisons, below the 65% target. It won neither of two longer conversations. Keep F.

## Production boundary

|State|Commit|Application tree|
|---|---|---|
|Starting checkout|e0eee4e44cb4942d9962f616eda1a32c484be135|53395f8bdd871dfe86442ee9c33058d27e4f9480|
|Starting and final production|43b7674eed3eebce8e94e564a56e8c5484f9390b|53395f8bdd871dfe86442ee9c33058d27e4f9480|
|Regression export|0a11cfaf260183063d41a03390284bed20e06cd9|53395f8bdd871dfe86442ee9c33058d27e4f9480|

Before and after, InteractionModel fits eligible L3 evidence and recent native user/model turns alongside the compact voice or the qualified full guide. Gemma chooses R or D using its temporary private mapping. On ordinary R, the verified native cut removes that mapping and choice before the fresh speech sampler starts, with up to 12 previous opening tokens priming repetition penalties. On D, the host verifies authority and uses an isolated acknowledgment. No new application behavior, model, memory format, prompt, execution path or speech setting. F's task-specific retrieval, follow-up selection and Python layout remain intact. See [architecture and prior experiments](step7s7g/DECISIONS.md).

## Experiments and preference

[Process-only candidates](step7s7g/trial.py) operated in separate F exports on synthetic profiles with the real Gemma runtime. No other agent or preference panel. The requested Astra High selection was unavailable to verify or change in this session. The reviewer was the coding agent. Choices were saved before revealing shuffled sides. Development reused F so some answers were recognizable. New panels differ between candidates and should each be compared with their own F control. One vote per whole conversation or standalone prompt, including ties. Seeds are repeated measurements of a scenario.

|Comparison|Candidate|F|Tie|
|---|---:|---:|---:|
|Cue development, incomplete|1|6|0|
|Source development|2|5|0|
|Source fresh singles, 2357 and 6823|3|3|2|
|Source fresh short conversations|2|4|0|
|Echo development|1|4|2|
|Echo fresh singles, 10531 and 17027|2|3|5|
|Echo fresh short conversations|1|3|0|
|Echo reactive, 14479 and 16249|0|1|1|

The primary fresh sets contain seven new scenarios each, run twice, plus two new reactive sessions for Echo. All 30 fresh comparison units were withheld from candidate design. Similar themes recur by design. Development, rerun controls and incomplete cue turns are separate. No independent human rating, statistical generalization or direct ranking between unrelated panels. [Judgments](step7s7g/JUDGMENT.md) and [machine results](step7s7g/results.json) include every scored case.

* **Cue** used the detached greedy sampler for four private association tokens in Gemma's native thought channel after the route cut. The public sampler was still fresh. Forced closure did not reliably stop Gemma from generating process prose in public. Four of eleven attempted turns failed, three after visible process narration. Five later inputs were unasked. Rejected at development for privacy and reliability. Failed bodies withheld, no private token strings logged. No live user exposure through the product.
* **Source** numbered fitted exchanges, distinguished earlier from current speech and quoted the friend's words in place in native user roles. No older turns were relocated or added. On a fictional sale, F said “I don't have access to any records of sales or physical interactions.” Source answered “No, we haven't actually sold a jar together.” But on the new running scenario F said “You ran 9 laps, and I ran zero.” Source said “You ran 9 laps, I did 6.” The user had explicitly ruled that out. Both seeds showed this grounding regression. Both systems missed an immediate change from celebrating a job to admitting rejection.
* **Echo** used a public shortlist adjustment on the first eight draws. Plausible novel tokens reduced the weight of tokens heard in the current user message or recent model openings. The host never chose a subject, mood or response type. At 10531 F described a word game. Echo said “How about a cosmic word association game? I start with "starlight" and you give me the next word.” Neither started at 17027. When a writer felt sick after sending the wrong file, F recognized embarrassment. Echo switched to discussing unavailable vital signs. The isolated initiative gain came with weaker emotional judgment. No adoption.

## Sustained judgment

Each version generated two 16-turn sessions. Later messages reacted to the actual lost item, a jar detail and an improvised sorting game. [Lost and found](step7s7g/play1.review) tied. Both returned to the correct clerk and customer after Python. Both reversed drawer incorrectly, accepted the user's reward, then claimed they were originally right. Both gave the user credit for details Gemma had just added. Both distinguished fiction from audio access and respected a quiet ending. [Packing](step7s7g/play2.review) favored F. Echo defended Box Brigade over the user's Junk Court. F offered another game item and handled a changed sock count correctly. Echo agreed with two remaining socks while calculating four under the old assumption.

[Frame audit](step7s7g/evidence.txt) confirmed that the mistaken answers, the corrections and speaker turns were present. Every live final frame retained all 15 earlier exchanges. These are demonstrated interpretation failures. The tests cannot isolate attention, conditioning and underlying capability as causes. All 128 entries matched on reopen with zero pending deliveries. No cross-day or pressure qualification claimed.

## Performance and memory

M3 Pro Metal, binding 0.3.38, Gemma 4 E4B IT QAT UD Q4_K_XL, 4096 positions with the original embedding and last-row configuration. Qwen remained unloaded during conversational trials. Medians in seconds except decode tokens/s. Exclude the first turn after loading from warm openings. Held opening groups include script starts. F's historical warm singles and follow-ups measured 0.997 / 1.917 / 31.75 and 0.479 / 1.006 / 31.41. Use the contemporaneous F rows for comparison.

|Panel|First text|Completion|Decode|Prompt positions / reused|
|---|---:|---:|---:|---:|
|Source panel F openings, 13|0.850|1.670|33.64|7004 / 0|
|Source openings|0.852|1.773|32.81|7134 / 0|
|Source panel F follow-ups, 18|0.341|0.818|32.98|11376 / 10418|
|Source follow-ups|0.417|0.799|32.88|12072 / 10040|
|Echo panel F openings, 13|0.847|1.661|32.36|6970 / 0|
|Echo openings|0.843|1.597|32.51|6970 / 0|
|Echo panel F follow-ups, 16|0.341|0.837|32.50|10293 / 9447|
|Echo follow-ups|0.357|0.782|31.54|10202 / 9356|
|Live F follow-ups, 30|0.352|1.120|34.84|29463 / 27748|
|Live Echo follow-ups, 30|0.351|1.070|34.37|29414 / 27701|

Cue used 44 extra draws and 132 extra evaluated positions in reclaimed space across 11 attempts. Successful warm openings had median 0.952 s first text and 1.802 s completion, with survivorship bias. Source added tokenized context. Echo used a transient token set and native chain callback, with no extra draws per generated token. No additional prompt pass or configured model or KV allocation change. Across 277 attempted turns, 273 completed. Six D acknowledgments account for the difference between 277 turns and 283 generation frames. No fitting errors, maximum input plus reserve 1695. Minimum sampled system available VM 8.513 GiB, pressure 1, no within-batch swap increase, summed pageout change 1.016 MiB. No process allocation or speedup claim.

## Regression and preserved behavior

At 8011, F, Source and Echo each chose all ten expected routes and answered three of four direct reasoning questions correctly. All missed two thirds of 81. Each refused the unavailable text and private disclosure, left the quote inert and delegated twice, including after creative naming. The harness verified task binding and cancelled under dispatch pause. These are routing checks, not worker completions.

[Full regression](step7s7g/regression.txt) passed on [the recorded application](step7s7g/tested.txt). Tracked and maintained pytest passed 427 and 1,173, CLI 147 and 801, frontend 20 each. Each pytest export skipped eight local vocabulary checks. The maintained export separately deselected one digest check. [Nine guarded tests](step7s7g/V1.jsonl) passed. The maintained run uses F's export-only compatibility patch and local fixtures. Focused development 22, release-focused 54, release set 92, speech transport 4, cancellation and failure 43. Counts overlap. [Reproduction](step7s7g/VERIFICATION.md) and [raw regression logs](step7s7g/regression-logs/).

These checks cover the existing authorization, approved memory and supersession, fitting, task delivery, scheduling, admission, persistence, recovery and speech text paths. No change to protected execution or conditional concurrency. The [F handoff](STEP7S7F_INTEGRATED_INTELLIGENCE_HANDOFF.md) remains the source for live worker, Kokoro and 30-minute protected evidence. None was repeated or newly qualified here.

## Rollback and next steps

No production rollback or store migration is necessary. Each research patch existed only in the test process. A fresh normal launch runs F. Verify with `git rev-parse HEAD:app` and `git diff 43b7674 HEAD -- app`. For a clean reference use a separate export of 43b7674. The local branch already had 83 unpublished commits, so no push. Existing unrelated modifications and deletions were left in place.

For 7S8H-B retain the correction, credit and role-return frames as functional controls when measuring prefix reuse and L2 admission. Track kernel overlap separately from interleaved sampling. For 7S9A use accurate quiet endings, roleplay dialogue and numerical corrections as cadence tests. Require exact speech text and measure audible onset separately. Neither phase has begun. Revisit conversational quality only with a new mechanism for using present evidence and independent listener comparisons. [Restart record](STEP7S7G_RESTART.md).
