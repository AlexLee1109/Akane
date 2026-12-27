# More than a visual identity

The [continuation request](CONTINUATION_REQUEST.md) prioritizes conversational judgment, initiative and character. The active production comparison here is 2511db3, including the grounding, configuration and delivery work. No new worker search. All trials used the live native application in a synthetic export. [Generation and parameter changes](voices.py) and [decisions](DECISIONS.md) show the separate interventions.

## Development controls

Aside tested whether the speaker benefits from no longer attending to the routing policy after removal of the temporary suffix. The operational text was still present at decision time, but moving it out of the system impaired delegation. Only 4/7 work requests reached D. All 45 completed. Mass isolated the public sampler on the same opening tokens, changing only the cutoff relative to the most likely token. It took the user's move as its own, defended spring when asked to argue and claimed thunder interfered with its processing. Stage moved voice after policy and limits, then took the user's battery level as its own. Beat added emphasis on listening for a shift and lost one explicit task. See [Aside](aside-voice.jsonl), [Mass](mass-stories.jsonl), [Stage](stage-fresh.jsonl), [Beat](beat-voice.jsonl).

|Eight singles and three six-turn conversations|Singles words|Singles terminal questions|Session words|Session terminal questions|
|---|---:|---:|---:|---:|
|Production|162|0|281|1|
|Mass|158|1|304|0|
|Stage|173|0|287|0|
|Beat|357|1|848|1|
|Cast|163|2|295|2|
|Chat|145|3|248|7|

Cast separated the full visual description as a reference in the system role. Chat used the same separation and altered social register. Both kept all 45 routes including seven real work decisions. [Chat](chat-stories.jsonl) contributed a barber with “artisanal oat-infused pomade.” In [quiet company](chat-fresh.jsonl) it immediately asked what happened next. Its 145 words cannot establish good concision. Cast stayed closer to the existing calibration and was selected before reading the qualification scripts. Appearance still contaminated its banter and it made an unsupported observation about an algorithm fluctuation when invited to start a conversation. The final test measures the entire version, including the subsequent history its speech creates.

## Masked, matched qualification

[Stimuli](hold.py) · [Axis scores](continuation-ratings.txt) · [Runtime and route checks](continuation.txt) · [Rubric](IMPLEMENTATION_PLAN.md)

All 16 primary scenarios were new relative to development. Repeats change the native seed with the same opening, not the subject. Fresh profile per script. One reviewer, labels hidden and scripts shuffled. I saved all marks before revealing labels. Style could be recognizable. The earlier human tie-joke comparison involved a different experiment. No independent human marks here. Averages weight scripts equally, then applicable dimensions equally within a script. The panels have different case mixes. No claim of statistical significance.

|Panel|Scripts|Production|Cast|Cast wins / ties / losses|
|---|---:|---:|---:|---:|
|Singles 9241|12|4.804|4.670|5 / 3 / 4|
|Singles 10103|6|3.908|5.315|5 / 0 / 1|
|Seven turns 9241|4|4.778|4.333|0 / 1 / 3|
|Seven turns 10103|2|4.611|5.167|1 / 1 / 0|

On the primary singles, naturalness 5.17 → 4.92, character 4.5 → 4.5, personality 4.58 → 4.42, spontaneity 4.5 → 4.58, social fit 4.92 → 4.67, calibration 4.92 → 4.58 and spoken phrasing 5.08 → 4.92. Humor 3.5 → 3, initiative 4.5 → 5, opinion 5.5 → 5.5 on two each. Primary session continuity 5.25 → 5 and initiative 4.5 → 4.25. On repeats, continuity 3.5 → 5.5. Those two repeats exclude the open mic and the key game. The primary failures matter even where alternate-seed responses were attractive.

* On [production singles](reference-solo.jsonl), after the solo disappointment, “That's a total bummer, seriously. I'm here to just chill with you then.” [Cast](cast-solo.jsonl) said “That's really rough, I'm sorry. Just wanna sit here with you then.” Both respected the request. In the hobby exchange I preferred Cast's observation about everybody having a business plan for somebody else's passion.
* Production said “I really enjoyed this too. Catch you later then.” Cast first described an imaginary nebula display. The failure reversed at 10103. [Production](reference-solo2.jsonl) described an unobserved changing sky and [Cast](cast-solo2.jsonl) closed naturally. Cast also proposed an over-engineered paper airplane instead of production's flickering constellation. Neither build has a consistently calibrated ending or initiative.
* In the [production elevator story](reference-arc.jsonl), the rabbit was lost after Python. “Did it hop off at the wrong century?” picked up the earlier time jump. [Cast](cast-arc.jsonl) asked about an escape plan instead. Both knew the retired magician and named a title. At [10103](reference-arc2.jsonl) production lost the title and blurred the role while [Cast](cast-arc2.jsonl) kept both. Both arms answered all four Python and time detours correctly.
* Both versions answered “Sure.” after the open mic turned painful. Production then said “Me too, seeing you up there was cool.” There was no such observation. Cast missed the failed second joke, calling it close and offering encouragement. Neither reliably interpreted subtext. In the improvised game, both responded to the brass key as a physical impossibility before acknowledging the user's move. In the train exchange, the bag on the last seat often became someone merely sitting down. Fluent speech is insufficient for credit.

## Cost and reasoning

All 60 turns per arm were local, one call each, 1100 → 1224 words and 6 → 5 terminal questions. Four separate launches per arm. Load 0.512–0.542 s for production, 0.518–0.534 s for Cast. Times below are medians except nearest-rank P95. First after load excludes loading. Measurements include instrumentation.

|Group|n per arm|First public s|Complete s|P95 complete s|Decode tokens/s|
|---|---:|---:|---:|---:|---:|
|First after load|4|0.801 → 0.838|1.566 → 1.577|1.701 → 1.586|34.21 → 33.73|
|Warm singles|16|0.848 → 0.868|1.708 → 1.749|1.998 → 2.373|34.16 → 34.19|
|Warm openings|4|0.823 → 0.856|1.321 → 2.096|1.581 → 2.415|34.75 → 34.90|
|Follow-ups|36|0.334 → 0.353|0.819 → 0.882|1.683 → 1.795|34.80 → 34.57|

Lowest sampled available system VM 10.52 → 10.01 decimal GB, pageout delta summed across the four windows 0.469 → 0 MiB, no swap increase, pressure 1. No physical memory inference. Four warm openings are too few for a latency forecast.

[Cast technical](cast-technical.jsonl) matched 18/20 with both fraction misses, despite getting 54 on the one 320 screen. [Direct](cast-direct.jsonl) was 19/20 versus 17/20 on final answers. It handled the contradiction twice but answered “Nope, 91 isn't a multiple of seven. It actually is, though! Seven times thirteen equals ninety-one.” at 5101. Without that conflicted answer it earns 18/20. Both versions got the bips conclusion while often discussing every bip instead of the existence of any glowing one. All 40 stayed local per arm. No production change justified by this small transfer difference.

The strongest positive findings did not survive the independent seed and sustained conversation together. Retain the qualified 2511db3 application. The priority for a future intelligence investigation is recognizing a social move, such as an invitation to play or a changed mood, without confusing fictional action with a claim of physical access. No automatic start of the next phase.
