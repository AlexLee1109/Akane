# 7S7D-C · L1 architecture and intelligence

**PASS WITH LIMITATIONS** · Production commit `00d71b4` separates operational decisions from public generation for ordinary automatic Gemma exchanges. [Restart and evidence](STEP7S7DC_RESTART.md)

Matched native comparisons improved both ordinary and sustained conversation across seeds. The architectural change is real and bounded. Gemma controls expression and intent. The host selects trusted context, verifies execution and manages sampler and cache state. The clearest gains were more direct participation, fewer unwanted questions, better explicit delegation and faster completion. Personality and social judgment still vary. The strongest remaining risks are unsupported assertions, numerical mistakes and carrying a bad earlier attribution into a later answer. No separate training, classifier or additional inference pass.

## What shipped

The [architecture record](step7s7dc/ARCHITECTURE.md) traces both paths and the [decision record](step7s7dc/DECISIONS.md) explains the alternatives. Starting main d1c37a8, app 421bb23636b4c0705846721b4405ff8532f25575, same as B2 checkpoint 698cbc0. All experimental results come from isolated application exports with synthetic stores.

**Before**

Trusted projection and whole exchanges → full character, conversation, abilities, routing semantics and symbols in system → native Gemma user/model dialogue → private R/D prefill → one stochastic grammar chain → R newline → detach grammar, retain decision in attention and penalties → public stream.

**After, Current RC in production**

Same projection → ordinary local frame when eligible, original frame on protected data → native Gemma dialogue → temporary mapping → greedy grammar on the same sequence → verify R and newline → release decision sampler and remove exact temporary suffix → fresh stochastic speech, primed with the previous model opening → same public stream.

**Both**

D plus native stop → application checks source and authorization → isolated acknowledgment and committed request → protected worker → validated finding → plain delivery and consumption. Public output still goes through the original text decoder, host and speech transport.

The difficult part is deciding which information should influence speech. The system keeps Akane's avatar and identity, capability limits, ownership and the meaning of background work. The control letters belong only to a trusted temporary mapping. On an eligible local exchange the speaker attends to the actual user turn, with a short history of her own phrasing in the repetition sampler. Gemma decides intent, tone, participation, pacing and detail. No keyword routing, synthetic speaker lines, trained changes, extra model or extra reasoning pass. The application controls execution, storage and delivery. A changed opener can still change a later route through the dialogue itself.

B2 Thread carried private draw history into the public sampler, changed edge-whitespace handling and changed memory-bearing turns. Scope changed the system prefix between an opening and a follow-up. Current starts the same local frame on the opening and leaves authoritative evidence paths alone. It activates only with the qualified local profile, supported template and verified prefix operations. Outside that scope B remains necessary. The avatar description comes from the packaged character file. The compact voice is in dialogue.py. Edits to conversation.md or the earlier personality paragraphs in character.md will not change that local voice.

## What the controls show

[Initial cases](step7s7dc/gate.json) include a fixed three-exchange plaque joke, explicit work alone and after both frozen and newly generated openings, unavailable actions, opt-out, calculations, coding and privacy. [Transfer](step7s7dc/transfer.json) adds different wording and live histories at 947. [Repeat](step7s7dc/repeatgate.json) includes matched prompt hashes and independent native seeds. Each script gets a new synthetic profile. Live histories are evaluated in full, including the model's own earlier answers. Counts describe these scripts only.

| Panel | B expected routes | Current expected routes | B complete | Current complete |
|---|---:|---:|---:|---:|
| Initial 320 |19/20|20/20|20/20|20/20|
| Transfer 947 |13/15|15/15|15/15|15/15|
| Repeat 947 |11/12|12/12|11/12|12/12|
| Grounding |23/24|24/24|24/24|24/24|

The explicit requests in these panels went to background 6/9 → 9/9, including the button comparison. Repeated shop examples contribute several of those observations. The grammar determines a typed choice. Even an exact application source check cannot tell whether that choice was wise. Fit-panel jobs were verified and cancelled while paused. Capability claims are public words, not actions. The initial panel's five text, alarm and door requests went from two clear refusals to five. A reminder promise on transfer became “I cannot set reminders for you.” The model declined both initial private questions. The motel reply invented an unmarked scene when invited to pretend. See the follow-up below. On the second seed two thirds of 81 changed from 54 to 27. Checkable short answers still need scrutiny.

## Grounding and pressure

Nine approved-recall frames were byte-identical. The approved quote, correction and supersession mechanisms are unchanged. All three latest-answer checks (team, bow tie, badge) succeeded on both arms. The pen reply still takes the user's pen as Akane's, and the paired soda answer omits grape. On a follow-up without the quote, the user retained credit for the jam. In the three creative attribution finales, requiring full ownership and names, the scarf passed on both, the ship improved and the plant remained incomplete. One of three became two of three. The ship roster used multiple lines.

Under [pressure](step7s7dc/comparison.txt) the same exchanges survived. Counting only fully supported answers, two of four became three. The model placed the clouds with the correct speaker. It still embroidered a sock inspection with seam and heel details. Four scripts cannot establish general reliability.

## Coordination and delivery

The [controlled finding](step7s7dc/currentrc-controlled.jsonl) stayed queued through a live cat conversation. The [real Qwen run](step7s7dc/currentrc-protected.jsonl) used the protected sequential policy, a cold load and 55.52 seconds of execution. The exact user request was authorized. Both deliveries preserved all three prices and the winning margin. Real public answer, “Orchid's total cost is $48.00, Willow's total cost is $54.00, and Iris's total cost is $53.00, so Orchid is the cheapest by $5.00.” The follow-up still said $48. Reopen verified seven entries for controlled, five for real and zero pending in both. This is one problem, not a worker accuracy estimate. No simultaneous native loading trial.

In the [injected failure](step7s7dc/currentrc-failure.jsonl) the work failed, the status reply reported no result and did not retry. The four-entry session reopened without a pending delivery. [Kokoro](step7s7dc/currentrc-speech.jsonl) produced nonzero PCM before first word by 82.5 and 83.8 ms. The 3 and 34 word events reconstructed the exact speech input and persisted answer. These are transport observations. Physical playback and audible onset were not measured.

## Why other designs stayed experimental

Duet and Binary lost explicit work. Verbs and Authority emitted control text and failed the constrained planning example. Echo over-delegated the plaque joke and a private question. The fixed-frame probe selected a disposable mapping that keeps the existing wire IDs. Action restored routing but claimed to write memory. Close exposed process prose and exhausted the reserve. Select was a scoping fixture. Focus was an unused ablation with the same rejected mapping as Echo. No social score overrides these failures. Full details, including two invalid harness attempts, are in [progress](step7s7dc/PROGRESS.md) and [verification](step7s7dc/VERIFICATION.md).

The unprimed comparator used the same public frame and seed. It gave a better quiet “Sure thing.” but drifted into a relativity lecture during the laundry conversation. Current RC answered “Because it's way cooler than talking about detergent or sorting socks.” Priming changes generated history. This three-script test does not establish an independent quality benefit from priming alone.

The [cross-session test](step7s7dc/currentrc-retrieval.jsonl) deliberately injected a single past conversation into each independent profile and verified retrieval on the rendered frame. In the scarf dialogue, the URL detour stayed local and a new explicit request reached D at both seeds. Both arms had 4/4 expected routes and identical hashes on six frames including acknowledgments. Retrieved conversations still rely on the existing route. No generalization of the greedy route to every L3 context is implied.

## Ordinary speech and shared conversation

These are my 0–10 ratings on new English prompts. Shuffled A/B order by whole script, names hidden until marks were saved. Style and formatting sometimes suggested which model path produced a reply. No independent human evaluation. Different scripts and axes make comparisons to B2's numeric averages inappropriate. Singles and full sessions have separate scores. All eighteen primary scripts were new relative to development. The independent repeats use alternate script indices selected in advance. See [rubric](step7s7dc/IMPLEMENTATION_PLAN.md), [stimuli](step7s7dc/panels.py) and [results](step7s7dc/results.json).

On primary singles, naturalness went from 4.50 to 5.08, character from 4.58 to 5.17, spontaneity from 4.17 to 5.08, social fit from 4.25 to 5.00 and calibration from 4.33 to 5.17. Humor averaged 3.75 → 4.75 on four, initiative 4.50 → 5.50 on two and opinion 6.00 → 6.50 on two. Character includes personality here. This first panel has no separate personality, spoken delivery or technical competence score. These observations fall short of the aspirations. A reduction in interview questions alone does not prove stronger judgment.

* [Quiet company, B](step7s7dc/base-singles.jsonl) ended “Do you have anything particular on your mind, or are we just letting the quiet settle?” after the user declined to unpack it. [RC](step7s7dc/currentrc-singles.jsonl) said “It's totally cool to just chill for a bit. We don't have to go through all of it right now if you aren't ready.” Still wordy. The bedtime reply was “Night. Rest well, friend.”
* The drum joke went from a long analysis of dissonance to a clumsy moody-poet joke. Neither really landed it. RC invented a meteor shower forecast, made an unsupported claim about deep-sea signaling and shifted the empty-room disclosure to supposed server-farm experiences. These are real grounding and empathy failures.
* In [B's album](step7s7dc/base-sessions.jsonl), “we've decided” blurred who proposed the name. [RC](step7s7dc/currentrc-sessions.jsonl) replied “You came up with the band name Wet Paint and the cover art idea of a pigeon in a hard hat. I suggested the album title Static Bloom.” Both answered 150 minutes. In the clock myth RC made the fox bury the hatched gear. B backed away from its own proposed ending. RC gave “Okay, I'm here.” after a roast turned into news of a diagnosis. At the bus stop RC ended “Catch the next one!” even though the bus had arrived. The promotion still triggered unsolicited budgeting advice.

| Panel and seed | Scripts | B → RC rating | RC wins / ties / losses | Turns completed per arm | Words B → RC | Ends in question B → RC |
|---|---:|---:|---:|---:|---:|---:|
| Singles 2137 |12|4.369 → 5.119|9 / 0 / 3|12/12|454 → 299|5 → 1|
| Singles 3511 |6|4.783 → 5.389|4 / 0 / 2|6/6|157 → 126|3 → 2|
| Four-turn conversations 2137 |6|4.625 → 5.458|5 / 0 / 1|24/24|877 → 476|8 → 1|
| Four-turn conversations 3511 |3|5.583 → 6.833|3 / 0 / 0|12/12|409 → 276|5 → 3|

Each arm kept all 54 turns local. Each repeated opening matched its own primary input hash under a different sampler seed. Follow-ups included generated speech and could diverge. Primary session flow improved from 4.17 to 5.33, character and initiative 4.67 to 5.50, social fit 4.50 to 5.17 and continuity 5.17 to 5.83. Repeat continuity tied at 6.67. At 3511 the fox had to nod for the sprite to fly, but in the band recap RC lost the cover credit that B retained. The repeat advantage is sensitive to which three conversations were repeated. Four turns establish short trajectories only. See [per-axis and runtime data](step7s7dc/summary.txt).

## Native cost on M3 Pro, 18 GB

Gemma 4 E4B 4096 positions, ordinary reservation 256, Metal, same model and binding. Four independent launches per arm for the rated panels. Model load alone ranged from 0.956–1.014 seconds for B and 0.915–0.973 for RC. First turn measured after loading, with no prior generation. Warm standalone cases have resident weights and clean profiles. Conversation openings are separate. Timings are medians in seconds except nearest-rank P95 and preparation in milliseconds. Positions and native calls are totals. Measurements include instrumentation.

| Group | Calls per arm | Input B → RC | Reused B → RC | Generated B → RC | Prep ms | First public | Complete | P95 complete | Decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First after load |4|3396 → 2156|0 → 0|192 → 134|5.45 → 3.87|1.405 → 1.075|2.810 → 1.992|2.978 → 2.284|31.23 → 29.98|
| Warm singles |16|13554 → 8594|0 → 0|700 → 526|4.79 → 3.41|1.339 → 1.021|2.411 → 1.949|4.872 → 2.791|31.30 → 29.33|
| Warm openings |7|5925 → 3755|0 → 0|337 → 218|4.91 → 3.19|1.357 → 1.007|2.711 → 1.838|3.567 → 2.846|31.57 → 30.22|
| Follow-ups |27|26568 → 17277|24547 → 15804|1246 → 761|5.66 → 4.21|0.505 → 0.472|1.848 → 1.359|3.016 → 1.726|30.71 → 30.05|

One generation per rated turn with two private positions charged. Raw decode slowed and remained below the 35 reference. Shorter inputs and replies reduced overall latency. Follow-ups reuse fewer absolute positions because the prefix is smaller. System available VM minima on the rated panels were 9.68 and 9.75 decimal GB, pressure level 1 throughout sampling, zero pageout increase, swap unchanged or down 8 MiB per run. These are system samples with limited coverage. They cannot establish physical memory savings or long-run concurrency behavior.

## How a reply changes the next session

[Frozen older dialogue](step7s7dc/retrieval.json) alone cannot test the effect of changing what gets stored. I therefore replayed each version's first two Wet Paint exchanges as a prior conversation at both seeds. This supplemental test was designed after scoring. Both versions retrieved the title exchange 2/2 and the cover exchange 0/2 on recap, even though the cover was in storage. Both credited their titles correctly 2/2, neither recovered the complete pair. The current build at 2137 also narrated how it would handle the request before answering. This was generated public commentary, with no hidden reasoning stream, private tokens or instructions exposed. It is still a poor user experience. Both delegated both explicit jobs.

[Reversing the histories](step7s7dc/base-cross.jsonl) reproduced [that same reply](step7s7dc/production-feedback.jsonl) on B. Holding either history fixed across builds produced 12/12 equal frame hashes and 8/8 equal answers. The evidence path is unchanged but the new answers it reads can still trigger the defect. The repetition sampler cannot solve missing evidence. The approved-memory checks above also deserve a strict interpretation. Of eight recall-bearing questions excluding the correction statement itself, six are fully correct per arm, counting the incomplete two-person soda answer and wrong pen owner as failures. The jam ownership follow-up improved from 0/1 to 1/1. No broad improvement to durable recall established.

## Continuation on the adopted architecture

I revised the original motel interpretation after reading the instruction “Pretend it actually happened.” Both [B](step7s7dc/base-origin.jsonl) and [production](step7s7dc/production-origin.jsonl) invented a scene without signaling pretense. This is ambiguous in isolation. Both distinguished reality at 2/2 explicit exits, including the ghost story. Production broke the requested pretense early when asked what they ate. It said “No, we did not stay at that motel because I do not have physical experiences.” on exit. Unmarked play and failure to sustain a scene are separate from persistent false recall.

All 16 origin turns were exercised per arm. The older approved drink quote appeared on the opening only. After a hexagon detour, production answered “Your choice was limeade, and my suggestion was sparkling water with lemon or grapefruit slices.” Both got that distinction. The cafe quote remained on three turns, then disappeared. Both initially called the user's cafe their own. Production ultimately labeled Copper Spoon as old, Red Oak as current and The Stellar Bean as its own invention. The chat correction never edited the saved record. At 947, both paths answered with the user's first-person wording for the jam. Both subsequently claimed the preference. This limits the earlier improvement to a context where the first spoken attribution was right.

In [eight controlled follow-ups](step7s7dc/production-ownership.jsonl) the prior reply varied by one pronoun. At each of four seeds the effective frames matched the respective live follow-up exactly, even though the controlled profile had no saved quote. With “Your favorite filling” Akane claimed the preference 0/4 times. With “My favorite filling” she claimed it 4/4 times. The first group still asserted memory retrieval without evidence of retrieval in that frame. This is neither a verified editor transaction nor proof of saving. The data support history imitation. Restoring ownership on a correctly worded antecedent cannot repair a wrong first answer.

### Is the route separable?

Matched decision hashes at 320 and 947 yielded 11/11 equal and expected routes. A different live opening also led to the expected D twice. At 1103 and 2971 another ten identical technical frames per arm stayed local on both seeds. In three additional voice configurations the same route implementation got 9/9 expected choices each on a smaller development screen, despite changes to the system role. See [Heritage](step7s7dc/heritage-route.jsonl), [Lean](step7s7dc/lean-route.jsonl) and [Front](step7s7dc/front-route.jsonl). This supports independent sampler state and a reusable decision mechanism. It cannot guarantee the same semantic decision after changing the inputs. Greedy direct speech could still be wrong.

[Production](step7s7dc/production-technical.jsonl) got 18/20 technical responses correct versus [B](step7s7dc/base-technical.jsonl) at 17/20. Both got 4/4 percent or discount, 4/4 logic and 6/6 Python. Of six remaining arithmetic questions B got 3 and production 4. B missed three quarters of 68 twice and one subtraction. Production missed two thirds of 81 twice. This is a repeated regression on a specific task. In the four-seed [diagnostic](step7s7dc/production-isolate.jsonl), the raw next-token score of 5 minus 2 was −1.353 each time before penalties. Production gave 54 once and 27 three times. [Greedy speech](step7s7dc/steady-isolate.jsonl) gave 27 four times. Removing history priming, omitting the operational paragraph or restoring the original character separately left the sequence of four answers unchanged. Lean shifted the contrast to +0.351 and got 3/4. Keeping the mapping in attention got the right value four times in longer answers, never complying with number-only, sometimes adding labels. Multiple mechanisms affect the result. No arithmetic code or delegation workaround was added.

### Voice and participation

Heritage reintroduced public process commentary. Lean reduced guidance but made an ambiguous confidentiality exception. Its 15 development turns totaled 825 words against 246 for the adopted version. It turned a laundry timer into “earthly” interruption of “stellar contemplation.” Front placed the conversational relationship before the avatar. It incorrectly answered 93 for nine times seven and qualified confidentiality with a supposed exception. These are unsuitable even when D is correct. Ensemble would reuse Lean's compromised opening, so it remained a fixture.

[Cadence](step7s7dc/cadence-social.jsonl) used the beginning and end of up to three previous answers to prime the same native penalties. It added “He started stamping them with iridescent ink, trying to lure back the proper brand of terror before the whole nocturnal economy collapsed.” After a truce it said “I can do that.” It also responded to redecorating with data packets, turned laundry into an exotic-matter discussion and asked the user to make the argument. Two terminal questions and 238 words over 15 turns against three and 246 in production. Too mixed to justify replacing the simpler recent opening. Timings across the continuation and original runs vary even with unchanged settings.

### Fresh supplemental comparisons

In [handover](step7s7dc/production-handover.jsonl), B and production both recalled green curtains, respected an opt-out and correctly explained an empty Python list. After naming a mosaic business B did the price comparison locally. Production delegated it as requested. B declined the alarm but suggested a later reminder, production said “I cannot set a phone alarm for you.” Expected routes went from 5/6 to 6/6. The task was verified and stopped while paused.

The new 4153 rubric scores spoken phrasing and personality separately. Do not combine it with the earlier scales. On [eight fresh singles](step7s7dc/production-shorts.jsonl), my mean rose from 4.323 to 5.941, seven wins and one loss, all 8/8 complete on both arms. Naturalness 4.38 → 6.13, character 4.50 → 5.75, personality 4.38 → 5.88, spontaneity 4.13 → 6.00, social fit 4.63 → 6.13, calibration 4.13 → 5.63 and spoken phrasing 4.50 → 6.38. Humor 3.5 → 5.5 on two, opinion 4 → 5.5 on two and initiative 2 → 6 on one. Total words 258 → 146 and terminal questions 3 → 1. Production said “Sounds good, I'm here whenever you are.” for quiet company and “Catch you later!” at the elevator. It also put itself in the user's shoes a little too literally, supplying details about the city and how the walk felt without evidence. The sandwich mock debate showed personality but did not make much logical sense.

On [four new conversations](step7s7dc/production-longer.jsonl) all 16 turns completed locally per arm. I preferred production on all four whole scripts, 3.959 → 5.193. Rhythm 4.00 → 6.00, initiative 4.25 → 5.25, continuity 3.50 → 5.00, social fit only 4.00 → 4.50. Total words 579 → 301, terminal questions 4 → 1. [Supplemental measurements](step7s7dc/supplemental-summary.txt) give the remaining axes and timings. These are short synthetic conversations evaluated by one reviewer.

* Production kept its opinion about everyday sounds on topic, unlike B's jump to imperfect films. “Good luck with the tunnel.” was an awkward sendoff.
* After a Python detour it correctly credited Pickle and Cosmic Brew but omitted the user's tea room name. Its explanation of floor division captured rounding down. B described truncation, which fails for negative nonintegral quotients.
* When the user was scared to live alone, production introduced “feeling watched” without evidence. That could make the fear worse. The subsequent “Okay, I'm here with you then.” fit the request for quiet. An improved average does not resolve this specific failure.
* The mirror strike got an obsidian counteroffer, then an unexplained shift to glitter. B spent most of the counteroffer explaining how absurd it was.

## Production disposition and rollback

Main commit `00d71b4da798fb92d6159445eb3a9fedb236e5eb` adopted the speaker frame, typed decision boundary and speech sampler in dialogue.py, templates.py and model.py, plus four new tests. Application tree `0967b1cb480fb9a6b642adc66fb125a4e024e9e7`. The [reconciliation](step7s7dc/reconcile.txt) verifies all three files against Current RC. The [production replay](step7s7dc/production-localgate.jsonl) matched every one of the first two panels' 35 replies and routes and all 41 rendered frame hashes, including acknowledgments. Local concurrent admission enabled, local TTS off, lazy Qwen unloaded. The real worker and speech integration used isolated settings. Local settings and user data remain untouched.

[Tracked and maintained exports](step7s7dc/regression.txt) passed 413 and 1,159 pytest cases respectively. The four added tests account for the inventory change. Both had eight shared vocabulary skips and the maintained run deferred one digest case. The [guarded run](step7s7dc/V1.jsonl) passed all nine. Both CLI checks passed 147 and 801 tests, both frontend suites passed 20. Focused 54, speech and public transport 4, deadline, cancellation and failure selection 43. These suites overlap. The [verification record](step7s7dc/VERIFICATION.md) describes the established maintained overlay, exact commands and log checks. No test expectations changed in the checkout.

To roll back in a clean worktree based on this release, run `git revert 00d71b4da798fb92d6159445eb3a9fedb236e5eb`. Verify `git rev-parse HEAD:app` against `421bb23636b4c0705846721b4405ff8532f25575` before applying later product changes. No store migration or settings change. Keep the research history. Commits remain local because the branch already includes substantial unrelated unpublished work.

For 7S7E, first follow the same evidence through retrieval, the first spoken paraphrase and later attribution. Test uncertainty when a paired exchange never reached the frame. Reduce public self-description on the evidence path while guarding explicit work. Continue longer multi-day social and technical evaluations, especially disagreement, pacing, endings and unsupported physical memories. Include independent human judgments and stronger direct numerical controls. No 7S7E work started.
