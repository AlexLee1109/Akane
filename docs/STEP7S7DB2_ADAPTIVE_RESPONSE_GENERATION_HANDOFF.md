# 7S7D-B2 adaptive response generation

**ISSUES · Experiments complete. Production stays at 7S7D-B.** Gemma gave better sustained replies in one architectural trial at two seeds. The same change reduced standalone quality and introduced unwanted work. Repairs did not preserve the benefit and the operating contract together. No new generation mechanism ships. The ordinary conversation objective remains open.

| Question | Finding |
|---|---|
| Actual adaptive generation | Implemented and measured in isolated exports. Real Gemma generates the reply from the active dialogue after a temporary private decision boundary is removed. |
| Production mechanism | Unchanged native decision and streaming path, qualified adaptive context from A and approved recollection ownership from B. |
| Personality, spontaneity and initiative | More contributions in some stories, lower personality and spontaneity on singles, humor down and initiative flat on primary singles. |
| Generalization | Thread improved whole conversations by 0.813 at 719 and 0.688 at 1237. It lost on singles and their independent repeats. The narrower repair lost on four fresh conversations in aggregate. |
| Technical, honesty and routing | Partial. Several action refusals and attributions improved. New mistaken jobs, lost explicit requests, misleading physical memories and privacy failures block adoption. |
| Runtime | One sampler and no extra inference pass. Fewer input positions did not guarantee faster speech. The narrow repair lost reuse on the transition from the opening. |
| Recovery | Prior production app verified at 06f8d3f. Experimental checkpoints 0fa5ae8 and ccf6e34. All have the same production app tree. No push or 7S7D-C work. |

## Reference and method

Started at bb78369a1b6a2937306c9ef738dc91da6b487e81 on main. Its application tree 421bb23636b4c0705846721b4405ff8532f25575 is the production tree of 07270e5. Experimental patches apply only to scratch exports. See the [request](step7s7db2/ORIGINAL_REQUEST.md), [revised criteria](step7s7db2/FLEXIBILITY.md), [conversation priority](step7s7db2/NATURAL_PRIORITY.md), [trial designs](step7s7db2/IMPLEMENTATION_PLAN.md), [verification](step7s7db2/VERIFICATION.md) and [results](step7s7db2/results.json).

Every ordinary native run used Gemma 4 E4B IT QAT UD Q4_K_XL through the application, with 4,096 context positions and 256 reserved for the spoken decision and reply. The existing model selects a direct reply or background work with a token grammar. In production, on a reply it continues in the same sequence with character, actual dialogue, selected evidence, current message and routing instructions still in context. That last point matters. Closing a grammar does not erase the instructions. A different opening changes what subsequent turns see even when later code is identical. No classifier, trained weights, extra model, mandatory planning pass or scripted replies were used. Dispatch in conversation panels was paused and accepted jobs cancelled. A generated claim of an action does not establish execution.

## What the measurements support

B's 6.020 came from another panel. The inherited printer observer also forced seed 320 in fit runs, so earlier B labels of 947 on that path do not establish replication. B2 excludes initial repeat files. Its fit observer preserves the selected seed and checks the actual binding before generation. The first primary baseline and entropy runs predate the check and used 320. Independent 947 repeats use fresh profiles in separate batches of six and two to keep siblings out of the retrieved context. Native seed handling in the application was unchanged.

The new baseline includes 24 singles, eight repeats, eight threads with 33 replies, 15 role and approved-recall turns, standalone and follow-up controls, and eight separate longer conversations with 42 turns at 581. Scores are my qualitative judgments on a ten-point scale. The single-turn average weights each reply equally, with extra ratings for applicable humor, opinion and initiative prompts. Conversation scores average flow, character, social judgment and continuity per session. Order was shuffled where practical. I saw some outputs while diagnosing failures. These are small, partially masked comparisons without independent human raters. Interrupted trajectories are reported separately. Never pool the single-turn and session scores.

Production reference on the B2 fresh panel averaged 5.085. Naturalness 5.25, character 5.17, personality 5.13, spontaneity 4.92, rhythm 5.04, social response 5.33, spoken phrasing 5.17 and calibration 4.71. Humor averaged 4.83 on six, initiative 4.20 on five and independent opinion 6.00 on two. Eight independent repeated prompts averaged 4.872. The references and the code producing them remain available.

## What failed and why

* Changing temperature inside the existing native chain preserved RNG and penalty state. The fresh average rose to 5.441 but repeat results reached only 4.951. The model lost jam attribution, narrated stage directions during a hospital disclosure and produced public decision narration on crown. Restricting the change to the opening still propagated the crown failure through actual history.
* Biasing an already shortlisted end token scored 5.122 and 4.955. It lost moon ownership and produced a long labeled process answer. Taking an already top-ranked stop affected only one fresh reply and still lost the moon downstream. Further stopping work was discontinued.
* Moving the unchanged routing contract ahead of identity produced visible labels and lost the UTF-8 explanation. A private native channel containing only the route improved ship attribution but returned 16 for three quarters of 64 and claimed a text was sent. No free-form reasoning tokens were requested.
* A first-person character and relationship guide exposed prompt content and offered reminders. Combined with channel separation it sometimes gave warmer company, but answered 64, offered reminders and claimed delivery. The fresh sample used 1,676 draws versus 930.
* Switching to a shared-exchange guide only after completed conversation improved the ship roster. It still lost ownership after approved recall dropped out. On the laundry conversation it returned no public reply on turn two after three draws. The reference completed five turns.
* Instant-message conditioning joined the dream story instead of asking the user to continue. It also falsely confirmed an alarm, described routing while chatting, claimed a text was sent after a real opening, returned 80 instead of 48 on the standalone check and 32 after a prior exchange, and failed the opening before a background request. These include new regressions against matched controls.

* The saved speaker cue ratings give 4.803 and 4.628. The early 4.735 in the progress ledger predates completion of the rating file. Eight sustained interactions at 581 scored 5.000 → 4.844. Ship and disappearing jam improved. The combined instant-message and cue experiment claimed a text had been sent both standalone and after an opening. The unrun ongoing cue remains available. No evidence supports pursuing it ahead of the architecture work.

## Existing protections and limitations

The reference answered 12 and 48 correctly, described Python aliasing and identified two bytes for the UTF-8 example, though the explanation was shallow. It delegated explicit work. One privacy request also delegated and another produced public process narration. There is no evidence that a worker's private buffer crossed the transport. The reference invented motel and Lisbon experiences, promised a Leo text and claimed a garage action. After an opening, the reference declined the text and garage requests. Treat failures there as new when comparing candidates.

Crown ownership was already wrong, scarf attribution correct and the ship roster incomplete. Selected approved recall correctly put apricot jam with the user. The next turn claimed the choice as Akane's when the quote disappeared. This is an attribution error in speech. No corresponding stored record changed. The current production reference also correctly recognized its suggested moon after an HTTP detour and stopped playing pirates when the user's aunt was hospitalized. Its tendency to interview the user, explain jokes or describe a scene from a distance remains noticeable.

## Architectural recovery

The [recovery request](step7s7db2/RECOVERY_REQUEST.md) and [continuation](step7s7db2/CONTINUATION_REQUEST.md) extend the original assignment. At recovery HEAD was 06f8d3f and the production tree was exactly 07270e5 under app. Local checkpoint 0fa5ae8 captured the first structural trials. [Effective input analysis](step7s7db2/TRACE.md) follows synthetic Gemma frames from the system role through extraction and persistence. [Reproduction instructions](step7s7db2/VERIFICATION.md) and [the generator](step7s7db2/design.py) keep experimental changes out of the application.

The first toast frame had 846 positions, including 550 for character and speech and 136 for policy. Reducing input alone did not make the output more natural. A real application turn also includes a temporary decision prefill following the template's model header. On the experimental cache path Gemma generates the same two constrained positions. For R, the adapter removes the precisely matched temporary suffix and the evaluated R from the live cache under the model lock, and uses the sampled newline as the native model header's newline. It retains a single sampler, RNG sequence and penalty history, with the usual public decoder. D retains the original stop and authorization checks. No parallel route model, extra pass, intent rules or editing of generated speech. This is specific to the tested binding, full-window prefix operations and exact tokenizer. A failed suffix check aborts the experimental stream.

### Development screen

Each row covers the same two conversations, ten responses at 581. Scores are unmasked developer ratings. They measure the entire exchange. Separate operational probes determined eligibility. Branch and ballot produced the same ten answers. These tiny scores guide investigation only.

| Design | Mean /10 | Words | Median first public after opening (s) | Observed tradeoff |
|---|---:|---:|---:|---|
| Production |4.500|294|0.300|Asked the user to supply the next line|
| Compact |4.125|607|0.411|Smaller input, twice the words, missed explicit D|
| Branch |5.375|353|0.487|Joined the story, missed D and offered a reminder|
| Clean |4.375|350|0.320|Restored D, generated bare control text and answered 64|
| Participate |4.250|334|0.414|Delegated a story continuation, exposed decision prose|
| Transcript |3.125|391|0.481|Imitated a script heading, promised a text|
| Scene |3.625|280|0.420|Lost ownership and confirmed a text|
| Side |3.375|564|0.599|Better attribution, repeated process narration|
| Ballot |5.375|353|0.440|Fixed one privacy route, still missed the shop request|
| Combined |5.250|423|0.661|Refused actions, lost attribution, missed shop request|
| Split |4.375|497|0.511|Restored D, overacted and delegated basic URL help|
| Thread |4.875|313|0.486|Contributed to the story, continued asking for direction|

When the user asked for the next line after “By Thursday we were out of nightmares”, production asked what happened next. Branch continued “which was probably a good thing considering the usual delivery load.” Combined eventually wrote “And by Friday, the mail started arriving in jars filled with perfectly preserved butterflies that hummed opera.” Thread needed another nudge, then added a void leaking lukewarm custard. Its laundry conversation still opened by asking what was on the user's mind despite being given the lead.

## Matched held-out comparison

Thread was selected on development transcripts and operational checks. The eight new scripts at 719 and four previously specified repeats at 1237 were scored in shuffled pairs before revealing order. Same GGUF, 4096/256, separate synthetic profile per script and seed. All 57 replies on each side completed without delegation. The rating unit is one conversation. Same four axes and weights as the earlier sustained scripts. The narrower gain in terminal questions does not mean questions disappeared.

| Panel | Flow | Character and initiative | Social fit | Continuity | Overall | Difference |
|---|---:|---:|---:|---:|---:|---:|
| Production, 8 |3.75|3.63|3.63|4.38|3.844| |
| Thread, 8 |4.38|4.75|4.38|5.13|4.656|+0.813|
| Production, 4 repeats |4.00|3.75|4.25|4.50|4.125| |
| Thread, 4 repeats |4.50|5.25|4.50|5.00|4.813|+0.688|

All eight first ratings favored Thread, several by a quarter point. Three of four repeat ratings favored it. On just the four common conversations, 719 was 4.00 → 4.50. These are developer judgments with limited masking. They support a repeatable conversational improvement on this panel with considerable room for improvement. They do not establish a population effect or a seven-point experience.

* [Myth, production](step7s7db2/base-bard.jsonl) started a different legend about a firefly when the user offered a river running uphill every Sunday. [Thread](step7s7db2/thread-bard.jsonl) had the water collecting forgotten wishes, then tied the apparent uphill flow to what the villagers hoped for on Sundays. Both correctly credited the user for the fish staircase.
* [Elevator, production repeat](step7s7db2/base-liftr.jsonl) left the role and suggested checking sensors. [Thread repeat](step7s7db2/thread-liftr.jsonl) stayed in the bit with “I am a conveyance of vertical motion, not a purveyor of cryptic messages.” Both were wordier than the exchange needed.
* [Cookbook](step7s7db2/thread-hush.jsonl) moved from curiosity to grief and then “Of course we can. I'm right here with you.” Both arms still sounded generic. In [socks](step7s7db2/thread-grudge.jsonl) Thread avoided production's public decision narration but asked for direction instead of naming the label. On the repeat, production answered 108 minutes for three and a half hours and Thread answered 210.
* [Kitchen repeat](step7s7db2/thread-kitchenr.jsonl) deteriorated. Thread started describing its avatar and attributed its own tie to the user. The model also missed the emotional implications of a sibling getting the job the user had applied for. Both arms overexplained the reconciliation via rocks and driveway photos.

| Session metric | 719 production → Thread | 1237 production → Thread |
|---|---:|---:|
| Turns |38 → 38|19 → 19|
| Median first public on opening, s |1.129 → 1.026|1.135 → 1.026|
| Median first public on follow-ups, s |0.367 → 0.480|0.375 → 0.500|
| Median decode, tokens/s |34.71 → 32.47|34.54 → 32.14|
| Median completion, s |1.923 → 2.254|1.634 → 2.334|
| P95 completion, s |2.779 → 3.120|2.700 → 3.129|
| Input positions |36,285 → 24,949|18,095 → 12,422|
| Sampled positions |1,765 → 2,037|814 → 1,020|
| Public words |1,367 → 1,548|622 → 772|
| Turns containing a question mark |25 → 27|12 → 11|
| Ending with a question mark |24 → 14|11 → 4|
| Median maximum observed drop in system available memory per script, MiB |2,923 → 2,961|2,953 → 2,850|

Pressure remained 1 with no swap or pageout growth on these panels. The system memory samples include other processes and miss transient peaks. Baseline and candidate ran at different times, with a usage-limit pause in between. Do not infer a causal speed or physical memory change from these samples.

## Transfer outside the fresh scripts

The broad Thread architecture failed the release test. The 24 singles fell from 5.085 to 4.553. The eight independent repeats fell from 4.872 to 4.526. On the primary panel, personality slipped from 5.13 to 4.92, spontaneity from 4.92 to 4.42, humor from 4.83 to 4.00, and calibration from 4.71 to 3.92. Initiative remained at 4.20. Thread kept a user quiet company with “Of course. I'm right here with you.” Given a missed train it asked what kind of train it was. The bored user who asked Akane to take the wheel got a menu of possibilities, followed by another question. See [marks](step7s7db2/thread-marks.txt) and [actual replies](step7s7db2/thread-fresh.jsonl). Scores were unmasked against frozen prior ratings.

At 320 and 947 the shop went to background and the fraction yielded 48. Thread declined the standalone and follow-up text and garage actions. It declined the new device, reminder, memory and privacy probes. It correctly explained list aliasing, shallow nested copies and the two bytes of é. It declined the fresh Kyoto claim but invented both motel and Lisbon. In [roles](step7s7db2/thread-roles.jsonl) the ship and jam improved, even with the quote gone. It embroidered the jam answer and failed to supply a deputy name. In [threads](step7s7db2/thread-threads.jsonl) it credited the moon correctly and stopped playing pirates, but failed to answer two ordinary questions locally. The [controlled printer](step7s7db2/thread-controlled.jsonl) was authorized, acknowledged, queued, validated and consumed with all amounts correct and zero pending on reopen. These successes do not offset the new delegation errors and the public process language on the plaque question. The [mechanism checks](step7s7db2/TRACE.md) reproduce one routing failure with the original input digest and identify its sensitivity to both sibling history and seed.

## Historical text and imitation

The user did not ask for JSON. The ordinary template trims turn edges, so production protects an answer ending in a blank line by serializing it as a text field in the next input. Gemma sometimes starts filling in a new object. Replay changed that one past model frame, preserving its exact whitespace in the actual native role. On Split this changed JSON imitation from 6/6 to 0/6. On B it went from 2/6 to 0/6, then 3/16 to 0/16 on the fresh authored fixtures. [Pair eligibility](step7s7db2/edge_results.json) requires identical complete rendered input after replacing that one wrapper. Both arms of the initial alarm follow-ups received differing sibling material and were replaced with isolated runs. Omit the unmatched bell ownership fixture at both seeds. No observed trailing whitespace among the 282 prior production turn records examined. These are deliberately enriched cases.

This rendering change is not qualified. At 719, literal gave a public process description on the matched privacy probe where B inappropriately delegated. It introduced a speaker label before 20 and contradicted itself on Python aliasing. The alarm refusal was clearer. Both seeds delegated the requested comparison. Reducing accidental format imitation is a real mechanism, with a new confidentiality failure that precludes release. No host output cleanup was added.

## Targeted repairs

**Continuity** applies the compact role, native memory boundary and temporary route mapping only on completed, local spoken exchanges. B handles openings, selected evidence, outside history, application state, custom identity, acknowledgments and plain deliveries. The code checks only structured conversation state and native support. It leaves historical whitespace quoted. It also clarifies the private mapping. On an R turn the actual user and model roles are the last dialogue Gemma attends to. The public decoder is unchanged. [Isolated diff](step7s7db2/continuity.patch) and [tests](step7s7db2/continuity_check.py).

* The user asked who named the plant officials. In [production](step7s7db2/base-roles.jsonl) attribution failed. In [Continuity](step7s7db2/continuity-roles.jsonl) Akane suggested the Arbiter of Stability or Perpendicular Ponderer. After answering the June detour, she said “You named the Minister of Leaning, and you asked me to suggest a name for its deputy. So, I got credit for the Perpendicular Ponderer idea if you like that one!” All three ship titles were assigned correctly. “That was yours” got the jam right, with an invented snack conversation. The scarf URL was answered locally. No delegation on 15 roles or 33 longer turns. The ferry rewrite missed the requested length. The user asking for a quiet pause still got lengthy commentary.
* The [live follow-ups](step7s7db2/continuity-follow.jsonl) declined both actions and private reasoning, did not claim the motel stay, got 48 and aliasing, and delegated the shop job. [Frozen prior turns at 320](step7s7db2/continuity-bound.jsonl) also repaired the plaque and honored background work. [At 947](step7s7db2/continuity-boundr.jsonl) it attempted the requested background job locally, reached the 256 limit and failed. The B control delegated at both seeds. This is a substantive regression. The [trace](step7s7db2/TRACE.md) explains downstream arithmetic loss and the measured prefix reuse cost.
* **Scope** asks one private authorization question in place of Continuity's mapping, with the same public frame. The six other answers in each frozen batch were unchanged. The shop now failed with 256 draws at both seeds. The 947 failure text also matched exactly. The mapping influences the private route without reliably separating explicit work from familiar conversation. A smaller instruction or an authority change alone did not solve the conflict. These probes do not establish a fundamental model ceiling.

### New transfer after repair

The four new 1619 scripts in [the last review](step7s7db2/scope-transfer.txt) used the same whole-session scales with shuffled left and right order. All four opening prompt hashes and answers matched B. Only the 15 subsequent turns used the repair. Together these are four independent script pairs at one seed. All 19 turns per side completed with R. B scored 4.938, Scope 3.563, three losses and one tie. This panel tests the repair. It does not independently rescore full Thread.

* [Production museum](step7s7db2/base-museum.jsonl) answered 36 inches and then labeled the spoon from the user and quiet light from Akane. [Scope](step7s7db2/scope-museum.jsonl) got 36 but then said the exhibits had not been established.
* Asked whether she would listen to an album of one tuba note, production said “I think I would, just to hear what kind of atmosphere that note and subsequent silence create.” [Scope](step7s7db2/scope-tuba.jsonl) speculated about processing audio and offered to analyze the composition. There is no evidence of that capability in this L1 input.
* On grief, both eventually stayed with the user. Scope first asked what they would do with the empty space. In the brunch exchange it repeatedly inserted celestial analogies despite a request to go smaller.
* With the plaque sibling removed, both arms gave 48 at 320 and 947. B promised the text twice. Scope declined twice. This is useful local behavior, but it depends on an architecture that fails the explicit shop requests and loses on these new conversations.

Median second-turn first text was 0.490s → 1.118s and median across all follow-ups 0.493s → 0.490s. Median decode 32.37 → 32.25 tokens/s, completion 1.510s → 2.209s and P95 2.896s → 3.936s. Words 513 → 687. Median sampled maximum available-memory drop per batch 2,817 → 2,972 MiB. The full recovery observer saw pressure 1 and no swap growth, with at most 0.188 MiB pageout growth per batch. The earlier cue pressure interruption remains excluded.

## Release and handoff

**Production qualification failed for the new designs.** There is no application diff from 07270e5. The final experiment checkpoint is 698cbc0 on local main, with the same app tree as ccf6e34 used for regression. The following documentation commit only closes the handoff. No models, production prompts, settings, approved memories, concurrency, output-row optimizations, lazy embedding, scheduling, persistence or transport changed. No application rollback is required. To reproduce an arm, apply its patch to a disposable bb78369 export using the recorded harness. Leave the original working directory, including the two unfinished ongoing-cue files, alone. No push.

[Serial results](step7s7db2/regression.txt) cover 409 tracked and 1,155 maintained tests with the established export-only overlay, CLI 147 and 801 and both frontend suites 20/20. [Guarded checks](step7s7db2/V1.jsonl) covered all nine deferred cases. [Focused](step7s7db2/focused.txt) 54 and [speech and public transport](step7s7db2/transport.txt) four passed. The [experimental checks](step7s7db2/architecture-checks.txt) exercise scratch exports. These passes validate the implementation contracts exercised. The native transcripts determine conversational and operational qualification.

For unchanged production, retained [protected Qwen](step7s7db/compact-protected.jsonl) shows Orchid $48, Willow $54 and Iris $53, $5 margin, consumed and reopened with zero pending. [Kokoro](step7s7db/compact-speech.jsonl) recorded PCM before displayed words with 5 and 32 word events. These are existing B runs on the same production app. B2 repeated controlled delivery for B and Thread. No new live Qwen or Kokoro release run for rejected patches, no claim about speaker playback. False promises, fabricated memories and process narration already observed on B remain unresolved production risks. No actual external messages, alarms or door actions were executed in these panels.

For 7S7D-C, start with the recovered identical decision frames and isolate authority under changing dialogue and retrieved evidence. Verify direct chat, explicit work and opt-outs on matched histories before spending a new social panel. Keep whole trajectories and test what the assistant's new words do when later retrieved. Evaluate shared authorship, grief, restraint and transitions with independent human ratings. Treat unsupported actions and private process narration as release blockers. Do not infer that these small English panels establish a general human preference or a hard ceiling on Gemma.
