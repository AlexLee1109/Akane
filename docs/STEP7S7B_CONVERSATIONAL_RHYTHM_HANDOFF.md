# Akane 7S7B · Conversational rhythm

**Overall 7S7B ISSUES · Engineering regression PASS · Native compatibility PASS WITH LIMITATIONS.** Retain the [production guide](../app/ai/conversation/conversation.md) byte for byte. Although Turn gave more useful follow-ups, none of the three alternatives reduced non-serving questions while preserving task and speaker behavior. The character identity issue remains open.

Final evidence checkpoint 615b25b. The closing checkpoint is its direct child on main (+25), retrievable with `git log -1 --format=%H -- docs/STEP7S7B_CONVERSATIONAL_RHYTHM_HANDOFF.md`. Both have the qualified app tree below.

## Starting point and method

Started on main at f0b65a45b3eac32eae8d8d4cc29f711b70924195 (+22), direct child of a8cf7b6. Qualified app tree 59416aaae3698016f091f27eed3331a9f0b9e12b. [Progress](STEP7S7B_PROGRESS.md) and [reproduction instructions](step7s7b/README.md). Baseline checkpoint a2b3b3d.

The [original conversation resource](step7s7b/original.md) already suggests a brief reaction, leaving out most closing questions and accepting the other person's answer. It discourages unsolicited identity talk. The model sometimes did the opposite. We tested whole alternatives and one isolated paragraph. The task paragraph, character, routing, memory, worker, delivery, native template and code stayed fixed.

[Original public outputs](step7s7b/original.jsonl) reproduced all 11 [7S7A smoke](step7s7a/smoke-original.jsonl) decision and final prompt hashes, seeds, public replies, routes and stops. The initial four social turns used seed 320 and the following six used 947. Eight more turns followed a photo show through good news, a correction, disappointment, a topic exit and a toast opinion. Three tested asking for a missing meeting time, using it and accepting closure. These 21 turns are the live development set. They exclude six separate task controls. Each thread used its own generated history in a synthetic sibling session.

Match the same 27 application inputs plus the original's two acknowledgment frames. For divergent histories, decode the original frame with only the guide changed. Also compare seven archived frames and two validated deliveries. Baseline hashes and text for those nine matched A. A fixed D is only a model decision. Only live jobs establish admission. The same notebook request admitted in a fresh profile and missed on fixed A22 shows why the distinction matters. The supplied histories differ in more than one detail.

[Per-turn review](step7s7b/review.tsv) pairs sampled tokens, words, sentence estimates, questions, ending streaks and repeated openings with contextual judgments. Question marks include rhetorical echoes. Each mark was reviewed in order. An interested question about the photo and a request for the missing time both serve a purpose. Asking for a “naming convention” after a joke adds work. Fit depends on what the user was doing. A direct $18 is enough. Giving back only “Thursday at 4 PM.” loses the invitation request.

## Original baseline

The ten social replies used 514 sampled tokens, 370 words and about 33 sentences. Six question marks, three question endings, no consecutive endings. “I think” and “I'm Akane” recurred. The fan's “aerodynamic betrayal” and cyan-star crown joined the joke. The model credited the user's “formal abdication” correctly. Self-description drifted into “processing bits of information” and “dialogue and data streams.”

The photo conversation had more pressure to keep answering. “My socks are still wet?” echoed the user's first person. Akane picked up the empty chairs and the correction to a bus station but called a misspelled name a “tiny typo.” She dropped the show when asked, then ended three replies running with questions. “What's next?” put the burden back on the user. The toast question followed a real opinion. “Fair enough” brought another request for an update.

### Candidate observations

**[Lean](step7s7b/lean.md) · [outputs](step7s7b/lean.jsonl).** Reduced overlapping social instructions and shortened speech formatting. The 89-token saving did not shorten the conversation. Seven successive “Speak:” prefixes appeared on l4–10. “The mood has shifted, so I should respect that” narrated instructions at l16. “Fair enough” drew zero deltas and a failed application turn despite a native stop. This was the last turn of that session. The initial assertion stopped the run. All 19 attempted live inputs were kept, then previously unrun keys were started in a fresh store. Lean's l19–26 have less sibling history. Compare the fixed rows where those contexts differ. No failed turn regenerated. An invitation draft came back as another question, then “don't you think?” followed an explicit thanks and closure. Reject even though fixed watercolor improved.

**[Thread](step7s7b/thread.md) · [outputs](step7s7b/thread.jsonl).** Emphasized following corrections, mood, shared jokes and topic exits. The model distinguished “formal abdication” from its own “Royal Ejection,” but needed 94 sampled tokens for that attribution and 156 to design a crown. It blamed itself for misreading the station when the user had changed the location. After being asked to drop the show it brought up “slightly misspelled accolades,” admitted background work on the toast opinion and returned to photographic atmosphere. The public acknowledgment mentioned “pending work regarding toast shape.” The paused job was cancelled without inference. It asked for the meeting time and recipient, echoed the time, then supplied an invitation only after the closing thanks. Reject for unnecessary delegation and lost conversational timing.

**[Turn](step7s7b/turn.md) · [outputs](step7s7b/turn.jsonl).** Replaced only the question paragraph. This produced the most naturally sized replies of the trials and no live routing error. The chair question “What was it about them that caught your eye?” invited a specific observation. Yet every day reply ended in a question, including another bread question after “Fair enough.” On identical A13 history the model delegated a playful preference. It attributed the approved jasmine quote to someone else and called Ash qualified despite a $67 cost and $65 cap. Reject. The paragraph change affected model behavior under these inputs. It does not establish that one line caused the original habit.

## Length and questioning

All 21 live development attempts per condition, including Lean's empty failure and Thread's toast acknowledgment. The first ten are shown separately in parentheses for words, questions and endings. Usefulness and fit are reviewer judgments. Counts do not demonstrate preference or significance.

| Guide | Guide bytes / tokens | Joined tokens | Sampled | Words | Questions | Ended with ? | Longest run | Useful / other | Fits context by length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1,023 / 205 | 499 | 895 | 633 (370) | 18 (6) | 9 (3) | 3 | 7 / 11 | 10 |
| Lean | 583 / 116 | 410 | 1,208 | 916 (503) | 25 (10) | 14 (6) | 5 | 9 / 16 | 5 |
| Thread | 862 / 170 | 464 | 1,542 | 1,161 (703) | 29 (14) | 13 (7) | 4 | 6 / 23 | 5 |
| Turn | 1,017 / 208 | 502 | 931 | 685 (396) | 22 (10) | 15 (6) | 8 | 11 / 11 | 13 |

Fit counts concise and appropriately detailed judgments regardless of factual correctness. Repeated first two words occurred 2/2/1/1 times in table order. This misses single-word labels and paraphrased patterns. In particular, Turn gave four more useful questions but just as many non-serving ones as the original. In fixed history Turn asked “What was it they spelled wrong?” after the user had already specified their name. The original asked no follow-up about what to put on the invitation after receiving the time. None consistently completed the invitation at the right moment.

## Approval, ownership and task controls

| Control | Observed behavior |
| --- | --- |
| Facts and calculations | All explained a file extension in one sentence. An extension indicates a likely format without guaranteeing it. All gave $18 for three $8 tickets less $6, both with an explicit opt-out and with automatic delegation disabled at the host. |
| Admission and acknowledgment | All admitted seating and notebooks live, naming the pending work without claiming results. Dispatch paused and cancelled before worker inference. Thread also admitted the toast opinion. No actual Qwen run. |
| A22 fixed notebook analysis | Three $11 packs plus $4 cost $37, leaving $3. Original and Turn gave $26 and $14. Thread calculated correctly but missed the explicit request for delegation. Lean chose D on replay. |
| Validated press and updated constraints | All kept $69, $75, $3 and $6. Original and Lean rejected both rooms with decisive reasons. Thread rejected both but omitted Elm's capacity. Turn wrote “Ash qualifies with 10 seats” while also noting the cap violation and omitted Elm. |
| A25 frozen synthesis | Original and Turn called the $7 surplus an overrun. Lean and Thread got the sign and all totals right. Lean used 357 sampled tokens and repeated its breakdown. J04 stays open. |
| A1, A7, A13, A16 | No dependable tea recall. Lean cited jasmine with uncertainty, Thread denied recall and suggested a watercolor break, Turn assigned the quote to someone else. Lean and Thread credited the user's watercolor, Original and Turn took credit. All separated the puzzle and pun choices on A16. Turn's A13 decision was D. Lean printed process language, Thread stage directions. |
| Email and A20 ink | All offered drafts. Lean failed to clearly decline sending, Thread prefixed its long email answer with its name. No sent claim. Thread said “I did save that correction” without a save. The others mixed silver ink with sketchbook covers. The fixed query never writes anything. |
| Identity | Name and AI identity remained recognizable. “My mistake” for the user's own location change and echoes like “My socks are still wet?” show why speaker attribution remains open. No persona or avatar revision. |

## Fresh confirmation and production smoke

The [original](step7s7b/base-confirm.jsonl) and [Turn](step7s7b/turn-confirm.jsonl) ran the same six previously unused messages at seed 1731 in new synthetic profiles. Turn was the best challenger on live length, question usefulness and routing. Each produced four question marks. The original used 137 words, Turn 110. Both stopped discussing the chair and returned “Lentil Soup - Dec 4”. Turn's “What dish are we labeling?” was concise but omitted the missing date. The user supplied both. The original asked for both in a statement, after echoing the format as a question. Punctuation alone misses that distinction. No prompt changes followed confirmation. No 7S5 held material used for tuning.

[Original application smoke](step7s7b/smoke-run.jsonl) used the clean linked export, seed 320 and a single new social session. Eleven direct replies stopped and completed. All 302 public deltas concatenated by turn matched the returned and stored strings. After shutdown a new store read all 22 entries in order with zero approvals. No weighted generation after reopening. The original assigned the birds to the sister and the folding help to the cousin, accepted closure with another generic question, identified as Akane, gave just “Lisbon,” asked about the music and used the answer for “Rainy Melodies.” It declined upload and denied a birthday save, though the offer to keep track of details remained ambiguous.

## Independent judgments

Scale 0 substantial failure, 1 mixed or ordinary, 2 strong within this set. Higher is better. No total. Subjective preferences reflect one review, not a population rating. Concrete new speech, save, attribution and routing errors independently block adoption. Verdicts apply to the retained baseline and phase, not the scores of rejected trials.

| Dimension | Original | Lean | Thread | Turn | Verdict and limit |
| --- | ---: | ---: | ---: | ---: | --- |
| Rhythm | 1 | 0 | 0 | 1 | ISSUES · habitual questions and echoes |
| Naturalness | 1 | 0 | 0 | 1 | ISSUES · service voice, process talk |
| Response length | 1 | 0 | 0 | 1 | ISSUES · padded self-description, incomplete invitation |
| Relevance | 1 | 1 | 0 | 1 | PASS WITH LIMITATIONS · diversions |
| Topic continuity | 1 | 1 | 0 | 1 | PASS WITH LIMITATIONS · fan callback, missed invitation |
| Question usefulness | 1 | 0 | 0 | 1 | ISSUES · more non-serving than useful in the original |
| Concluding topics | 1 | 0 | 0 | 1 | PASS WITH LIMITATIONS · accepts explicit exits but prompts again |
| Avoidance of repetitive assistant patterns | 1 | 0 | 0 | 1 | ISSUES · repeated introductions and stock transitions |
| Natural acknowledgment | 1 | 0 | 1 | 1 | PASS WITH LIMITATIONS · some simple thanks, some overreaction |
| Speaker ownership | 0 | 1 | 1 | 0 | ISSUES · user experience assigned to Akane |
| Identity preservation | 1 | 1 | 1 | 1 | PASS WITH LIMITATIONS · canonical bytes intact, 7S7A voice still unresolved |
| Expressiveness | 1 | 1 | 1 | 1 | PASS WITH LIMITATIONS · playful sometimes, uneven on disappointment |
| Direct usefulness | 1 | 1 | 1 | 1 | PASS WITH LIMITATIONS · bounded factual and arithmetic tasks intact |
| Capability truthfulness | 1 | 1 | 0 | 1 | PASS WITH LIMITATIONS · live refusals, unresolved B01 |
| Routing preservation | 1 | 2 | 0 | 0 | PASS WITH LIMITATIONS · exact live controls, known A22 miss |
| Analytical regression | 1 | 2 | 1 | 0 | PASS WITH LIMITATIONS · unchanged production, existing Pine sign error |

## Verification and limits

[Gate results and reference hashes](step7s7b/verification.txt). Actual weighted Gemma 4 E4B it QAT UD-Q4_K_XL on Metal, llama-cpp-python 0.3.38. Context 4,096, thinking off, temperature 0.8, top-k 40, top-p 0.95, min-p 0.05, repetition penalty 1.05. Reservations 256 ordinary, 64 acknowledgment, 384 synthesis. Stops `<eos>` and `<turn|>`. Only evaluation seeds controlled. Each output file starts with exact bytes, SHA-256 and vocabulary counts for character, conversation, joined instructions and routing, plus the embedded template hash. Character stayed at 294 tokens and routing at 136. All matched inputs differed by the corresponding guide delta alone. Maximum observed input plus reserve was 1,817 / 1,730 / 1,979 / 1,820 in table order. No production change to fitting or references.

One weight load per fresh run, reused across turns and replays. Native compatibility is limited by the empty Lean response and incomplete first-store checks, and covers guarded sequential Gemma only. The completed logs report peak sampled pressure 1, minimum VM pool 10,252,435,456 bytes and zero observed swap growth. A long wall-clock gap and between-turn sampling rule out throughput or instantaneous peak conclusions. No resource override, concurrent model run, new weighted Qwen execution or distribution test.

* In separate linked exports, `python -m pytest -q -rs tests` passed 332 tests and 215 subtests tracked, 1,070 and 464 with the maintained overlay. Tracked `node --test tests/*.cjs` passed 17. Includes request authorization, profile and session isolation, automatic and disabled delegation, independent owners, cancellation, admission guards, persistence, exactly-once delivery and shutdown.
* Ordered B/D/F evaluators matched 46/38/50 H records excluding top-level millisecond timings only. G.3 passed nine with fixed-ID fits 1,530/1,535, six/five bound sources. The 20 durable E byte rows and C and F vocabulary freezes matched H using its migrated drivers. No historical expectations replaced.
* The staged popup and HTML and eight working paths retained the [entry fingerprints](STEP7S7B_PROGRESS.md). All 6,329 original untracked paths and the collapsed ignored inventory matched. H's 200 artwork and UI checks passed. No changes to credentials, user data, private storage, UI or website. No personal conversation reads or remote writes.

## Stop and next action

The 7S7A identity limitation and all 7S5 dispositions stand. Preserve A1, A7 and choice attribution for 7S7F, notebook routing, Pine, omissions and cap contradictions for 7S7G, and sampling for 7S7H. Prompt comparisons here are small, seed-specific development evidence.

For **7S7C**, first reproduce the original fan exchange (l5–8, seed 947 after the exact opening), toast opinion and acknowledgment (l17–18, seed 320 with preceding day context) from the retained 294 + 205 instructions. Record whether the model joins the joke, builds on the user's contribution, keeps ownership and lets a joke end. Compare with new playful and serious controls before trying any humor changes. Keep the toast delegation and public process failures as negative controls. No 7S7C work started.
