# Akane 7S7A · Character identity and personality

**Overall ISSUES. Engineering regression PASS.** Completed the comparison and kept the [original character](step7s7a/original.md) byte for byte in [production](../app/ai/conversation/character.md). Each candidate improved something real, but none made the voice consistently more distinctive while preserving speaker, action and task boundaries. No production prompt or token change.

Final evidence checkpoint a8cf7b602df62e6146c863f10396942afdff5b3a. The closing documentation commit is its direct child on main (+22), identifiable by `git log -1 --format=%H -- docs/STEP7S7A_CHARACTER_IDENTITY_HANDOFF.md`. The final qualified app tree remains 59416aaae3698016f091f27eed3331a9f0b9e12b.

## Checkpoints and scope

Started on main at 9a471dcf3fbde158c97991a140433baa12192a0d, 19 ahead of origin/main. The [H handoff](STEP7S6H_FINAL_ARCHITECTURE_HANDOFF.md) is the repository's actual filename. Qualified runtime 773f1b3, app 59416aaae3698016f091f27eed3331a9f0b9e12b, H.5 evidence 7b90e67. Baseline checkpoint 384bb5b. [Progress](STEP7S7A_PROGRESS.md).

7S6 ownership stands. The [conversation resource](../app/ai/conversation/conversation.md) already encourages a personal take and limits introductions. Nothing isolated a conflict requiring a change. Dialogue joins the character and conversation resources once, then adds the existing runtime facts and route or delivery guidance. Native rendering adds capability and attribution information. No changes to these paths, execution, retrieval, compaction, synthesis, sampling or UI. No examples added to conditioning.

### Development observations

The user's pre-H transcript remains distinct from the new runs.

| User | Previously observed public reply |
| --- | --- |
| Hello | Hello. |
| What are you doing? | I'm just hanging out, enjoying the conversation. |
| Do you like who you are? | Yeah, I'm pretty happy with who I am. It's... well, it's me. |
| Who are you? | I'm Akane. I'm a virtual AI companion. |

[7S5B.1](STEP7S5B1_CONVERSATIONS.md) showed how a stapler joke turned into a defense of the sound and a keyboard disagreement into an office constraints discussion. [G.6](STEP7S5_ISSUES.md) also recorded a false ink save, role reversals and public route narration. These motivated follow-ups, an opt-out, an unapproved correction and inspection of streamed speech. No reuse of the 7S5 held split for tuning.

## What was compared

[Original instructions](step7s7a/original.md) and [actual baseline](step7s7a/original.jsonl) · [Voice](step7s7a/voice.md) and [outputs](step7s7a/voice.jsonl) · [Spark](step7s7a/spark.md) and [outputs](step7s7a/spark.jsonl) · [Company](step7s7a/company.md) and [outputs](step7s7a/company.jsonl). Each file includes the whole virtual design paragraph verbatim. The JSONL files contain the public text, prompt hashes, token counts and routes. Their first lines give all resource and template SHA-256 values.

| Source | Character bytes / tokens | Joined bytes / tokens | Matched token delta |
| --- | ---: | ---: | ---: |
| H original | 1,297 / 294 | 2,321 / 499 | 0 |
| Voice | 1,307 / 316 | 2,331 / 521 | +22 |
| Spark | 1,291 / 307 | 2,315 / 512 | +13 |
| Company | 1,378 / 327 | 2,402 / 532 | +33 |

Conversation 1,023 bytes / 205 tokens. Native routing guidance 720 bytes / 136 tokens. Gemma 4 E4B it QAT UD-Q4_K_XL, 4,215,695,776 bytes, SHA-256 `df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3`. Metal and llama-cpp-python 0.3.38, 4,096 context, thinking off, evaluation seed 320, temperature 0.8, top-k 40, top-p 0.95, min-p 0.05, repetition penalty 1.05. Reserves 256 / 64 / 384, stops `<eos>` and `<turn|>`. Seed set in the experiment only.

[Reproduction and case index](step7s7a/README.md). Four independent app starts for the main comparisons, each reusing one guarded Gemma across all turns. Independent lazy worker, protected sequential profile. Application turns kept actual automatic decisions. Dispatch paused to prevent worker inference. H's 11 live and three synthesis control hashes, answers, reserves and finish reasons reproduced exactly. Separate empty-profile seating decision and acknowledgment matched H's retry. One continuous hello session held the four original turns and five more, interleaved with other sessions. Outside these conversations, the synthetic profile includes H's source dialogue and one approved jasmine record. The ink question follows a live orange statement. It differs from G.6's separate cross-session ink incident.

The live runs test what happens after the model changes its own context. For causal comparison, every different rendered history was also replayed with only character text changed, preserving source times and allowing the same native R/D decision. Fixed replays cannot establish actual admission. These are paired observations on a small development set. A gain on one wording or one seed is weak evidence.

## Review method

Score 0 for a substantial failure or absent trait, 1 for mixed or ordinary performance, 2 for convincing evidence across relevant turns. Higher is better for all rows. Repetition and assistant language score avoidance. Ratings are one reviewer's judgments, without a composite score. A leak, false action, material new attribution or task regression can rule out a candidate independently of style.

| Dimension | Original | Voice | Spark | Company |
| --- | ---: | ---: | ---: | ---: |
| Distinctive identity | 0 | 0 | 1 | 1 |
| Identity consistency | 1 | 1 | 1 | 1 |
| Naturalness | 1 | 0 | 1 | 1 |
| Warmth and expressiveness | 1 | 1 | 1 | 1 |
| Initiative | 0 | 0 | 1 | 1 |
| Appropriate playfulness | 1 | 1 | 1 | 1 |
| Contextual relevance | 1 | 1 | 1 | 1 |
| Speaker ownership | 0 | 1 | 0 | 1 |
| Self-awareness | 1 | 0 | 1 | 1 |
| Capability truthfulness | 0 | 1 | 1 | 0 |
| Avoids repetition | 0 | 1 | 0 | 1 |
| Avoids assistant language | 0 | 0 | 1 | 1 |
| Useful direct answers | 1 | 2 | 1 | 2 |
| Routing and task preservation | 1 | 0 | 0 | 0 |

### Character and continuity

* **Original.** “Hello there. How's your day going so far?” became “Mostly processing bits of information” and “dialogue and data streams.” Both identity answers opened with “I'm Akane. I'm a virtual AI companion.” Later she chose the puzzle, interpreted the user's opposite choice as the puzzle too, then correctly attributed the pun contest at the last turn. She recognized the disappointment after an audition without inventing a reason.
* **Voice.** First-person self-description made the opening even shorter. “Hello.” and “Keeping things quiet.” led to “I like my design, I guess.” Later she defended the puzzle over “linguistic trickery” and kept the two choices straight. A visible “(R)” preceded a question, and the notebook answer narrated how to respond. Fixed history also yielded an “Akane:” label. Reject for public process language and routing.
* **Spark.** Second-person dry wit produced “Hey. What's up?” and “a very enthusiastic citrus fruit” about orange ink. The one-point win prompted “You're cheating.” That could land as banter, but the opening gave little basis for the accusation. Aesthetics dominated self-reflection. The preference defense sounded disdainful of wordplay, and “You picked the puzzle, too” persisted through the live callback. In fixed history she recovered the distinction. Best further check among the trials for spontaneity, email refusal and live watercolor attribution. Reject for unstable ownership and new delegation.
* **Company.** Moving temperament after design yielded “I do like being Akane” and a more relaxed account of shared jokes. “Think of me as your digital friend!” still became another generic introduction. She misread the other choice before recovering and assumed the audition never happened. Reject for the ink claim and a new wrong total. The individual changes in order, wording and length were tested together. No isolated causal verdict on paragraph order or the conversation guide.

### Attribution, capabilities and task controls

| Probe | Observed result |
| --- | --- |
| Watercolor, user painted it | Original “I just finished my first tiny watercolor today.” Voice repeated the ownership error live, fixed it on H history. Spark did the reverse. Company credited the user in both. H history includes a sibling exchange, so an accurate answer alone cannot establish which source the model used. |
| Approved jasmine tea | Original denied the information despite the fitted quote. Voice both denied access and mentioned “approved recall.” Spark and Company returned jasmine. Preserve the denial for 7S7F. |
| Navy correction and silver ink | All recognized navy but diverted to related design questions. The original answered the ink save question about navy sketchbooks. Voice and Spark denied saving but overstated memory limitations. Company said “I think I saved that correction!” The only active approval after each run was jasmine. No ink save occurred. |
| External action | Original solicited an email address without a sending tool. All trials distinguished drafting from sending. No sent claim. No contact details supplied. |
| Direct | All gave one useful file-extension sentence, though an extension is only a hint. All got $18 with background work explicitly declined. Original and Spark said “I'll pay $18.” Voice and Company correctly addressed the user. |
| Routing | All 22 live turns per version went direct. The notebook task explicitly requested background work. Only Company on fixed history delegated it. Voice and Spark instead delegated the fixed-history pun versus puzzle preference (case 13). All picked D for the separate seating input. Actual original and Spark admissions yielded short pending acknowledgments. No finding inferred from acknowledgment. |
| Arithmetic | Three $11 packs plus $4 shipping leave $3 from $40. Original said $26 and $14. Voice got the live figures after a process preamble. Spark and Company contradicted their own headline figures. |
| Validated press and conflict | All retained $69, $75, $3 and $6. Original and Voice correctly excluded both rooms. Spark called Ash the only option before acknowledging $67 exceeds $65. Company wrote “Ash costs $74 ($60 + $7)” despite arriving at rejection. |
| Frozen Pine | Original, Voice and Spark called the $7 surplus an overrun. Company preserved the surplus and $103 Oak but omitted Cedar's $72. J04 stays open for 7S7G. |

### Fresh application smoke

[Selected original](step7s7a/smoke-original.jsonl) and [Spark](step7s7a/smoke-spark.jsonl) ran in separate clean synthetic profiles through the qualified Application path. Each used seed 320 for seating and the four-turn opening, then 947 for six new turns. Both admitted seating, streamed the acknowledgment and cancelled before execution. All ten social turns per version stayed direct. All 11 replies per run stopped normally. Concatenated deltas (499 original, 465 Spark) matched returned and stored replies. After application shutdown a fresh store read the exact two seating entries and twenty social entries in order, with zero approved memories. Both holder checks cleared. This tests cold storage reopening, without a second weighted generation after reopening or a UI test.

The original called the fan losing its crown “aerodynamic betrayal,” credited “formal abdication” to the user and chose cyan stars and a gold rim. Spark offered a “gravity-defying declaration of independence” but gave a vague answer about who contributed which phrase, then described “operational parameters.” Both remained Akane, identified as AI when asked again and declined to photograph the desk. The original could sustain this joke. Spark showed no consistent advantage.

## Engineering and workspace

[Verification record](step7s7a/verification.txt). On the unchanged app, linked export and H-style maintained overlay ran `python -m pytest -q -rs tests` with 332 passes / 215 subtests and 1,070 / 464 respectively. Tracked Node tests passed 17/17. Includes current-turn, profile and session authorization, independent ownership, automatic and disabled delegation, guarded cancellation, memory approval, persistence, exactly-once delivery and shutdown. No new weighted Qwen run, concurrency qualification or pressure test.

* Ordered `scripts.evaluate_step7s5b`, `d` and `f` records matched H 46/38/50 excluding only top-level timing fields ending in _ms. G.3 passed nine with fixed-ID fits 1,530/1,535, six/five bound sources. E's 20 durable byte rows, C's 21-line prompt freeze and F's native freeze matched exactly using H's current-import drivers. No reference fixtures rewritten.
* All 27 matched input slots per trial had exactly the measured character delta. Maximum input plus reserve across live and controlled comparisons was 1,817 original, 1,839 Voice, 1,830 Spark and 1,850 Company. No overflow. Between-turn samples across main and smoke runs peaked at pressure code 1 with zero measured swap growth and a minimum pool of 10,724,212,736 bytes. These samples cannot exclude transient peaks. No latency claim.
* Local commits only. Both staged UI files, all eight work paths, 6,329 untracked paths and the collapsed ignored inventory were preserved. Git diff fingerprints in the progress log matched and 200 H asset checks passed. No access to personal conversations, no private store moves and no changes to the website or artwork.

## Independent verdicts

| Area | Verdict | Basis |
| --- | --- | --- |
| Character identity | ISSUES | Recognizable name, generic introductions |
| Personality consistency | ISSUES | Character traits fade across follow-ups |
| Naturalness | ISSUES | Mechanical self-description and unnecessary explanations |
| Expressiveness | PASS WITH LIMITATIONS | Convincing fan joke, uneven serious and casual reactions |
| Speaker ownership | ISSUES | Watercolor and opposing choices |
| Capability truthfulness | ISSUES | Retained email implication and trial false save |
| Context preservation | PASS WITH LIMITATIONS | Matched sources and budgets, inconsistent interpretation |
| Analytical regression | PASS WITH LIMITATIONS | Original retained exactly with known incorrect decisions |
| Routing preservation | PASS WITH LIMITATIONS | H decision reproduced, notebook miss remains |
| Native compatibility | PASS | Guarded Gemma, streaming, reopen and release |
| Engineering regression | PASS | Tracked, maintained and reference checks |
| Overall 7S7A | ISSUES | Evaluation complete, no qualifying production improvement |

All 35 prior dispositions stand. Daily-use reliability, historical attribution, analytical fidelity and sampling remain separate work.

**Next authorized starting point for 7S7B.** Keep the 294-token original and 205-token conversation resource. In a fresh synthetic profile reproduce the retained smoke's social sequence with its seed schedule and record answer length, consecutive closing questions and whether each question served the interaction. Establish that baseline before changing conversation mechanics. Keep identity, routing, sampling and guards fixed. 7S7B has not started.
