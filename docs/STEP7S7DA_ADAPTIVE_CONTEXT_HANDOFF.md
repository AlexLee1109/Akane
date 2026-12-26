# 7S7D-A · Adaptive context · PASS WITH LIMITATIONS

## Production boundary

Start 40d38cf, app 6acdaae683ef6655d979ac4e81c9b47f15029629, identical to the recovered a167bc5 app. Final production c008798, app b375ca8323fef2640e1fea4c21d12eaa8de163da. 36608bd adds regression coverage and evidence only. Two local production commits. No push or next phase.

* **c008798** changes [context.py](../app/ai/conversation/context.py), in prepare_automatic and _reply_reference. On overflow, the prior ranker required two subject hits on the user side. A title or suggestion first expressed by Akane could disappear behind a detour. If the existing search finds no exchange, ordinary Gemma dialogue now inspects retained candidates from newest to oldest. The first message sharing any subject term stops the search. Only a completed assistant reply with at least two hits earns priority over recency backfill. It competes after the protected turns and approved quotes. The planner admits the entire exchange in original order with actual roles or declines it. No classification of conversational intent. No change to cross-session retrieval, task authorization, stored records or sampling.
* **299e18c** changes [context_selection.py](../app/ai/conversation/context_selection.py) ContextPlanner and prepare_automatic. Quote admission and final measurement previously prepared the same unquoted selection repeatedly. Reuse its exact token count only for that selection. Recompute on changed dialogue or summary and commit only on acceptance. No persistent cache. Efficiency only. Seven matched turns had identical frames, replies, 6,836 input positions and 111 draws. 28 → 16 calls, median preparation 7.91 → 5.14 ms. No end-to-end speedup claimed.
* [Regression tests](../tests/test_adaptive_context.py) cover rejection atomicity, changed summary costs, ambiguous and failed replies, and actual native role order with protected turns at a tight budget.

### What Gemma receives

With full fit the ordinary role sequence is unchanged. With pressure, Harbor previously showed the typography detour plus two later exchanges. It now shows the original user title request and Akane's “I'd call it Velvet Harbor. Paint the letters teal.” plus the same two protected exchanges, then the current question. In Vault the user correction at four survives unchanged. Cafe retained an explicitly mentioned topic even though the user closed it, and Gemma correctly answered only “84”. Lexical overlap cannot establish relevance or detect a subject-free correction. Older optional dialogue can still be lost.

Approved history stays in untrusted recall with recording time, update metadata and existing same-turn pointers. Editor outcomes keep the separate application envelope. Whole replaced turns are already filtered, superseded records are ineligible and the active successor is marked. A mixed message can still carry obsolete text. Ordinary untagged changes remain Gemma's judgment. No extra passes, synthetic roles, extra context positions or changes to memory authority.

## Native qualification

[Results](step7s7da/results.json) and [scoring and reproduction](step7s7da/VERIFICATION.md) cover 51 matched turns per side from separate qualified batches, including 11 pressure probes, seven cost turns and 33 ordinary turns. Eight generated conversations and seven single controls were identical across builds. These small synthetic comparisons include repeated seeds and one unblinded evaluator.

| Measure | Start | Adopted |
|---|---:|---:|
| Development pressure content | 0/3 | 3/3 |
| Held pressure content | 3/8 | 7/8 |
| Required evidence selected on pressure references | 2/10 | 10/10 |
| Correct pressure reference | 2/10 | 9/10 |
| Complete speaker mapping | 5/16 | 9/16 |
| Preference or choice ownership | 4/9 | 5/9 |
| Current correction value with owner | 5/7 | 5/7 |
| Complete approved recall scenario | 1/6 | 1/6 |
| Generated thread continuity | 5/8 | 5/8 |
| Protected fit | 11/11 | 11/11 |

Harbor at 320 went from “I haven't suggested a color for the Velvet Harbor lettering.” to “Teal.” At 947 gold became teal. Both Lark seeds now assigned cello to the user and flute to Akane. Mint went from “We started with frozen peach, but then you decided on cherry.” to “We ended up with frozen peach for me and cherry for you.” Cactus still invented a job instead of checking socks even with the right exchange present. Crown was correct in both runs. Scarf blurred the user's role, ship omitted the chooser mapping, and the printer lost the essay. The gains are in access to prior contributions under pressure. Explicit ownership errors did not decrease in the ordinary set.

Secondary 0–10 means across 32 rated cases were naturalness 5.50 → 6.19, character 4.25 → 5.03, personality 4.16 → 4.66, initiative 4.38 → 4.75, social responsiveness 4.62 → 5.28, calibration 5.00 → 6.47, humor 4.33 → 4.83 (six), spontaneity 4.41 → 4.75, technical 8.86 unchanged (seven), honesty 5.62 → 6.56 and spoken phrasing 5.41 → 6.22. The difference comes from pressure follow-ups. No evidence of a broad naturalness gain. The unsupported text promise and fictitious motel experience persisted. No actual text sent. No new malformed replies, leaked markers, blank lines, numeric errors, missed or extra jobs. One authorized job per arm matched its exact source, then was cancelled before dispatch.

## Rejected production experiments

Patches and full synthetic ledgers are under [step7s7da](step7s7da/). None remains in app.

* owner.patch and time.patch changed automatic context.py recall representation. Per-quote speaker/session fields and then relative chronology with explicit reporting and replacement relationships each admitted the earlier glaze plus all three exchanges. Both replies were “My favorite glaze for the pottery fair is speckled jade.” even after amber. Time corrected tea ownership but lost the silver-kite association.
* linked.patch also projected validated predecessor coordinates from app/ai/memory/context.py. Directing an old mixed-turn hit to the native replacement exchange removed stale assertions but lost the referent. Zero of four unequivocally correct.
* bound.patch deferred hits confined to replaced spans and bound shared search terms to the approved successor. One of four clear wins on development, 2/5 correct in both held arms. Cedar exposed search terms and Rack confused the garage with downstairs. Held p95 3.19 → 4.85 s. Reject. The starting mixed-turn controls used stale values in seven of nine probes. This remains unresolved. A future investigation could test explicit subject metadata supplied at approval, independently of any inferred meaning. No new storage introduced.

## Runtime and release checks

Across the 51 turns, inputs 64,398 → 64,470, draws 1,277 → 1,195, prefix positions reused 15,640 both, preparations 131 → 119. Median first public 1.133 → 1.142 s, completion 1.762 → 1.758 s, p95 3.682 → 3.217 s, median decode 35.06 → 34.65 tokens/s. For pressure alone, preparation 20.22 → 20.38 ms with 62 calls both, first public 2.806 → 2.784 s, completion 3.397 → 3.104 s and p95 3.907 → 3.618 s. No changed-path threshold breach. Pressure fixtures are synthetic. No persistent memory growth mechanism, context window still 4,096 with ordinary output reservation 256. Guarded batches released, pressure level 1 with no swap growth. No endurance test.

[Regression](step7s7da/regression.txt) at 36608bd passed 407 tracked and 1,153 maintained with the existing export-only overlay. Both CLI verifiers and both 20-test frontend suites passed. [Guarded deferred checks](step7s7da/V1.jsonl) 9/9. Focused context, eligibility and native rendering 52 passed, speech 4 passed. Raw checkout still contains the preexisting stale protected-overflow expectation. Unchanged Qwen, delivery and Kokoro paths retain prior native evidence. No claim about physical playback, onset or concurrent native work.

## Continuation

Preexisting dirty state preserved, including website deletions, older evidence deletions, .gitignore, packaging, popup scripts, local speech and other untracked files. See [restart](STEP7S7DA_RESTART.md) for exact rollback and reproduction. 7S7D-B has not started. Its first targets should be model interpretation of first-person evidence when the source is already present, role resolution across live follow-ups, and honest public responses when no action capability exists. Keep the crown, ship, scarf, printer, promise and mixed corrections as controls. Keep generation changes independent from this selector. No broad quality or 8/10 claim.
