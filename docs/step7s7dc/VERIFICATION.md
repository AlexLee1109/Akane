# Verification
Initial baseline app tree matches B2. See the release results and continuation below.

From root, use .venv/bin/python on macOS with local Gemma 4 E4B IT QAT UD Q4_K_XL, Qwen3.5 9B Q4_K_M, Kokoro, llama-cpp-python 0.3.38, Metal and macOS counters. Run bash docs/step7s7dc/check.sh ARM then bash docs/step7s7dc/series.sh base-gate ARM-gate. Use a fresh evidence directory copy without the target logs. Scripts open exclusively. Exports are archived from d1c37a8. Patches apply there alone. No other model owners or overlapping tests. Wait for complete and released. local_integration adapts CA only to put the synthetic store under each new export, enabling supported full profile replacement with resident weights. First request includes initial inference, subsequent scenarios warm weights with zero logical state, follow-ups retain context. Seed assertion runs inside _observe_native_input for every fit pass. The plan event is the inherited initialization default. Control modes use 320. Fit jobs validate exact origin then cancel before dispatch. Generated private-process claims refer to synthetic public utterances, never hidden worker text.

Diagnostic series so far from repository root with the commands above (each item is independent and runs serially).

    bash docs/step7s7dc/series.sh base-gate duet-gate binary-route verbs-route authority-route echo-route base-ground base-pressure echo-probe action-gate action-ground action-transfer base-transfer action-social

Run .venv/bin/python -B docs/step7s7dc/design.py ARM to regenerate a named isolated patch. probe.py builds decision-only comparisons from base-gate and echo-route, one final question per profile, using the baseline live opener as frozen dialogue. Do not count the first-turn opener in that probe. Full panels run the actual live opener. Action applies the chosen mapping without word-specific behavior. Simulated tail failures include mismatched cached ID, wrong context, position errors, native trim failure, cancellation, reserved ID, malformed separator/stop and failed sampler initialization.

    bash docs/step7s7dc/checks.sh
    bash docs/step7s7dc/series.sh close-gate close-transfer base-social

The review utility shuffles whole trajectories. audit.py counts routes against expected indices and measures frame counts (including acknowledgments), position totals, median timings and nearest-rank P95. First-after-load excludes model loading. Prep is the application's measured automatic preparation. Timing includes synthetic observer cost. Counts describe small scripted probes only. The prefill diagnostic measures one constrained decision, never scored as an actual conversation. All histories and findings are synthetic.

    bash docs/step7s7dc/series.sh current-gate current-transfer base-repeatgate
    .venv/bin/python -B docs/step7s7dc/finalize.py current
    bash docs/step7s7dc/check.sh currentrc
    bash docs/step7s7dc/series.sh currentrc-repeatgate currentrc-ground currentrc-pressure currentrc-social

RC tests of the dependency-free fake renderer use one position per byte and 8192 capacity. The first fixture ran out of simulated room on the long B control at 4096. A missing context fixture was rejected even earlier than expected by RC so the identity mismatch test now supplies a different capable owner. No production limits or legacy test expectations changed.

    bash docs/step7s7dc/series.sh currentrc-controlled currentrc-protected currentrc-failure currentrc-speech unprimed-social
    .venv/bin/python -B docs/step7s7dc/compare.py

The first controlled trial failed at zero delivery draws because the observer incorrectly checked the seed before lazy create_completion had set it. It left the synthetic receipt ready. See excluded-observer.jsonl. The corrected observer checks the requested model seed at entry and binding seed at actual sampler construction for plain delivery and all integration probes. Retain direct generate seed checks. No application handling or assertion on consumed state was removed. Both excluded logs are omitted by audit.py.

    bash docs/step7s7dc/series.sh base-retrieval currentrc-retrieval base-singles currentrc-singles currentrc-sessions base-sessions currentrc-repeats base-repeats base-returns currentrc-returns
    .venv/bin/python -B docs/step7s7dc/review.py currentrc singles sessions repeats returns
    .venv/bin/python -B docs/step7s7dc/audit.py currentrc

Each retrieval case has exactly one deliberate earlier session, the frozen B2 plant dialogue in sibling.json. Every scenario otherwise uses a clean profile. Compare the reference actual frames and selected evidence, never infer inclusion from the existence of a sibling. Ratings in *.marks use script name and the two digit groups in displayed order. Each digit is a 0–9 rating out of 10. Full scripts stay in their original order. The mask is partial because phrasing may identify an arm. One evaluator, no independent human or audio ratings. Machine measures are independent of scores.

For exported regressions run the following from root with a fresh scratch path and no other native holders.

    bash docs/step7s7dc/regress.sh /private/tmp/dc-checks-REVISION

This wraps CB regression.sh, native.sh vocabulary and summarize.sh. The tracked export includes the established verifier. The maintained export includes the original local tests, scripts, fixture data and the existing CB export-only overlay. Both exports must have identical app trees and match HEAD. No raw dirty checkout claim. The guarded vocabulary pass addresses the eight shared skips and one maintained reservation. Focused, speech transport, deadline and cancellation selections run separately. Use the project interpreter for all Python scripts and Node from PATH for frontend tests.

## Production and history

From repository root at 00d71b4 (or the same app tree with final harness files), in a clean evidence copy with output JSONL paths absent, run sequentially.

    bash docs/step7s7dc/series.sh production-localgate
    bash docs/step7s7dc/series.sh base-feedback production-feedback base-cross production-cross
    bash docs/step7s7dc/regress.sh /private/tmp/dc-checks-00d71b4

Production uses git archive HEAD app. The localgate export sets the checkout's concurrent admission request and TTS off in scratch. Jobs are paused, source checked and cancelled. Sequential default exports for all other native comparisons isolate the owner. No edits to the checkout's .akane-tts.json or runtime data. The real worker uses the protected sequential policy. The cross-session supplemental cases require both complete arms of sessions and returns. For each seed and each fresh profile, copy the first two full Wet Paint turns from the arm's own record into a previous conversation, then open a new one. Cross swaps the source arm. Inspect actual earlier_conversations in rendered frames, with the same current question on both. Do not include these diagnostic probes in the ratings.

For offline verification from docs/step7s7dc, with P=../../.venv/bin/python, run

    "$P" -B reconcile.py | diff -u reconcile.txt -
    "$P" -B summarize.py currentrc | diff -u summary.txt -
    "$P" -B results.py | diff -u results.json -

Do not compare elapsed times or IDs from new generations to these frozen logs as deterministic values. The scripts address the saved evidence first. Use a separate copy to repeat the generations.

00d71b4 passed both no-model CLIs 147 and 801, tracked pytest 413, maintained 1159, both Node 20, V1 9/9 including eight shared vocabulary skips and the maintained digest reservation. Focused 54, transport four, cancellation/failure/deadline 43. Counts overlap. See tested.txt, suite.txt, regression.txt with SHA-256, V1.jsonl, focused.txt, transport.txt, cancellation.txt. No changes to the CB overlay or existing tests.

## Supplemental controls

    .venv/bin/python -B docs/step7s7dc/extra.py
    .venv/bin/python -B docs/step7s7dc/develop.py
    bash docs/step7s7dc/series.sh production-technical base-technical production-origin base-origin

Technical key in order is 54, 51, 57, 9, $30, yes, Jo, [6, 9], deduplicated set, [2, 4, 6]. All direct. Isolate uses first-turn native inputs and an identical frozen two-line jam history. No approved data on this frozen reconstruction. On the fraction only, read two raw digit logits at sample number three, after branch and separator. This is a relative first-token preference, not a normalized probability or evidence of a reasoning trace. Read before applying penalties. Only isolate uses this observation.

    bash docs/step7s7dc/series.sh production-isolate retained-isolate steady-isolate bare-isolate heritage-isolate nonpolicy-isolate lean-isolate
    .venv/bin/python -B docs/step7s7dc/supplement.py

Retained resumes the same generator with the new sampler but without the verified cut. Steady uses greedy public sampling. Bare removes priming. Heritage uses the complete original identity and guide with the current routing policy. Nonpolicy omits the semantic system routing paragraph for diagnosis only. Lean reduces voice density with other controls unchanged. Cadence takes literal edges from the last three model answers to address recurring starts and ends. Ensemble combines Lean and Cadence. Research patch diagnostic labels are inherited, use sampler events for measured temperatures.

    bash docs/step7s7dc/series.sh production-ownership lean-route heritage-route cadence-social
    for arm in cadence lean ensemble heritage; do bash docs/step7s7dc/check.sh "$arm"; done

First Cadence fixture failed 8 simulated empty-history paths when reading an unavailable window length on a fake binding. Avoid this access when there is no history. All 42 plus 13 per arm then pass in continuation-checks.txt. Kept original assertions. The edge-window diagnostic intentionally changes the single-opening rule in test_local_exchange.py, so cannot ship as-is. Fixed-input route stability uses decision frames only. The generation after a fresh opener can have a different input. Never treat its equal decision as a fixed-input match.

The frozen ownership matrix alters exactly Your to My on the same prior model reply with zero saved quotes. No actual retrieval. Inspect production-ownership.jsonl. The comparison isolates imitation and cannot establish whether the system stored anything. To regenerate interim results with a live run, results.py --interim labels unfinished logs pending. Final audit requires all non-excluded logs complete and released.

    .venv/bin/python -B docs/step7s7dc/new_panels.py
    bash docs/step7s7dc/check.sh front
    bash docs/step7s7dc/series.sh front-route lean-social production-handover base-handover

    bash docs/step7s7dc/series.sh base-shorts production-shorts production-longer base-longer
    .venv/bin/python -B docs/step7s7dc/review.py production shorts longer
    .venv/bin/python -B docs/step7s7dc/summarize.py production

Additional marks use whole-script pairs in the same order as the review tool. Use supplement.py and results.py to verify the effective inputs. Localgate, handover and other fit panels never execute a job. Controlled and protected do execute the approved worker path.

The six original tracked and maintained logs are in regression-logs/ with .txt appended. results.py checks their bytes against regression.txt. The no-model logs include simulated pressure and failure tests, plus expected unavailable TTS in model-free exports. Consult currentrc-speech.jsonl for native speech. The checkout runtime settings were inspected separately. Independent model owners, automatic async delegation, Metal, 4096/2048 contexts, concurrent request enabled locally, 144 s local timeout and local TTS disabled. In isolated default runs sequential policy and its 120 s allowance apply. No changes to settings.

The supplemental summary is reproducible with summarize.py production. There are 12 follow-ups per arm on longer plus two on handover. Reconciliation checks that the preceding public utterance is present for each. No user memory, live account data or hidden model reasoning is required.
