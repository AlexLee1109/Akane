# Verification
Initial baseline app tree matches B2. All tests outstanding.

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
