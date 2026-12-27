# Verification

From docs/step7s7dc both ../../.venv/bin/python -B results.py | diff -q results.json - and ../../.venv/bin/python -B reconcile.py | diff -q reconcile.txt - matched. git rev-parse HEAD HEAD:app 00d71b4 00d71b4:app confirmed baseline. See ../step7s7dc/VERIFICATION.md for inherited configuration.

Run from root on the recorded hardware and project venv. Regenerate .json development stimuli and disposable patches with .venv/bin/python -B docs/step7s7e/dev.py and .venv/bin/python -B docs/step7s7e/design.py. Use an evidence copy with the corresponding target JSONL files absent. All runs use bash docs/step7s7e/series.sh followed by space-separated names below. Files open exclusively. Never reuse stores. Inputs with no local JSON use D-C fixtures. Inspect .venv/bin/python -B docs/step7s7e/read.py NAME. The worker observer replaces D-C's fixed seed and printer-only prompt assertion with per-case checks. Ignore the inherited plan's default seed and printer-specific totals flags on other tasks. Read work, sampler, budget, terminal, finding, delivery and complete. The initial task must be exact. Only public synthetic utterances, trusted prompts and counts are logged.

    base-dev base-skills
    base-qfare_617 base-qshift_1291 thread-dev

    speaker-recall base-past paired-past check-qfare_617 check-qshift_1291

The historical case loader uses frozen Current RC pairs from D-C sessions and returns, and only the first turn for missing. The live panel starts an actual second session after turn two. The D-C review utility resolves earlier evidence relative to its own directory. The first export-only test trial omitted scripts from the archive and the new fixture lacked turn_id. That caused two import errors and two fixture failures. With both restored, bash docs/step7s7e/screen.sh paired speaker thread check passed 27, two vocabulary deferrals. See screen.txt. No existing tests changed.

    perspective-recall lead-voice base-qboxes_617 base-qlogs_1291 base-qcode_617 base-qlogic_1291 base-qtie_617

Audit in docs/step7s7e with ../../.venv/bin/python -B audit.py. Pending logs are not counted. Actual seed is controlled at the model and checked at sampler creation, including each independent speech chain. Fit compares saved transcript against deltas in ca.turn and cancels authorized jobs while paused. For live workers the inherited dispatch pauses until source validation then unpauses to run actual Qwen. Reopen and recover in local_integration.py.

    credits-past opening-recall portrait-voice base-owners opening-owners base-live base-direct

The opening guard uses trusted revision and admission. Two synthetic perspective tests and two archive tests plus protected selections passed in screen2.txt via bash docs/step7s7e/screen.sh paired opening lead worker. For the earlier screen use the screen.sh at 911d16a, before adding opening_tests.py.

Local wall clock jumped forward during the baseline Qwen series (notably boxes/logs/code). Compare application monotonic elapsed time and counts. Do not infer real unattended wall time from those totals. No pressure guard relaxation. The Python test compares a literal mutable default, entered as a single-line function with both statements in its suite. Require no false evaluation order or loss of an explicitly passed list.

    roles-past team-qcode_617 team-qlogs_1291 team-qboxes_617 team-qlogic_1291 team-qtie_617

The first live launch reached the duplicate case-ID assertion before any generation, released and is retained as excluded-duplicate.jsonl. Both live and direct now suffix the two repeated case IDs with the seed. No inputs changed. Previously listed command lines indicate test families. Actual continued sequence after opening-owners was

    roles-past base-live base-direct portrait-direct portrait-technical base-singles portrait-singles portrait-sessions base-sessions portrait-singles2 base-singles2 base-sessions2 portrait-sessions2

After the restarted series, run

    archive-past archive-live bridge-owners bridge-recall team-qcode_617 team-qlogs_1291 team-qboxes_617 team-qlogic_1291 team-qtie_617

Use .venv/bin/python -B docs/step7s7e/ratings.py portrait mask singles sessions singles2 sessions2 to show shuffled pairs. Each marks row is the scenario name, then A and B scores with one digit per axis in the plan order. Replace mask with reveal to aggregate. All scores out of ten.

    twin-past twin-live safe-recall safe-owners format-replaybase proof-qlogs_1291 proof-qcode_617 proof-qboxes_617

Format-replaybase uses replay.py and real saved baseline answers, with the executor replaced only for controlled L1 evaluation. Match all findings and task IDs through the normal application machinery. These are not additional reasoning successes. Proof uses actual Qwen. Local time jumped again during native trials. A temporary idle sleep inhibitor was requested for a maximum of 1200 seconds. No power settings changed.

    first-voice linked-past linked-live base-live2 linked-live2 base-details safe-details

Run .venv/bin/python -B docs/step7s7e/later.py to produce supplemental cases and bash docs/step7s7e/twin.sh twin for the isolated two-pair fallback tests. 29 passed, two deferred vocabulary tests. Twin and Linked differ only by the extra grounding sentence on the paired prompt. Worker assessment uses worker_report.py. Team is the same reasoning change as Check, plus the Precise template.

The first controlled replay set seed once at the start of each job. The protected lease unloaded the model, so the actual sampler after return had a different seed. The first mismatch was 872737089 instead of 617. Discard the entire run as excluded-replay.jsonl. All real worker series used a per-stream seed and asserted sampler binding from inception. Corrected replay sets the requested seed on each new owner before generation and asserts equality at every sampler creation. Identity and host behavior unchanged.

To re-evaluate the stored comparison after all four score files are present, run from docs/step7s7e

    ../../.venv/bin/python -B ratings.py portrait reveal | diff -u summary.txt -
    ../../.venv/bin/python -B report_workers.py
    ../../.venv/bin/python -B verify_pairs.py

Make fresh copies before re-running any native series. The duplicate-ID and stale-seed exclusions are archived observations of corrected harness flaws, not reproducible evaluation targets. Tests that require historical stage-specific files can be repeated at the corresponding commit. The D-C and E stimuli are synthetic. No private worker traces were needed.

    first-voice linked-past linked-live base-live2 linked-live2 base-details safe-details
    format-replaybase whole-qcode_617 whole-qlogs_1291 whole-qboxes_617

The repeated first-voice line above identifies the existing series. Do not run it twice. The corrected Format output occupies format-replaybase.jsonl. .venv/bin/python -B docs/step7s7e/code_check.py compares delivered code syntax to an independently reviewed AST before exercising it. Application 4080bee is exactly safe.patch, tested with .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_{opening_perspective,adaptive_generation,adaptive_context,local_exchange}.py in memory-tests.txt.

    anchored-live anchored-live2 layout-replaybase base-live3 anchored-live3 base-qlogs_617
    fidelity-replaybase joint-qlogs_617 joint-qfare_617 joint-qshift_1291 joint-qlogic_1291 joint-qtie_617
    base-pairedwork continuity-pairedwork continuity-past

Use live3.json and pairedwork.json as stored. The new session in live3 follows two real generations, as in live and live2. Pairedwork uses a frozen two-exchange fixture in native.py. The historical poster contains a quoted request. Require two current requests for work to reach D, four other questions to stay local. Audit controlled replay with check_replay in audit.py. Escape angle brackets as in the actual delivery template before comparing the exact finding. The 07:27–07:58 local clock discontinuity also affects this series. The idle inhibitor ended normally.

From root, PYTHONPATH=. .venv/bin/python -B docs/step7s7e/identity.py verifies full and compact projections against git. Before the guides commit a direct check of tests/test_local_exchange.py tests/test_prompt_diagnostics.py tests/test_instruction_consolidation.py exposed a loader interception regression. Fixed by keeping the ordinary full-guide loader outside the qualified exchange. Repeating with tests/test_voice_projection.py gave 18 passed and the existing checkout-only segment-priority mismatch at test_prompt_diagnostics.py line 309. This case has the pre-existing CB correction at maintained.patch lines 70–88. No test edits or new overlay. The maintained export retests both priorities. The initial attempt to compose guides and continuity on overlapping function context failed in scratch. Regenerate extend.patch on top of 617d2d7 with design.py. bash docs/step7s7e/twin.sh guides safe extend joint passed 30 tests with two vocabulary deferrals. The original twin_tests.py before adding excerpt coverage is retained by the earlier trial record.

Fidelity replay delivered the key answers for all seven, with loose logic phrasing, but the follow-up on the room claimed an 80-minute duration for 9:00 to 10:25. Capture that follow-up failure independently. Four further transfer cases in workers.py were set after replay and before assessing Joint. Use 2081 for stalls and alias and 3181 for stage and votes. Score all eleven tasks including the three with presentation development. Transfer is 4/11, excluding any same-task repeats. Require the $10 fee and whole tables, time infeasibility and exact shortage, independent rows, and both tight endpoints with reasoning. Do not count replays as new tasks.

    base-qstalls_2081 joint-qstalls_2081 joint-qstage_3181 base-qstage_3181 base-qalias_2081 joint-qalias_2081 joint-qvotes_3181 base-qvotes_3181

On pairedwork, “background” also matched the poster for the opt-out and explicit job. Those were already both-source controls. Only the ordinary recap exercised the new path. Orders uses the identical six questions with the poster removed to require the supplemental path on both job and opt-out. Require source presence on the actual frames before crediting changed-path coverage. On details the notebook follow-ups did retain the quotes, unlike all the other follow-ups. compare.py checks the exception. Commands under this heading list the series, not assertions that any running series has finished. Completion and release are checked in results.py.

    base-orders continuity-orders
    answer-replayfull base-replayfullnew fidelity-replaybasenew

History checks in history-tests.txt used .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_{evidence_pair,voice_projection,opening_perspective,local_exchange,adaptive_generation,adaptive_context,advanced_memory}.py. The first answer-replayfull driver imported D-C audit.py instead of E's because both stages are on sys.path. Released before any generation, retained as excluded-import.jsonl. Isolate the label table in worker_keys.py. The Answer patch is generated against D-C, so applying it directly to the changed guides in the isolated overlay failed two context hunks as expected. Native trials always use their own baseline exports. Elapsed local wall time again advanced while sleeping during worker runs. Monotonic time is reported.

The first production export was stopped before model load by CA's original raw conversation.md digest check. Pin E production to c921c24ad583d88d17fc5999864231b511ef46724dbdd004a6cc9133c8ea8eca, and retain the original digest on every research export. The full rendered guide still has the old digest. Both checks are independent of the application manifest.

    block-replaybase block-replaybasenew
    production-recall production-owners production-details production-live production-live2 production-live3 production-orders production-past production-localgate production-fresh production-stories
    base-qloop_3181 block-qloop_3181

Order within the original seven replays was code, logs, boxes, logic, tie, shift, fare. worker_keys.py now uses the order in the original worker table. Profiles and seeds are reset independently. Replay comparisons join on the actual source name. Production means git archive HEAD at launch. The first production speech-independent panels above target cc5623e. The delivery trial envelope is intentionally different only for indented findings. The later worker code question requires an after-loop None, first even occurrence, explanation and result 8. Test changes in a fresh export with bash docs/step7s7e/twin.sh guides safe extend block. 30 passed with two guarded vocabulary deferrals.

Release 2511db3 targeted with bash docs/step7s7e/regress.sh /private/tmp/e-checks-2511db3. The maintained CLI reported one remote-worker failure at test_remote_l2.py:201 (expected completed, got failed). Initial suite and first CLI log saved. Both pytest suites passed including that case, as did frontend and tracked CLI. System time jumped during the run. The fixture has a six-second release window but the failure cause was not proven. Full rerun via caffeinate -i bash docs/step7s7e/regress.sh /private/tmp/e-recheck-2511db3 with no change to timeouts, tests or application passed. Initial isolated export reconciliation created a BSD patch .orig backup in scratch. Switched the independent reconciliation to git apply in a temporary export. No production differences.

    production-qcode_617 production-qboxes_617 production-controlled production-protected production-failure production-speech

This queue uses bash docs/step7s7e/series.sh as above. An additional wall clock discontinuity of several hours occurred between regression and production workers. Read per-job monotonic execution times, including the actual terminal status, before counting.

First 2511db3 code job finished Qwen and validated the result. The frame guard stopped delivery at ready when system-wide pageouts rose from 1127.094 to 1140.203 MiB against an 8 MiB ceiling. Pressure stayed 1 and swap was unchanged. The released event was observed. Keep excluded-pageouts.jsonl, count the interruption separately, and make no use of its answer in the qualified comparison. Two readings six seconds apart showed flat counters and 13.03–13.28 decimal GB of available VM. Repeated that same job in a new isolated export with all guards intact. System-wide counters cannot attribute the pageouts.

From docs/step7s7e use ../../.venv/bin/python -B with check_release.py, compare.py, characterize.py, code_check.py, release_suite.py, measured.py, synthesis.py and results.py. Compare to reconciliation.txt, comparison.txt, the reported release scores, code-check.txt, release.txt, worker-counts.txt, synthesis.txt and results.json respectively. At cc5623e the memory, paired and work comparisons matched 117 script turns with every frame and public answer and the original 35 local gate replies. The final 2511db3 delivery-only change was exercised on the real jobs. Reviewed code AST matched before restricted execution. No hidden traces used. Guarded vocabulary and digest tests passed nine of nine. Focused 54, public/speech 4, deadline/cancellation/failure 43. Additional release selection in release-tests.txt uses tests/test_{indented_finding,evidence_pair,voice_projection,opening_perspective,local_exchange,adaptive_context,adaptive_generation}.py. The suites overlap.

For the continuation regenerate research patches and new holdouts via .venv/bin/python -B docs/step7s7e/voices.py and .venv/bin/python -B docs/step7s7e/hold.py. The reference arm is an immutable archive of 2511db3. The raw guide digest is pinned separately for any changed projection. Use the original guarded synthetic launch procedure with these groups.

    aside-voice mass-fresh mass-stories
    stage-fresh stage-stories beat-fresh beat-stories beat-voice

Read the actual patch to identify the public filter on Mass. The inherited configuration descriptor reflects the ordinary defaults. It does not describe that experimental local override. Use production-fresh and production-stories as the matched reference and the union of base-dev and production-localgate for voice, verifying same user text and seeds. All comparison scripts from now on use the same context and actual app. The 2511db3 ordinary prompts and earlier ordinary E and D-C prompts are byte-identical.

    reference-solo reference-arc reference-solo2 reference-arc2
    cast-fresh cast-stories chat-fresh chat-stories cast-voice chat-voice

The new reference panels were not read during candidate construction. Check total route counts from the initial voice set against the seven D cases, distinct from base-dev's five, as voice adds transfer. The trials before masked scoring use 26 social observations per arm and up to 45 further controls. One subjective reviewer. No regrading the previous Portrait screens.

    cast-solo cast-solo2 cast-arc cast-arc2 cast-technical cast-direct

From docs/step7s7e use ../../.venv/bin/python -B ratings.py cast mask solo solo2 arc arc2 followed by the same command with reveal in place of mask. Here the base label points to reference, the immutable 2511db3 release, not an earlier export. No inference about relative quality before revealing all scores. Compare technical and direct keys separately. Raw natural language was never generated by a mock.

All continuation groups released. The first attempt to display the masked singles encountered an incomplete file and stopped at the key check before printing replies. Scored both completed solo panels and recorded the marks, then read both full arc panels and saved marks, then revealed all four. Use ../../.venv/bin/python -B continuation.py to verify matching stimuli, identical opening frames across seeds within arms, counts, timings and route subsets. Compare continuation.txt and continuation-ratings.txt. The cast technical comparison uses the prerecorded base-skills subset. Repeat counts are scripts within the panel, not new independent topics.

## Closure checks

From the project root use the [restart commands](../STEP7S7E_RESTART.md). Additional offline checks from docs/step7s7e follow. All matched at closure, including 135 completed logs and no pending log. The guarded V1 record is separate.

    ../../.venv/bin/python -B compare.py | diff -q comparison.txt -
    ../../.venv/bin/python -B measured.py | diff -q worker-counts.txt -
    ../../.venv/bin/python -B synthesis.py | diff -q synthesis.txt -
    ../../.venv/bin/python -B ratings.py portrait reveal | diff -q summary.txt -

In two separate temporary directories extract the app from git archive HEAD app and git archive 402e000 app. For each of 2511db3 cc5623e 617d2d7 4080bee in order, pipe git diff "$c^" "$c" -- app from the repository into git apply -R - in the first export. diff -qr of the two resulting app directories was empty. The checkout, index and user data were untouched by the rollback check.
