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
