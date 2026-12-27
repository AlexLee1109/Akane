# Verification

From docs/step7s7dc both ../../.venv/bin/python -B results.py | diff -q results.json - and ../../.venv/bin/python -B reconcile.py | diff -q reconcile.txt - matched. git rev-parse HEAD HEAD:app 00d71b4 00d71b4:app confirmed baseline. See ../step7s7dc/VERIFICATION.md for inherited configuration.

Run from root on the recorded hardware and project venv. Regenerate .json development stimuli and disposable patches with .venv/bin/python -B docs/step7s7e/dev.py and .venv/bin/python -B docs/step7s7e/design.py. Use an evidence copy with the corresponding target JSONL files absent. All runs use bash docs/step7s7e/series.sh followed by space-separated names below. Files open exclusively. Never reuse stores. Inputs with no local JSON use D-C fixtures. Inspect .venv/bin/python -B docs/step7s7e/read.py NAME. The worker observer replaces D-C's fixed seed and printer-only prompt assertion with per-case checks. Ignore the inherited plan's default seed and printer-specific totals flags on other tasks. Read work, sampler, budget, terminal, finding, delivery and complete. The initial task must be exact. Only public synthetic utterances, trusted prompts and counts are logged.

    base-dev base-skills
    base-qfare_617 base-qshift_1291 thread-dev

    speaker-recall base-past paired-past check-qfare_617 check-qshift_1291

The historical case loader uses frozen Current RC pairs from D-C sessions and returns, and only the first turn for missing. The live panel starts an actual second session after turn two. The D-C review utility resolves earlier evidence relative to its own directory. The first export-only test trial omitted scripts from the archive and the new fixture lacked turn_id. That caused two import errors and two fixture failures. With both restored, bash docs/step7s7e/screen.sh paired speaker thread check passed 27, two vocabulary deferrals. See screen.txt. No existing tests changed.
