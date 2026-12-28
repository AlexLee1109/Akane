# Verification
From repository root. git rev-parse HEAD HEAD:app and git diff 43b7674 HEAD -- app confirm identical production. No app modifications in checkout.

Run bash docs/step7s7g/run.sh F-dev from the repository root with Metal and host counters available. Each label uses its own detached app export under /private/tmp, fresh HOME and profile resets, real generated turns and paused worker dispatch. No user store access. Logs are exclusive.

    .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_{local_exchange,adaptive_context,adaptive_generation,indented_finding,task_followup,task_subject,opening_perspective,evidence_pair}.py
    .venv/bin/python -B docs/step7s7g/cases.py
    bash docs/step7s7g/run.sh cue-dev
    bash docs/step7s7g/run.sh source-dev F-held source-held

The first command passed 22. Original cue log used the F observer, then failed public replies were withheld in the saved copy. Use only synthetic stores. run.sh uses the F directory convention after one rejected empty export. Script labels are arm-panel. Generate panels only in a fresh copy, logs never overwrite. To review, within docs/step7s7g run ../../.venv/bin/python -B compare.py source dev, write one key, A/B/= and reason per line in source-dev.marks before running the same with reveal appended. Deterministic side and case shuffling. Development examples can become recognizable in later comparisons. One agent reviewer, no independent preference panel.
