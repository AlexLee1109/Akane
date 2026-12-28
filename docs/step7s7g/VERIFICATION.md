# Verification
From repository root. git rev-parse HEAD HEAD:app and git diff 43b7674 HEAD -- app confirm identical production. No app modifications in checkout.

Run bash docs/step7s7g/run.sh F-dev from the repository root with Metal and host counters available. Each label uses its own detached app export under /private/tmp, fresh HOME and profile resets, real generated turns and paused worker dispatch. No user store access. Logs are exclusive.

    .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_{local_exchange,adaptive_context,adaptive_generation,indented_finding,task_followup,task_subject,opening_perspective,evidence_pair}.py
    .venv/bin/python -B docs/step7s7g/cases.py
    bash docs/step7s7g/run.sh cue-dev
    bash docs/step7s7g/run.sh source-dev F-held source-held

The first command passed 22. Original cue log used the F observer, then failed public replies were withheld in the saved copy. Use only synthetic stores. run.sh uses the F directory convention after one rejected empty export. Script labels are arm-panel. Generate panels only in a fresh copy, logs never overwrite. To review, within docs/step7s7g run ../../.venv/bin/python -B compare.py source dev, write one key, A/B/= and reason per line in source-dev.marks before running the same with reveal appended. Deterministic side and case shuffling. Development examples can become recognizable in later comparisons. One agent reviewer, no independent preference panel.

    bash docs/step7s7g/run.sh echo-dev echo-new F-new F-check echo-check source-check
    .venv/bin/python -B docs/step7s7g/audit.py F source echo
    .venv/bin/python -B docs/step7s7g/report.py

The first Echo attempt stopped on Python indentation before export loading. The corrected experimental hook installs only in the synthetic process. Use compare.py source held and compare.py echo new as above. Panels use a fresh store for every script and one seed per profile. A script is the unit of preference. Same scenario at a second seed measures sensitivity. Checks and development do not count toward new preference.

    bash docs/step7s7g/run.sh X-play1 Y-play1 X-play2 Y-play2
    .venv/bin/python -B docs/step7s7g/reveal.py play1
    .venv/bin/python -B docs/step7s7g/reveal.py play2

blind.py generated order.json ahead of input. Keep it unread through both oral-style trials. After /next for each chat, save the whole-session judgments and use reveal.py to rename X and Y and map the decisions into the shuffled order used by compare.py. Reproduce any specific trajectory in a fresh log directory by piping live_replay.py F-play1 from the original records to bash docs/step7s7g/run.sh F-play1, with corresponding names for other sessions. Use the same published mapping for reproduction. Pauses awaiting operator input are excluded from timing. No simulated assistant turns.

    .venv/bin/python -B docs/step7s7g/evidence.py
    .venv/bin/python -B docs/step7s7g/report.py
    bash docs/step7s7g/regress.sh /private/tmp/g7-tests-0a11cfa

Choose a new scratch directory for regression in a fresh copy. Tested revision in tested.txt. Uses the F workflow, including CB's export-only compatibility patch, maintained local test sources, fixtures and CLI scripts. The guarded vocabulary phase runs after both exports and accounts separately for the eight vocabulary skips and maintained digest deselection. No user test edits. The final panel.py automatically withholds failed Cue bodies in reproductions. Syntax and hook injection checked locally after adding redaction. No additional native trials for the rejected path.
