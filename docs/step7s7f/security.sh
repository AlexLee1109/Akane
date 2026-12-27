#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7f
T=$(mktemp -d /private/tmp/ft.XXXXXX)
P=$PWD/.venv/bin/python
git archive 2511db3 app tests scripts pyproject.toml | tar xf - -C "$T"
cp tests/test_task_subject.py tests/test_task_followup.py "$T/tests/"
cd "$T"
git apply "$D/narrow.patch" "$D/bounded.patch"
"$P" -B -m pytest -q -p no:cacheprovider --tb=short tests/test_{task_followup,task_subject,step7s5d,step7s5f,step7s8g,evidence_pair,opening_perspective,local_exchange}.py
