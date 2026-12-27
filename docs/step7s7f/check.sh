#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7f
T=$(mktemp -d /private/tmp/f-test.XXXXXX)
P=$PWD/.venv/bin/python
git archive 2511db3 app tests scripts pyproject.toml | tar xf - -C "$T"
cd "$T"
git apply "$D/subject.patch"
export PYTHONPATH=.:tests
"$P" -B "$D/tasks.py"
"$P" -B -m pytest -q --tb=short -p no:cacheprovider tests/test_{step7s5d,step7s5f,step7s8g,evidence_pair}.py
