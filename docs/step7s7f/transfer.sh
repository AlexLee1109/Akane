#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7f
T=$(mktemp -d /private/tmp/f-test.XXXXXX)
P=$PWD/.venv/bin/python
git archive 2511db3 app tests scripts pyproject.toml | tar xf - -C "$T"
cd "$T"
git apply "$D/subject.patch"
export PYTHONPATH=.:tests
"$P" -B "$D/transfer.py"
