#!/bin/bash
set -euo pipefail
T=$(mktemp -d /private/tmp/akane-screen.XXXXXX)
P=$PWD/.venv/bin/python
D=$PWD/docs/step7s7e
git archive 402e000 app tests scripts | tar xf - -C "$T"
for arm; do patch -s -F0 -p1 -d "$T" < "$D/$arm.patch"; done
cp "$D/paired_tests.py" "$T/tests/test_evidence_pair.py"
cp "$D/opening_tests.py" "$T/tests/test_opening.py"
cd "$T"
HOME="$T" PYTHONPATH=.:tests "$P" -B -m pytest -q -p no:cacheprovider tests/test_{local_exchange,adaptive_generation,adaptive_context,evidence_pair,opening,automatic_finding_delivery}.py
