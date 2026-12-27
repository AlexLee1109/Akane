#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7dc
P=$PWD/.venv/bin/python
T=$(mktemp -d)
git archive d1c37a8 app tests | tar xf - -C "$T"
cp tests/test_native.py "$T/tests/"
patch -s -F0 -p1 -d "$T" < "$D/$1.patch"
cd "$T"
export PYTHONPATH=.:tests
"$P" -B -m pytest -q --tb=short -p no:cacheprovider tests/test_native.py tests/test_routing_marker_leakage.py tests/test_adaptive_context.py tests/test_adaptive_generation.py
"$P" -B -m pytest -q --tb=short -p no:cacheprovider "$D/boundary_check.py"
if [[ $1 == *rc ]]; then "$P" -B -m pytest -q --tb=short -p no:cacheprovider "$D/../../tests/test_local_exchange.py"; fi
