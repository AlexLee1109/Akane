#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7db2
P=$PWD/.venv/bin/python
T=$(mktemp -d)
git archive bb78369 app tests | tar xf - -C "$T"
cp tests/test_native.py "$T/tests/"
patch -s -F0 -p1 -d "$T" < "$D/$1.patch"
cd "$T"
export PYTHONPATH=.:tests
if [[ $1 == entropy || $1 == opening ]]; then "$P" -B "$D/chain.py"; fi
if [[ $1 == finish ]]; then "$P" -B "$D/stop.py"; fi
if [[ $1 == majority ]]; then "$P" -B "$D/majority_check.py"; fi
if [[ $1 == relative ]]; then "$P" -B "$D/relative_check.py"; fi
"$P" -B -m pytest -q --tb=short -p no:cacheprovider tests/test_native.py tests/test_routing_marker_leakage.py tests/test_adaptive_context.py tests/test_adaptive_generation.py
if [[ -f "$D/cue_check.py" && $1 == cue ]]; then
  "$P" -B -m pytest -q --tb=short -p no:cacheprovider "$D/cue_check.py"
fi
if [[ $1 == ongoing ]]; then
  "$P" -B -m pytest -q --tb=short -p no:cacheprovider "$D/ongoing_check.py"
fi
if [[ $1 == branch || $1 == clean || $1 == ballot || $1 == split || $1 == replay || $1 == thread || $1 == combined ]]; then
  "$P" -B -m pytest -q --tb=short -p no:cacheprovider "$D/boundary_check.py"
fi
if [[ $1 == scene || $1 == side || $1 == combined ]]; then
  ARM=$1 "$P" -B -m pytest -q --tb=short -p no:cacheprovider "$D/scene_check.py"
fi
if [[ $1 == thread || $1 == literal || $1 == replay ]]; then
  "$P" -B -m pytest -q --tb=short -p no:cacheprovider "$D/history_check.py"
fi
if [[ $1 == continuity || $1 == scope ]]; then
  "$P" -B -m pytest -q --tb=short -p no:cacheprovider "$D/continuity_check.py"
fi
