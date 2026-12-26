#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7da
T=$(mktemp -d /private/tmp/da.XXXXXX)
P=$PWD/.venv/bin/python
mkdir "$T/live"
git archive 40d38cf app | tar xf - -C "$T/live"
if [[ $1 != base ]]; then cp app/ai/conversation/{context,context_selection}.py "$T/live/app/ai/conversation/"; cp app/ai/memory/context.py "$T/live/app/ai/memory/"; fi
ln -s "$PWD/models" "$T/live/models"
trap 'unlink "$T/live/models"' EXIT
cd "$T/live"
env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/native.py" "$1" "$2" "$D/$1-$2.jsonl"
