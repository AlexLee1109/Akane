#!/bin/bash
set -euo pipefail
D="$PWD/docs/step7s7f"
P="$PWD/.venv/bin/python"
T=$(mktemp -d /private/tmp/dc.XXXXXX)
echo "$T"
mkdir "$T/live"
git archive 2511db3 app | tar xf - -C "$T/live"
ln -s "$PWD/models" "$T/live/models"
trap 'unlink "$T/live/models"' EXIT
cd "$T/live"
env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/$1.py" "$2" "$D/$2.jsonl"
