#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7db
T=$(mktemp -d /private/tmp/db.XXXXXX)
P=$PWD/.venv/bin/python
mkdir "$T/live"
git archive dd50027 app | tar xf - -C "$T/live"
if [[ $1 != base ]]; then patch -s -F0 -p1 -d "$T/live" < "$D/$1.patch"; fi
ln -s "$PWD/models" "$T/live/models"
trap 'unlink "$T/live/models"' EXIT
cd "$T/live"
env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/native.py" "$1" "$2" "$D/$1-$2.jsonl"
