#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7db2
T=$(mktemp -d /private/tmp/db2.XXXXXX)
P=$PWD/.venv/bin/python
mkdir "$T/live"
git archive bb78369 app | tar xf - -C "$T/live"
if [[ $1 != base ]]; then patch -s -F0 -p1 -d "$T/live" < "$D/$1.patch"; fi
ln -s "$PWD/models" "$T/live/models"
trap 'unlink "$T/live/models"' EXIT
cd "$T/live"
env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/native.py" "$1" "$2" "$D/$1-$2.jsonl"
