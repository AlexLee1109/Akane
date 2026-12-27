#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7dc
T=$(mktemp -d /private/tmp/dc.XXXXXX)
P=$PWD/.venv/bin/python
mkdir "$T/live"
revision=d1c37a8
if [[ $1 == production ]]; then revision=HEAD; fi
git archive "$revision" app | tar xf - -C "$T/live"
if [[ $1 != base && $1 != production ]]; then patch -s -F0 -p1 -d "$T/live" < "$D/$1.patch"; fi
ln -s "$PWD/models" "$T/live/models"
trap 'unlink "$T/live/models"' EXIT
cd "$T/live"
if [[ $2 == localgate ]]; then
  printf '%s\n' '{"enabled":false}' > .akane-tts.json
fi
env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/native.py" "$1" "$2" "$D/$1-$2.jsonl"
