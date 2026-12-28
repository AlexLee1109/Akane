#!/bin/bash
set -euo pipefail
D="$PWD/docs/step7s7f"
P="$PWD/.venv/bin/python"
T=$(mktemp -d /private/tmp/dc.XXXXXX)
echo "$T"
mkdir "$T/live"
revision=2511db3
if [[ "$2" == combined-* || "$2" == final-* || "$2" == Pfinal* || "$2" == Ffinal* ]]; then revision=HEAD; fi
git archive "$revision" app | tar xf - -C "$T/live"
if [[ "$2" == scope-* ]]; then (cd "$T/live" && git apply "$D/bounded.patch"); fi
if [[ "$2" == combined-* || "$2" == layout-* ]]; then (cd "$T/live" && git apply "$D/layout.patch"); fi
if [[ "$2" == subject-* || "$2" == narrow-* ]]; then (cd "$T/live" && git apply "$D/${2%%-*}.patch"); fi
if [[ "$2" == *-collision* || "$2" == *-replay*carry || "$2" == *-after ]]; then git archive "$revision" scripts | tar xf - -C "$T/live"; fi
ln -s "$PWD/models" "$T/live/models"
trap 'unlink "$T/live/models"' EXIT
cd "$T/live"
if [[ "$2" == final-localgate ]]; then echo '{"enabled":false}' > .akane-tts.json; fi
env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/$1.py" "$2" "$D/$2.jsonl"
