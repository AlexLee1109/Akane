#!/bin/bash
set -euo pipefail
D=$PWD/docs/step7s7g
P=$PWD/.venv/bin/python
for n; do
  [[ "$n" =~ ^(F|cue|source|echo|X|Y)-[a-z0-9]+$ && ! -e "$D/$n.jsonl" ]]
  T=$(mktemp -d /private/tmp/dc.XXXXXX)
  echo "$n $T"
  (
    mkdir "$T/live"
    git archive 43b7674 app | tar xf - -C "$T/live"
    ln -s "$PWD/models" "$T/live/models"
    trap 'unlink "$T/live/models"' EXIT
    cd "$T/live"
    driver=panel
    if [[ "$n" == *-play* ]]; then driver=live; fi
    env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/$driver.py" "$n" "$D/$n.jsonl"
  )
  tail -1 "$D/$n.jsonl" | grep '"event": "complete"'
done
