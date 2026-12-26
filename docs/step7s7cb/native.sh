#!/bin/bash
set -euo pipefail
P="$PWD/.venv/bin/python"
D="$PWD/docs/step7s7cb"
T=$1
shift
if [[ "$1" = vocabulary ]]; then
  root="$T/maintained"
  args=("$T/vocabulary.py")
else
  root="$T/live"
  if [[ ! -d "$root" ]]; then
    mkdir "$root"
    git archive a167bc5 app | tar -xf - -C "$root"
  fi
  driver=variants.py
  if [[ "$1" = chronology ]]; then driver=chronology.py; fi
  if [[ "$2" = coverage ]]; then driver=coverage.py; fi
  args=("$D/$driver" "$1" "$2" "$T/$1-$2.jsonl")
fi
[[ ! -e "$root/models" && ! -L "$root/models" ]]
ln -s "$PWD/models" "$root/models"
trap 'unlink "$root/models"' EXIT
cd "$root"
env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=.:tests "$P" -B "${args[@]}"
