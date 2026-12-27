#!/bin/bash
set -euo pipefail
D=docs/step7s7dc
for a in duet binary verbs authority echo action select close; do
    echo "$a"
    bash "$D/check.sh" "$a"
done
