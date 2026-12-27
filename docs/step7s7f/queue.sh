#!/bin/bash
set -euo pipefail
for n; do
  echo "$n"
  bash docs/step7s7f/run.sh compare_panel "$n"
  .venv/bin/python -B - "$n" <<'PY'
from pathlib import Path
import sys,json
rows=list(map(json.loads,Path('docs/step7s7f',sys.argv[1]+'.jsonl').open()))
assert rows[-1]['event']=='complete'
assert any(r['event']=='released' for r in rows)
print(sum(r['event']=='turn' for r in rows),'turns')
PY
done
