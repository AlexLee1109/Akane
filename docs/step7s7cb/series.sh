#!/bin/bash
set -euo pipefail
T=$1
shift
for item; do
  arm=${item%-*}
  mode=${item#*-}
  bash docs/step7s7cb/native.sh "$T" "$arm" "$mode" > "$T/$item.log" 2>&1 || { tail -15 "$T/$item.log"; exit 1; }
  .venv/bin/python -B - "$T/$item.jsonl" <<'PY'
import sys,json
rows=list(map(json.loads,open(sys.argv[1])))
assert rows[-1]['event']=='complete'
active=False
for row in rows:
 if row['event']=='entry':
  assert not active
  active=True
  start=row['memory']
 if 'memory' in row:
  m=row['memory']
  assert m['pressure']==1 and m['swap_mib']<=start['swap_mib'] and 0<=m['pageout_mib']-start['pageout_mib']<=8
 if row['event']=='released':
  assert active
  active=False
assert not active and any(r['event']=='released' for r in rows)
print(sys.argv[1], 'released')
PY
done
