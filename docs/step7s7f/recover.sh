#!/bin/bash
set -eo pipefail
git rev-parse HEAD HEAD:app 2511db3:app
git diff --exit-code 2511db3 HEAD -- app
git diff --exit-code HEAD -- app
.venv/bin/python -B - <<'PY'
import llama_cpp as l, hashlib,json
from app.ai.inference.model import _supported_binding,_last_row_supported
from pathlib import Path
from app import session
c=session.SETTINGS
print(l.__version__,l.llama_supports_gpu_offload(),_supported_binding(l),_last_row_supported(l))
print(c.next_l2_concurrent,c.next_l2_idle_unload_seconds,c.l2_execution_seconds,c.qualified_local_l2,c.model_files())
d=Path('docs/step7s7e')
for p in [*sorted(d.glob('*.md')),d/'results.json',*Path('docs').glob('STEP7S7DC*HANDOFF*'),*Path('docs').glob('STEP7S7E*'),*Path('docs').glob('STEP7S8H_*HANDOFF*')]:
 s=p.read_text()
 print(p,len(s.splitlines()),hashlib.sha256(s.encode()).hexdigest())
v=json.loads((d/'results.json').read_text())
print(v.keys(),len(v['evaluations']))
for name in ['production-owners','production-details','production-live','production-live2','production-live3','production-qcode_617','reference-solo','reference-arc']:
 print(name,v['evaluations'][name])
PY
PYTHONPATH=. .venv/bin/python -B docs/step7s7e/identity.py | diff -q docs/step7s7e/identity.txt -
cd docs/step7s7e
for check in results:results.json check_release:reconciliation.txt continuation:continuation.txt release_suite:release.txt code_check:code-check.txt compare:comparison.txt measured:worker-counts.txt synthesis:synthesis.txt; do
 ../../.venv/bin/python -B "${check%:*}.py" | diff -q "${check#*:}" -
 echo "$check OK"
done
