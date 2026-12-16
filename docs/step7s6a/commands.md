# Measurement commands

Use the starting archive from [progress](../STEP7S6A_PROGRESS.md) at 863dfbcb, with R the workspace, T the disposable archive and py the workspace interpreter. Each block starts at R except the two direct Python retries which ran at T, and the overlay invocation which starts at T. Absolute interpreter paths normalized. Logs and helper files stayed under T. Run serially with holders free. First clean command encountered the sandbox bind restriction. Both clean retries and overlay require ephemeral loopback. The final retention block shows the corrected probe. No weighted inference was run.

```sh
cd "$T"; "$py" -m pytest -q -rs tests > clean.log 2>&1; tail -12 clean.log; node --test tests/*.cjs | tail -10; "$py" -m app.ai; "$py" -m app.ai --help | head
```

```sh
"$py" -m pytest -q -rs tests > clean-retry.log 2>&1
```

```sh
cd "$T"; tail -8 clean-retry.log; ln -s "$R/models" models; cat > render.py <<'PY'
from scripts.evaluate_step7s5b import vocabulary
from app.ai.conversation.model import ChatMessage
with vocabulary("L1") as m:
 fmt=m._formatter.args[0]
 rows=[ChatMessage("system","Fixture"),ChatMessage("user","One"),ChatMessage("assistant","Got it."),ChatMessage("assistant","With care."),ChatMessage("user","Two")]
 for pair in [rows,rows[:2]+[ChatMessage("assistant","Got it.\n\nWith care.")]+rows[-1:]]:
  p=m.prepare(tuple(pair),max_tokens=256)
  raw=fmt(messages=[vars_ for x in pair for vars_ in [dict(role=x.role,content=x.content)]],enable_thinking=False)
  print(repr(p.text),p.text==raw.prompt,len(p.tokens))
 print([s.strip() for s in m._llm._model.metadata()['tokenizer.chat_template'].splitlines() if 'prev' in s or 'next' in s or 'continu' in s])
PY
"$py" render.py 2>&1 | tail -6; "$py" -m pytest --collect-only -q tests > "$T/clean.ids"; cd "$R"; "$py" -m pytest --collect-only -q tests > "$T/local.ids"; tail -2 "$T/local.ids"
```

```sh
"$py" -m pytest -q -rs tests > linked.log 2>&1
```

```sh
cd "$T"; for phase in b d f; do AKANE_NEXT_L2_CONCURRENT=false "$py" -m scripts.evaluate_step7s5"$phase" > "post$phase.jsonl" || break; done
"$py" - <<'PY'
import json,hashlib
for p in 'bdf':
 rows=[{k:v for k,v in r.items() if not k.endswith('_ms')} for r in map(json.loads,open('post'+p+'.jsonl'))]
 print(p,len(rows),hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
PY
```

```sh
mkdir "$T/overlay"; git archive HEAD app tests scripts pyproject.toml | tar -xf - -C "$T/overlay"; cp tests/*.py "$T/overlay/tests/"; cp scripts/*.py scripts/*.json "$T/overlay/scripts/"; cp -R tests/fixtures "$T/overlay/tests/"; mkdir -p "$T/overlay/docs/step7b-planning"; cp docs/step7b-planning/gguf.json "$T/overlay/docs/step7b-planning/"; cp docs/step5b-baseline-character.md docs/STEP7S5C_NATIVE_RESULTS.md "$T/overlay/docs/"; ln -s "$R/models" "$T/overlay/models"
```

```sh
cd overlay && "$py" -m pytest -q -rs tests > ../overlay.log 2>&1
```

```sh
mkdir "$T/dist"; git archive HEAD app pyproject.toml | tar -xf - -C "$T/dist"; cd "$T/dist"; "$py" - <<'PY'
import os
from unittest.mock import patch
from app.core import config as c
from app.ai.conversation.character import load_l1_prompt
from app.companion.server import create_app
assert load_l1_prompt().strip()
print('routes',len(create_app().routes))
for key in ['NEXT_AUTO_DELEGATION','NEXT_L2_CONCURRENT']:
 with patch.object(c,'_local_secrets',type('X',(),{key:False})):
  def val():return c.runtime_preference_view({key:True})[0][key]
  assert val()==False
  with patch.dict(os.environ,{key:'true'}):
   assert val()==True
   with patch.dict(os.environ,{'AKANE_'+key:'false'}):assert val()==False
print('precedence ok')
PY
"$py" -m app.ai
```

```sh
cd "$T"; cat > retention.py <<'PY'
from threading import Event
import gc,tracemalloc as tm
from uuid import uuid4
from pathlib import Path
from tempfile import TemporaryDirectory
from app.ai.background.scheduler import InferenceScheduler
from app.ai.background.worker import BackgroundWorker
from app.ai.contracts import *
from app.ai.continuity.json_store import JSONContinuityStore
from app.companion.server import create_app
def sample(name):
 gc.collect()
 print(name,tm.get_traced_memory()[0],len(q._jobs),len(q._requests),*[sum(type(x) is k for x in gc.get_objects()) for k in (DelegationRequest,ContextSnapshot,ContextRecord,HistoryEntry)],flush=True)
def run():
 for i in range(40):
  r=DelegationRequest(uuid4(),sid,uuid4(),'probe',store.snapshot(sid,max_recent_turns=8,cancellation=CancellationToken(uuid4(),Event())))
  job=q.submit_background(profile,r,w)
  assert q.wait_result(profile,job.job_id,timeout=2).payload.status=='completed'
def write():
 for i in range(8):
  tid=uuid4()
  store.append_turn(sid,HistoryEntry(tid,'user','sample'),HistoryEntry(tid,'assistant','sample'))
with TemporaryDirectory() as tmp:
 profile=uuid4()
 store=JSONContinuityStore(Path(tmp).resolve(),profile)
 sid=store.create_session().conversation_id
 write()
 w=BackgroundWorker(lambda *_:(ContextRecord('ok',(SourceAttribution('external','f'),)),))
 q=InferenceScheduler()
 tm.start()
 sample('idle')
 run()
 sample('40')
 q.shutdown()
 store.close()
 sample('closed')
 del q
 gc.collect()
 print('dropped',tm.get_traced_memory()[0],sum(type(x) is DelegationRequest for x in gc.get_objects()))
PY
for i in 1 2 3; do "$py" retention.py; done
```

```sh
cd "$T"; "$py" - <<'PY'
from app.ai.conversation import decisions as d
from app.ai.continuity.compaction import _digest
from app.ai.continuity.segments import range_digest
from dataclasses import fields
from app.ai.contracts import DelegationRequest
assert 'evidence_sources' not in {f.name for f in fields(DelegationRequest)}
assert d.GEMMA_INTENT_ONLY_TECHNICAL is d.INTENT_ONLY_TECHNICAL
assert d.INTENT_ONLY_FINAL_TECHNICAL is d.MODE_FIRST_FINAL_TECHNICAL
assert d.INTENT_ONLY_FINAL_SCHEMA is d.MODE_FIRST_FINAL_SCHEMA
x={'turns':[{'text':'α','id':i} for i in range(6)]}
for i in range(4):assert _digest(x,2*i)==range_digest(x,0,i)
print('aliases and digest OK')
PY
```

## Scope and analysis

The following are the source scans and script invocations used for the tables. Temporary scan.py and dev.py were analysis helpers, outside the repository. See [baseline](baseline.md) for counting rules and [verification](verification.md) for group definitions. ID inputs are pytest --collect-only output, one tests/ node per line. The temporary script names below are a record of the run, not installed commands.

```sh
git rev-parse HEAD^
git diff HEAD^ HEAD -- app | wc -c
git status -sb -uno
git diff --numstat
git ls-files app
git ls-files tests scripts
git ls-files | cut -d/ -f1 | sort | uniq -c
git status --ignored --porcelain app/ui
cat pyproject.toml .gitignore
cat .agents/skills/*/SKILL.md
cat .agents/skills/engineering-lead/{playbooks/investigation.md,worker.md,references/decision-log.md}
cat docs/STEP7S5_{SUMMARY,ISSUES}.md
cat docs/STEP7S5G6_{PROGRESS,FINAL*}.md
cat docs/step7s5g6/inventory.md
git diff -U0 -- app | grep -E '^\+ *(import |from |(async )?def |class |@|.*aether|.*appearance)'
cd "$T"
"$py" scan.py "$R"
"$py" dev.py "$R"
rg -n 'import_module|__import__|importlib|from scripts|docs/|tests/|\.agents|__all__' app
"$py" -m pip list | head -100
```

Recount the file totals independently on the archive before linking any additional app files.

```sh
cd "$T"; "$py" - <<'PY'
from pathlib import Path
from collections import Counter
c=Counter()
for p in Path("app").rglob("*"):
 if p.suffix in ".py .css .js .md .html".split():
  l=p.read_text().splitlines()
  for k,n in zip("files physical nonblank".split(),(1,len(l),sum(bool(s.strip()) for s in l))):c[p.suffix,k]+=n
print(c)
PY
```

The acknowledgment constructor probe used the archive with an in-memory spy.

```sh
cd "$T"; "$py" - <<'PY'
from app.ai.conversation import interaction as i
from app.ai.conversation.model import PreparedPrompt
from app.ai.contracts import InteractionRequest
from uuid import uuid4
from unittest.mock import patch
class Model:
 architecture='gemma4'
 context_size=4096
 def prepare(self,messages,*,max_tokens):return PreparedPrompt(messages,'',(),max_tokens)
for protocol in ['spoken','intent-only']:
 with patch.object(i,'ChatMessage',wraps=i.ChatMessage) as c:
  o=i.InteractionModel(Model(),decision_protocol=protocol)
  req=InteractionRequest(uuid4(),uuid4(),'sample',acknowledge_work=True,control_mode='final')
  p,_=o._assemble(req,())
  print(protocol,len(c.call_args_list),len(p.messages),p.max_tokens,[m.role for m in p.messages])
PY
```

Additional candidate checks, from the workspace root.

```sh
cd "$T"; "$py" - "$R" <<'PY'
from pathlib import Path as P
import collections as c,sys,re,ast
r=P(sys.argv[1]);texts=list(P('app').rglob('*.py'))+list((r/'scripts').glob('*.py'))+list((r/'tests').glob('*.py'))
w=c.Counter(re.findall(r'\w+','\n'.join(x.read_text() for x in texts)))
for p in P('app').rglob('*.py'):
 for n in ast.parse(p.read_text()).body:
  for x in ([n] if isinstance(n,ast.ClassDef) else n.targets if isinstance(n,ast.Assign) else []):
   k=getattr(x,'id',getattr(x,'name',''))
   if k and w[k]==1:print(p,n.lineno,k)
for k in ['GEMMA_INTENT_ONLY_TECHNICAL','INTENT_ONLY_FINAL_TECHNICAL','INTENT_ONLY_FINAL_SCHEMA','BackgroundWorker','evidence_sources','cancel_background_task','last_operation','_task_data']:
 print(k,*(p.stem for p in texts if k in p.read_text()))
PY
```
