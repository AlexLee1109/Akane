"""Verify byte-for-byte adoption in a fresh temporary copy without native models."""
from pathlib import Path
import subprocess,tempfile
from verify_pairs import cases,compare
from read import D,events
from hashlib import sha256
import json

decision=json.loads((D/'decision.json').read_text())
root=D.parents[1]
with tempfile.TemporaryDirectory() as scratch:
    archive=subprocess.check_output(['git','archive','402e000','app'],cwd=root)
    subprocess.run(['tar','xf','-','-C',scratch],input=archive,check=True)
    for patch in decision['patches']:
        subprocess.run(['patch','-s','-p1','-F0'],cwd=scratch,input=(D/patch).read_bytes(),check=True)
    names=subprocess.check_output(['git','diff','--name-only','402e000','HEAD','--','app'],cwd=root,text=True)
    for name in names.splitlines():
        actual=(root/name).read_bytes()
        assert (Path(scratch)/name).read_bytes()==actual
        print(name,sha256(actual).hexdigest())
    for path in (Path(scratch)/'app').rglob('*'):
        if path.is_file(): assert path.read_bytes()==(root/path.relative_to(scratch)).read_bytes()
assert subprocess.check_output(['git','rev-parse','HEAD:app'],cwd=root,text=True).strip()==decision['app']
for panel in ['recall','owners','details']:
    a,b=cases('safe-'+panel),cases('production-'+panel)
    compare(a,b)
    assert a==b
current=[(r['answer'],r['route']) for r in events('production-localgate') if r['event']=='turn']
old=[(r['answer'],r['route']) for r in map(json.loads,(D.parent/'step7s7dc/production-localgate.jsonl').open()) if r['event']=='turn']
print('local gate',sum(x==y for x,y in zip(current,old,strict=True)),len(old))
assert current==old
for panel in ['live','live2','live3','orders','past']:
    a=cases(('anchored' if panel.startswith('live') else 'continuity')+'-'+panel)
    b=cases('production-'+panel)
    print(panel,end=' ')
    compare(a,b)
    assert a==b
