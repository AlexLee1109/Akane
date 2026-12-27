"""Verify and summarize native logs, ratings, pressure guards and regression artifacts."""
from audit import *
interim='--interim' in sys.argv
results=dict(status='IN PROGRESS',reference='402e000a4e369468d905e2720a46a166c7b49b41',
             reference_app='0967b1cb480fb9a6b642adc66fb125a4e024e9e7',
             evaluations={},ratings={},runtime={},pending=[],excluded=[],regression={})
for path in sorted(D.glob('*-*.jsonl')):
    if path.name.startswith('excluded'):
        results['excluded'].append(path.name)
        continue
    if events(path.stem)[-1]['event']!='complete':
        assert interim,path.stem
        results['pending'].append(path.name)
        continue
    results['evaluations'][path.stem]=audit(path.stem)
for panel in panels:
    results['ratings'][panel]=score('portrait',panel)
for name in ['base','portrait']:
    results['runtime'][name]=performance(name)
if not interim:
    from continuation import evaluate
    results["continuation"]=evaluate()
    from characterize import summarize
    from release_suite import verify
    results['release_social']=summarize()
    results['integration']=verify()
    results.update(json.loads((D/'decision.json').read_text()))
    assert (D/'tested.txt').read_text().splitlines()==[results['production'],results['app']]
    results['sources']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(D.glob('*.jsonl'))}
    reg=(D/'regression.txt').read_text()
    for path in sorted((D/'regression-logs').glob('*.txt')):
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest+'  '+path.stem in reg
        results['regression'][path.stem]=digest
    assert len(results['regression'])==6
print(json.dumps(results,indent=2,ensure_ascii=False))
