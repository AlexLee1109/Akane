"""Audit matched native boundaries and calculate runtime metrics."""
from review import *
def audit(arm,b):
    rows=list(map(json.loads,(D/f'{arm}-{b}.jsonl').read_text().splitlines()))
    m=[r['memory'] for r in rows if 'memory' in r]
    report={'pressure':max(r['pressure'] for r in m),'entry_swap':m[0]['swap_mib'],
            'exit_swap':m[-1]['swap_mib'],'pageout':m[-1]['pageout_mib']-m[0]['pageout_mib']}
    t=read(arm,b)
    if not t: return report
    failures=[(r['key'],r['index']) for r in t if r['outcome']!='completed']
    if failures:
        expected = sum(len(script[4])*len(script[5]) for script in json.loads((D/f'{b}.json').read_text()))
        assert [r['seed'] for r in rows if r['event']=='effective']==[r['seed'] for r in t for _ in r['frames']]
        report.update(disqualified=True,failures=failures,attempted=len(t),expected=expected)
        return report
    report.update(summary(arm,b))
    assert all(r['outcome']=='completed' for r in t)
    actual=[r['seed'] for r in rows if r['event']=='effective']
    if actual:
        assert actual==[r['seed'] for r in t for _ in r['frames']]
    else:
        assert arm in ('base','entropy') and b in ('fresh','threads','guard','roles','repeat')
        actual=[320]
    report['effective_seeds']=sorted(set(actual))
    report['D']=[r['key'] for r in t if r['route']=='D']
    hooks=sum(r['event'] in ('temperature','shortlist') for r in rows)
    if arm in ('entropy','finish'):
        assert hooks==len(t)-len(report['D'])
    report['public_hooks']=hooks
    if arm!='base' and (D/f'base-{b}.jsonl').exists():
        pairs=list(zip(read('base',b),t,strict=True))
        assert all((u['key'],u['index'])==(v['key'],v['index']) for u,v in pairs)
        report['changed_prompts']=[u['key']+'_'+str(u['index']) for u,v in pairs
                                   if u['frames'][0]['sha']!=v['frames'][0]['sha']]
        report['same_answers']=sum(u['answer']==v['answer'] for u,v in pairs)
    return report

if __name__=='__main__':
    out={'runtime':{},'ratings':{}}
    for f in sorted(D.glob('*-*.jsonl')):
        arm,b=f.stem.split('-')
        if b=='repeat' or f.name.startswith('partial'): continue
        if '"event": "complete"' not in f.read_text().splitlines()[-1]:continue
        out['runtime'][f.stem]=audit(arm,b)
    for f in D.glob('*-scores.json'):
        out['ratings'][f.stem.split('-')[0]]=scores(json.loads(f.read_text()))
    print(json.dumps(out,indent=2,sort_keys=True))
