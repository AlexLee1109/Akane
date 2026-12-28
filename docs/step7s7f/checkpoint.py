"""Recompute machine observations. Preserve partial and failed ledgers."""
from pathlib import Path
import json,statistics,math,sys,subprocess
D=Path(__file__).resolve().parent
def stats(seq):
    values=sorted(v for v in seq if v is not None)
    if not values:return None
    return {'n':len(values),'median':round(statistics.median(values),4),'p95':round(values[math.ceil(.95*len(values))-1],4)}
def summarize(path):
    rows=[json.loads(l) for l in path.open() if l.endswith('\n')]
    if not rows:return {'status':'empty'}
    def ev(name):return [r for r in rows if r['event']==name]
    vm=[r.get('memory') or r.get('vm') for r in rows if 'memory' in r or 'vm' in r]
    turns=ev('turn')
    answers=ev('reply')+turns
    data=dict(last=rows[-1]['event'],elapsed=rows[-1].get('t'),turns=len(answers),samplers=len(ev('sampler')),
              delegated=sum(r.get('task') is True or r.get('route')=='D' for r in answers))
    if vm:
        data.update(min_vm=min(r['available_vm_bytes'] for r in vm),pressure=max(r['pressure'] for r in vm),
                    peak_swap_delta=max(r['swap_mib']-vm[0]['swap_mib'] for r in vm),
                    pageouts=vm[-1]['pageout_mib']-vm[0]['pageout_mib'])
    if ev('guard'):
        data.update(guards=len(ev('guard')),denied=sum(not r['ok'] for r in ev('guard')),
                    peak_rss=max(r.get('rss',0) for r in rows),peak_footprint=max(r.get('physical',0) for r in rows))
        q=[r['times'] for r in ev('end') if r['q'] and r['times']]
        local=[r['times'] for r in ev('end') if not r['q'] and r['times']]
        data.update(overlap=[n for a in local if (n:=sum(a[0]<x<a[-1] for b in q for x in b))])
        data['jobs']={r['key']:[r['status'],r['terminal']['failure'],r['terminal']['execution_seconds'],
           next((round(v['t']-r['t'],4) for v in ev('delivery') if v['key']==r['key']),None)] for r in ev('result')}
        data['reopened']=len(ev('reopen'))
    if ev('reopen'):data.update(reopened=len(ev('reopen')),reopened_entries=sum(r['entries'] for r in ev('reopen')))
    if ev('duration'):data.update(monitored_seconds=ev('duration')[0]['elapsed'])
    if ev('speech'):data.update(speech=[{'words':r['word_events'],'audio_s':r['audio'][0][0],'lead_s':r['lag']} for r in ev('speech')])
    if turns and len(turns)!=len(ev('context')):
        assert rows[-1]['event']!='complete'
        return data
    if turns:
        for group,items in [('open',[i for i,r in enumerate(turns) if i and r['index']==0]),
                            ('follow',[i for i,r in enumerate(turns) if r['index']>0])]:
            if not items:continue
            block=[turns[i] for i in items]
            data[group]=dict(first=stats(r['first'] for r in block),complete=stats(r['seconds'] for r in block),
                decode=stats(ev('context')[i]['tps'] for i in items),
                positions=sum(r['frames'][0]['input'] for r in block),reuse=sum(r['frames'][0]['reused'] for r in block),
                questions=sum(r['answer'].endswith('?') for r in block),words=sum(len(r['answer'].split()) for r in block))
    return data
if __name__=='__main__':
    revision=subprocess.check_output(['git','-C',str(D),'log','-1','--format=%H','--','../../app'],text=True).strip()
    tree=subprocess.check_output(['git','-C',str(D),'rev-parse','HEAD:app'],text=True).strip()
    info={'production':revision,'app':tree,'status':sys.argv[1] if len(sys.argv)>1 else 'IN PROGRESS',
          'baseline':'2511db364965d01b755b3ec357ecfc8272de37c7',
          'runs':{p.stem:summarize(p) for p in sorted(D.glob('*.jsonl')) if p.stem!='V1'}}
    if (D/'assessment.json').exists():
        info['assessment']=json.loads((D/'assessment.json').read_text())
    print(json.dumps(info,indent=2))
