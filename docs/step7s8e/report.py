"""Derive owner intervals, turn timings and matched numerical probes from flushed ledgers."""
from pathlib import Path
import json
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from step7s8c import report as prior


def read(name):
    if name=='B':
        path=here.parent/'step7s8b/measurements.jsonl'
    elif name in ('EC','EM','GT'):
        path=here/(name+'.jsonl')
    else:
        return prior.read(name)
    return list(map(json.loads,path.read_text().splitlines()))


def events(rows,label):
    return [r for r in rows if r['event']==label]


def reduce_case(name):
    rows=read(name)
    if name=='B':
        # B predates C's effective-shape observer. Mark the role only, leave getters unknown.
        for r in events(rows,'owner'):
            rows.insert(rows.index(r)+1,dict(event='effective',shape=None,pairs=None,
                                            role='L1' if r['arch']=='gemma4' else 'L2'))
    elif rows[-1]['event']!='complete':
        raise ValueError(f'{name} incomplete. Inspect the ledger directly.')
    owners=list(prior.metrics(rows))
    for m,load in zip(owners,events(rows,'guarded_l2_load')):
        m['guarded_load']=load['ms']/1000
    turns=[{k:r[k] for k in ('case','seconds','ttft','public')} for r in events(rows,'reply')]
    result=dict(owners=owners,turns=turns)
    if events(rows,'delivery'):
        delivery=events(rows,'delivery')[0]
        result['delivery']=delivery['state']
        result['continuation_seconds']=delivery['t']-events(rows,'request')[0]['t'] if delivery['public'] else None
    if events(rows,'teacher'):
        result['fidelity']=prior.fidelity(rows,read('G0' if name[0]=='G' else 'Q0'))
    return result


if __name__=='__main__':
    for name in sys.argv[1:]:
        result=reduce_case(name)
        for m in result.pop('owners'):
            prior.compact(name,m)
            print('entry, minimum pool, guarded load, restoration, reclamation',
                  round(m['entry'],2),round(m['min_pool'],2),m.get('guarded_load'),m['restore'],m['recovery'])
        print(result)
