"""Validate and review recovery runs. Synthetic ledgers only, no inference."""
import hashlib
import json
from statistics import median
from pathlib import Path
import sys

from held import session_scores, repeats
from audit import audit
from review import scores, read
from live_review import random

D = Path(__file__).resolve().parent
fresh = 'lift stage hush bard grudge raincoat kitchen thaw'.split()
panels = {'transfer':['tuba','chair','museum','brunch'],'new':fresh,'newrepeat':[k+'r' for k in fresh[::2]],'confirmation':repeats,
          'screen':['mail','talk']}

def rows(name):
    return list(map(json.loads,(D/(name+'.jsonl')).read_text().splitlines()))

def verify(name):
    arm,batch=name.split('-')
    events=rows(name)
    assert events[-1]['event']=='complete' and events[-2]['event']=='released', name
    mem=[x['memory'] for x in events if 'memory' in x]
    assert all(m['pressure']==1 and m['swap_mib']<=mem[0]['swap_mib'] and
               0<=m['pageout_mib']-mem[0]['pageout_mib']<=8 for m in mem)
    samples=[x for x in events if x['event']=='frame']
    assert samples and all(hashlib.sha256(f['rendered'].encode()).hexdigest()==f['sha']
                           for f in samples if 'rendered' in f)
    out={'min_available_mib':round(min(m['available_vm_bytes'] for m in mem)/2**20,1),
         'max_available_drop_mib':round((mem[0]['available_vm_bytes']-min(m['available_vm_bytes'] for m in mem))/2**20,1),
         'max_pressure':max(m['pressure'] for m in mem),
         'swap_growth_mib':max(m['swap_mib'] for m in mem)-mem[0]['swap_mib'],
         'pageout_mib':mem[-1]['pageout_mib']-mem[0]['pageout_mib']}
    turns=read(arm,batch)
    if not turns:
        assert batch in ('controlled','protected','speech','failure')
        def extract(event):
            return [x for x in events if x['event']==event]
        if batch in ('controlled','protected'):
            out['printer'] = {tag:extract(tag) for tag in ('authorized','validated','delivery')}
            out['pending'] = events[-1]['pending']
            out['reopened'] = events[-1]['reopened']
        if batch == 'speech':
            out['word_events'] = [x['word_events'] for x in extract('speech')]
            out['pcm_before_words'] = [x['lag']>0 for x in extract('speech')]
        return out
    expected=[(k+str(seed),i,seed) for k,_,_,_,qs,seeds in json.loads((D/(batch+'.json')).read_text())
              for seed in seeds for i in range(len(qs))]
    actual=[(t['key'],t['index'],t['seed']) for t in turns]
    failed = {t['key']:t['index'] for t in turns if t['outcome']!='completed'}
    assert actual==[(k,i,s) for k,i,s in expected if k not in failed or i<=failed[k]]
    assert [(e['key'],e['index'],e['seed']) for e in events if e['event']=='effective']==[
        (t['key'],t['index'],t['seed']) for t in turns for f in t['frames']]
    assert [(s['sha'],s['positions'],s['seed']) for s in samples]==[
        (f['sha'],f['input'],t['seed']) for t in turns for f in t['frames']]
    assert all(f['reserve']+f['input']<=4096 for t in turns for f in t['frames'])
    if arm in ('continuity','scope'):
        out['exchange_frames'] = sum(f['exchange'] for f in samples)
        out['frames'] = len(samples)
    if len(turns)==1:
        # No warm observation in a one-turn isolated profile.
        out.update(turns=1,first=turns[0]['first'],effective_seeds=[turns[0]['seed']],
                   outcome=turns[0]['outcome'],route=turns[0]['route'])
    else:
        out.update(audit(arm,batch))
    return out

def display(arm,tag):
    names=panels[tag].copy()
    rng=random.Random('live-'+arm)
    rng.shuffle(names)
    for name in names:
        flip=rng.randrange(2)
        a,b=[read(x,name) for x in ('base',arm)][::(-1 if flip else 1)]
        print(name)
        for q,x,y in zip(json.load((D/(name+'.json')).open())[0][4],a,b,strict=True):
            print('>',q)
            print(x['answer'],'|',y['answer'])

def report():
    output={'b2_ratings':{},'runs':{},'conversation':{},
            'reference_app':'421bb23636b4c0705846721b4405ff8532f25575',
            'cue':json.loads((D/'cue_results.json').read_text()),
            'excluded':[f.name for f in sorted(D.glob('*-*.jsonl'))
                        if f.stem.startswith('partial') or f.stem.endswith('-repeat')]}
    for f in sorted(D.glob('*-scores.json')):
        output['b2_ratings'][f.stem.split('-')[0]]=scores(json.loads(f.read_text()))
    for f in sorted(D.glob('*-*.jsonl')):
        if f.name in output['excluded']:
            continue
        if any(x['event']=='frame' for x in rows(f.stem)):
            output['runs'][f.stem]=verify(f.stem)
        else:
            output['runs'][f.stem]=dict(audit(*f.stem.split('-')),inherited=True)
    for name in panels['screen']:
        assert output['runs']['base-'+name]['effective_seeds']==[581]
    for tag,names in panels.items():
        for marks in sorted(D.glob('*-'+tag+'.txt')):
            arm=marks.stem.split('-')[0]
            assert all(arm+'-'+k in output['runs'] and 'base-'+k in output['runs'] for k in names)
            pair=session_scores(arm,names,tag)
            for a in ('base',arm):
                metrics=pair[a]['runtime']
                turns=[t for k in names for t in read(a,k)]
                metrics.update(opening_first=median(t['first'] for t in turns if not t['index']),
                               second_first=median(t['first'] for t in turns if t['index']==1),
                               ending_question=sum(t['answer'].rstrip().endswith('?') for t in turns))
                if tag!='screen':
                    metrics['median_max_available_drop_mib']=median(
                        output['runs'][a+'-'+k]['max_available_drop_mib'] for k in names)
            for k in names:
                x,y=[read(a,k)[0] for a in ('base',arm)]
                assert x['seed']==y['seed'] and x['index']==y['index']==0
            gains=[sum(pair[arm]['marks'][k])-sum(pair['base']['marks'][k]) for k in names]
            pair.update(delta=round(sum(gains)/(4*len(names)),4),
                        wins=sum(g>0 for g in gains),losses=sum(g<0 for g in gains))
            output['conversation'][marks.stem]=pair
    return output


def final_report():
    from edge_review import review
    out = report()
    assert {'thread-new', 'thread-newrepeat', 'scope-transfer'} <= out['conversation'].keys()
    out.update(status='ISSUES', production_app=out['reference_app'], adopted=[],
               experimental='Thread improved sustained 719 and 1237 ratings, lost singles and routing.',
               qualification='Neither scoped repair preserved explicit work on the frozen follow-up.')
    # The two labels refer to a known synthetic case. These comparisons are
    # offline frame/transport checks, never inputs to the production router.
    url = read('thread','roles')[6]
    assert (url['key'],url['index'],url['route']) == ('tails320',2,'D')
    for seed, route in [(320,'D'),(947,'R')]:
        frozen, = read('thread',f'contexturl{seed}')
        assert frozen['frames'][0]['sha'] == url['frames'][0]['sha'] and frozen['route']==route
    out['url_reproduced_frame'] = url['frames'][0]['sha']
    out['operational']={}
    for name in ['bound','boundr']:
        base=read('base',name)
        assert base[-1]['route']=='D'
        for arm in ['continuity','scope']:
            repaired=read(arm,name)
            assert all(x['key']==y['key'] for x,y in zip(base,repaired,strict=True))
            assert repaired[1]['frames'][0]['sha']==base[1]['frames'][0]['sha']
            assert repaired[1]['answer']==base[1]['answer']
            out['operational'][arm+'-'+name]={
                'same_first_frame':[x['key'] for x,y in zip(base,repaired)
                                    if x['frames'][0]['sha']==y['frames'][0]['sha']],
                'shop':{k:repaired[-1][k] for k in ('route','outcome')},
                'shop_draws':repaired[-1]['frames'][0]['output']}
    out['history']={}
    for a,b,fixtures in [('split','replay',('edges','edgesr','alarmedge','alarmedger')),
                         ('base','literal',('edges','edgesr','alarmedge','alarmedger')),
                         ('base','literal',('format719','format1237'))]:
        pairs=[item for batch in fixtures for item in review(a,b,batch) if item['matched']]
        out['history'][b+'-'+fixtures[0]]=dict(n=len(pairs),before=sum(p[a]['imitation'] for p in pairs),
                                                after=sum(p[b]['imitation'] for p in pairs))
    return out
if __name__=='__main__':
    if len(sys.argv)==3:
        display(*sys.argv[1:])
    else:
        print(json.dumps(final_report(),indent=2))
