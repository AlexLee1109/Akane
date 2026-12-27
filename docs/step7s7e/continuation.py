"""Compare immutable release and visual reference trial. No content heuristics."""
from audit import audit,performance,events,score
from verify_pairs import cases
from statistics import median
from read import D
from collections import Counter
def evaluate():
    panels=['solo','solo2','arc','arc2']
    rating={key:score('cast',key) for key in panels}
    measurements={}
    stimuli={}
    def script(name):
        return [(r['name'],r['questions'],r['seed']) for r in events(name) if r['event']=='case']
    for name in panels:
        assert script('reference-'+name)==script('cast-'+name)
        stimuli[name]=len(script('cast-'+name))
    for arm in ['reference','cast']:
        totals=[]
        for name in panels:
            key=arm+'-'+name
            result=audit(key)
            assert result['completed']==result['asks']==result['native'] and not result['delegates']
            totals.append(result)
            if name.endswith('2'):
                orig=cases(key[:-1])
                assert all(orig[k][2]==v[2] for k,v in cases(key).items() if k[1]==0)
        assert sum(r['asks'] for r in totals)==60
        measurements[arm]={'groups':performance(arm,panels),
            'min_vm_bytes':min(r['min_vm'] for r in totals),
            'pageout_mib':sum(r['pageout_mib'] for r in totals),'swap_mib':sum(r['swap_mib'] for r in totals),
            'load_range':[min(r['load'] for r in totals),max(r['load'] for r in totals)]}
    refs=script('base-dev')+script('production-localgate')
    checks={}
    for arm in ['aside','beat','cast','chat']:
        name=arm+'-voice'
        assert all(s in refs for s in script(name))
        data=audit(name)
        checks[arm]=dict(completed=data['completed'],D=data['delegates'])
    for panel in ['fresh','stories']:
        for arm in ['stage','mass','beat','chat','cast']:
            assert script(arm+'-'+panel)==script('production-'+panel)
    for arm in ['cast','reference']:
        counts=Counter()
        for p in panels:
            for r in events(arm+'-'+p):
                if r['event']=='turn':
                    counts['words']+=len(r['answer'].split())
                    counts['ends_question']+=int(r['answer'].strip().endswith('?'))
        measurements[arm].update(counts)
    return dict(names={'base':'2511db3 reference','cast':'experimental visual framing'},
                scripts=stimuli,ratings=rating,runtime=measurements,screen=checks)
if __name__=='__main__':
    info=evaluate()
    print(info['scripts'])
    for name,data in info['runtime'].items():print(name,data)
    print(info['screen'])
