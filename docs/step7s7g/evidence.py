from compare import load,read
from statistics import median
def collect(label):
    rows=load(label)
    turns=[r for r in rows if r['event']=='turn']
    frames=[r for r in rows if r['event']=='frame']
    contexts=[r for r in rows if r['event']=='context']
    assert len(frames)==len(turns)==len(contexts)
    return turns,frames,contexts
for name in ('F','echo'):
    follow=[]
    for panel in ('play1','play2'):
        label=name+'-'+panel
        ts,fs,cs=collect(label)
        assert all(t['outcome']=='completed' and t['route']=='R' for t in ts)
        qs=[r['user'] for r in load(label) if r['event']=='input']
        follow.extend((t,c) for t,c in zip(ts[1:],cs[1:]))
        print(label, 'history counts', [c['retained'] for c in cs])
        for ask,prior in ([(7,[5,6]),(8,[1]),(10,[9])] if panel=='play1' else [(10,[7,8,9]),(11,[5,6]),(15,[1])]):
            f=fs[ask-1]
            for old in prior:
                print('Q',ask,'earlier',old,'user literal',qs[old-1] in f['rendered'],
                      'model literal',ts[old-1]['answer'] in f['rendered'],'positions',f['positions'])
    print('live follow medians',name,*[round(median(fn(t,c) for t,c in follow),4) for fn in (
        lambda t,c:t['first'],lambda t,c:t['seconds'],lambda t,c:c['tps'])])
for name,panel in [('cue','dev'),('source','dev'),('echo','dev'),('source','held'),('echo','new'),('echo','play1'),('echo','play2')]:
    left=read('F-'+panel)
    right=read(name+'-'+panel)
    pairs=[(x,y) for k in left for x,y in zip(left[k],right[k])]
    ts,fs,cs=collect(name+'-'+panel)
    ts0,fs0,_=collect('F-'+panel)
    init=[f['sha'] for t,f in zip(ts,fs) if not t['index']]
    init0=[f['sha'] for t,f in zip(ts0,fs0) if not t['index']]
    print(name,panel,'shared inputs',sum(x[0]==y[0] for x,y in pairs),'identical answers',sum(x[1]==y[1] for x,y in pairs),'paired',len(pairs),'equal opening frames',sum(x==y for x,y in zip(init,init0)),len(init))
    if name in ('cue','echo'):assert init==init0
