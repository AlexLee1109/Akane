"""Review complete conversations at the session level and aggregate turn costs."""
from live_review import *
def groups(names,a):
    turns,ctx=[],[]
    for k in names:
        t,c=compare.read(a,k)
        assert len(t)==len(json.load((D/(k+'.json')).open())[0][4])
        assert all(row['outcome']=='completed' for row in t)
        turns.extend(t)
        ctx.extend(c)
    result=compare.stats(turns,ctx)
    result['warm_first']=st.median(t['first'] for t in turns if t['index'])
    result['words']=sum(len(t['answer'].split()) for t in turns)
    result['questions']=sum('?' in t['answer'] for t in turns)
    result['d_routes']=sum(t['route']=='D' for t in turns)
    return {k:round(v,4) for k,v in result.items()}

def session_scores(arm,names,tag):
    rng=random.Random('live-'+arm)
    shuffled=names.copy()
    rng.shuffle(shuffled)
    flips={k:rng.randrange(2) for k in shuffled}
    marks={}
    for line in (D/f'{arm}-{tag}.txt').read_text().splitlines():
        key,*pair=line.split()
        assert len(pair)==2
        marks[key]=[list(map(int,s)) for s in pair[::(-1 if flips[key] else 1)]]
    assert set(marks)==set(names)
    result={}
    for i,a in enumerate(['base',arm]):
        matrix=[v[i] for v in marks.values()]
        scores=dict(zip(['flow','character','social','continuity'],map(st.mean,zip(*matrix,strict=True)),strict=True))
        scores['overall']=st.mean(scores.values())
        result[a]=dict(n=len(matrix),means=scores,marks={k:v[i] for k,v in marks.items()},runtime=groups(names,a))
    return result

repeats=['mail2','cafe2','duel2','seat2']
if __name__=='__main__':
    arm=sys.argv[1]
    print(json.dumps({k:session_scores(arm,n,k) for k,n in [('held',cases),('confirmation',repeats)]
                      if (D/f'{arm}-{k}.txt').exists()},indent=2))
