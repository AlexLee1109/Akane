"""Check fixed-seed equality, counts and scope across separate native exports."""
from read import events
def cases(name):
    out={}
    for r in events(name):
        if r['event']=='case':
            key=r['name']
            frames=[]
        if r['event']=='frame':
            frames.append(r['rendered'])
        if r['event']=='turn':
            out[key,r['index']]=(r['route'],r['answer'],frames)
            frames=[]
    return out
def compare(a,b):
    print(len(a),len(b),'pairs',len(a.keys()&b.keys()),'equal',sum(a[k]==b[k] for k in a.keys()&b.keys()))
if __name__=='__main__':
    for panel in ['recall','owners']:
        a=cases('opening-'+panel)
        b=cases('safe-'+panel)
        compare(a,b)
        assert a==b
    for arm in ['base','portrait']:
        for panel in ['singles','sessions']:
            a,b=[cases(arm+'-'+p) for p in (panel,panel+'2')]
            assert all(a[k][2][0]==v[2][0] for k,v in b.items() if not k[1])
            print(arm,panel,'repeat openings',sum(not k[1] for k in b))
    for arm in ['base','paired','credits','roles','archive','twin','linked']:
        past=cases(arm+'-past')
        for (name,i),(_,_,frames) in past.items():
            if name.startswith(('album','missing')):
                print(arm,name,'title','Wet Paint. Give' in frames[0],'cover','A pigeon in a hard hat.' in frames[0],len(frames[0]))
    for arm in ['base','archive','twin','linked']:
        for (name,i),(_,answer,frames) in cases(arm+'-live').items():
            if i==2: print(arm,name, 'Hugo' in frames[0] or 'Purple stripes' in frames[0],answer)
