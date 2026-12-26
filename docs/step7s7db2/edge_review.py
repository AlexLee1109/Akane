"""Compare exact history renderings and structural imitation, no response editing."""
from recover import D, verify, rows, read, json

def review(a, b, name):
    rendered=[]
    for arm in (a,b):
        verify(arm+'-'+name)
        f=[x for x in rows(arm+'-'+name) if x['event']=='frame']
        turns=read(arm,name)
        first=[]
        for t in turns:
            first.append(f.pop(0)['rendered'])
            del f[:len(t['frames'])-1]
        assert not f
        rendered.append(first)
    cases=json.loads((D/(name+'.json')).read_text())
    results=[]
    for case,p,q,u,v in zip(cases,*rendered,read(a,name),read(b,name),strict=True):
        original=case[3][0][1]
        wrapped='{"text":'+json.dumps(original,ensure_ascii=False)+'}'
        assert wrapped in p and original in q
        def inspect(t):
            text=t['answer'].strip()
            try:
                data=json.loads(text)
            except ValueError:
                data=None
            return dict(imitation=text.startswith('{"text"'),valid=isinstance(data,dict) and 'text' in data,
                        route=t['route'],status=t['outcome'])
        results.append(dict(key=u['key'],matched=p.replace(wrapped,original)==q,
                            **{a:inspect(u),b:inspect(v)}))
    return results

if __name__=='__main__':
    out={}
    for a,b,names in [('split','replay',['edges','edgesr','alarmedge','alarmedger']),('base','literal',['edges','edgesr','alarmedge','alarmedger','format719','format1237'])]:
        for name in names:
            if (D/(b+'-'+name+'.jsonl')).exists():
                out[b+'-'+name]=review(a,b,name)
    print(json.dumps(out,indent=2))
