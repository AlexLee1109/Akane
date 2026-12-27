"""Record seed-confirmed public timings and validate delivery event order."""
from read import events,D
from audit import audit
def verify():
    out={}
    for name in ('protected','controlled','failure','speech'):
        n='production-'+name
        rows=events(n)
        audit(n)
        assert all(r['seed']==320 for r in rows if r['event']=='sampler')
        out[name]=[r for r in rows if r['event'] in ('terminal','authorized','finding','speech','validated','reply','delivery','complete')]
    return out
if __name__=='__main__':
    for k,group in verify().items():
        print(k)
        for r in group:
            if r['event']=='speech':
                print('speech',r['word_events'],r['answer'],round(1000*(r['first_word']-r['audio'][0][0]),2))
            else:print(r)
