"""Summarize integration outcomes without copying full generated answers."""
from review import D
import json
def integration(arm='currentrc'):
    out={}
    for tag in ('protected','controlled','failure','speech'):
        rows=list(map(json.loads,(D/f'{arm}-{tag}.jsonl').read_text().splitlines()))
        def get(name):
            return [r for r in rows if r['event']==name]
        assert rows[-1]['event']=='complete'
        assert all(s['seed']==320 for s in get('sampler'))
        if tag=='speech':
            speech=get('speech')
            assert len(speech)==2 and all(r['audio'][0][0]<r['first_word'] for r in speech)
            out[tag]=[dict(words=r['word_events'],audio_lead_ms=round(1000*r['lag'],2)) for r in speech]
            continue
        assert get('authorized') and get('authorized')[0]['exact'] and rows[-1]['pending']==0
        out[tag]=dict(reopened=rows[-1]['reopened'],pending=0)
        if tag=='failure':
            assert get('injected')[0]['status']=='FAILED' and not get('reply')[1]['task']
            out[tag].update(failure='injected',retried=False)
        else:
            assert get('delivery')[0]['status']=='consumed' and all(get('validated')[0]['totals'])
            assert get('terminal')[0]['status']=='COMPLETED'
            assert all(value in get('delivery')[0]['answer'] for value in ('$48','$54','$53','$5.00','Orchid'))
            assert '$48' in get('reply')[-1]['answer']
            out[tag].update(delivery='consumed',totals=3,margin=5)
    return out
if __name__=='__main__':print(integration())
