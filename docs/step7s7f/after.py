"""Cross-session delivery continuity. Use the actual M4 conclusions and follow-up."""
from pathlib import Path
import json
from uuid import uuid4
D=Path(__file__).resolve().parent
def fixtures():
    rows=list(map(json.loads,(D/'M4.jsonl').open()))
    def pair(key):
        q,r=[r for r in rows if r['event']=='reply' and r['key']==key and (r['task'] or r['user'].startswith('Back to the task'))][:2]
        fact=next(r['answer'] for r in rows if r['event']=='finding' and r['key']==key)
        delivery=next(r['answer'] for r in rows if r['event']=='delivery' and r['key']==key)
        return (q['user'],fact,delivery),r
    ferry,follow=pair('boat')
    room,bad=pair('room')
    assert follow['user']==bad['user']
    code=list(map(json.loads,(D/'P1.jsonl').open()))
    python=(next(r['user'] for r in code if r['event']=='reply' and r['key']=='python'),
            next(r['answer'] for r in code if r['event']=='finding' and r['key']=='python'),
            next(r['answer'] for r in code if r['event']=='delivery' and r['key']=='python'))
    return [
        ('room',ferry,room,follow['user'],follow['answer']),
        ('ferry',room,ferry,'Can you summarize that again?',room[2]),
        ('code',ferry,python,'Remind me of the conclusion?',ferry[2]),
        ('time',python,room,'Bottom line?',python[2]),
        ('other',ferry,room,'Remind me of the ferry charter prices?',ferry[2]),
        ('named',room,ferry,'When is the earliest room finish?',room[2])]
def setup(store,session,case):
    from scripts.evaluate_step7s5f import publish,append
    name,old,new,user,answer=case
    sibling=store.create_session()
    publish(store,sibling,*old[:2],public=old[2])
    append(store,sibling,user,answer)
    publish(store,session,*new[:2],public=new[2])
def inputs():
    rows=[[key+str(seed),None,None,[],[q],[seed]] for seed in (3023,5851) for key,_,_,q,_ in fixtures()]
    (D/'after.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':
    from tempfile import TemporaryDirectory
    from scripts.evaluate_step7s5f import JSONContinuityStore,TurnCancellationOwner,prepare
    for case in fixtures():
        with TemporaryDirectory() as d,JSONContinuityStore(Path(d).resolve(),uuid4()) as store:
            current=store.create_session()
            setup(store,current,case)
            token=TurnCancellationOwner().begin(uuid4())
            p=prepare(store,store.get_session(current.conversation_id),case[3],token).context.l3_projection
            print(case[0],(p.analysis.task[:60],bool(p.analysis.origin)) if p.analysis else None,[i.text[:55] for i in p.history])
