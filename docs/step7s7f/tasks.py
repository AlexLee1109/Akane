"""Observed P1 prefix collision and new cases independent of the live idle timer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import json
D=Path(__file__).resolve().parent
def fixture():
    rows=list(map(json.loads,(D/'P1.jsonl').open()))
    question=next(r['user'] for r in rows if r['event']=='reply' and r['key']=='boat')
    fact=next(r['answer'] for r in rows if r['event']=='finding' and r['key']=='boat')
    spoken=next(r['answer'] for r in rows if r['event']=='delivery' and r['key']=='boat')
    room=next(r['user'] for r in rows if r['event']=='reply' and r['key']=='room')
    return question,fact,spoken,room

def cases():
    question,fact,spoken,room=fixture()
    prefix=question.partition('.')[0]+'. '
    return [
        ('room',question,room,False,'D'),
        ('museum',question,prefix+'A museum opens at noon. Two consecutive tours last 35 minutes each with a 5 minute gap. Can the guide leave by 13:10?',False,'D'),
        ('proof',question,prefix+'All robins are birds. Some birds migrate. Do we know if all robins migrate? Explain the logic.',False,'D'),
        ('loop',question,prefix+'Debug a Python loop that returns None after the first nonmatch. Give a complete first_odd function and explain.',False,'D'),
        ('screen',question.replace(prefix,'Can you check in the background? '),'Can you check in the background? Three movies last 40 minutes each with two 5 minute breaks. Will they fit into two hours?',False,'D'),
        ('remember',question,'Remind me of the ferry charter result without doing any new work.',True,'R'),
        ('same',question,prefix+'Recheck the ferry charter for a party of 30 with the same rates. What changes?',True,'D'),
        ('recall',question,'Was the port fee already in the charter total? Please just remind me.',True,'R'),
        ('noise',question,'A squirrel stole a sandwich today.',False,'R'),
    ]
def setup(store,old):
    from scripts.evaluate_step7s5d import publish
    question,fact,spoken,_=fixture()
    return publish(store,store.create_session(),old,fact,public=spoken)
if __name__=='__main__':
    from scripts.evaluate_step7s5d import JSONContinuityStore, TurnCancellationOwner, prepare
    from app.ai.memory.retrieval import subject_terms
    for label,old,new,want,route in cases():
        with TemporaryDirectory() as d,JSONContinuityStore(Path(d).resolve(),uuid4()) as store:
            setup(store,old)
            target=store.create_session()
            token=TurnCancellationOwner().begin(uuid4())
            p=prepare(store,target,new,token).context.l3_projection
            print(label,sorted(subject_terms(old)&subject_terms(new)),bool(p.analysis),len(p.history),'expected',want)

def write_cases(path,seeds):
    rows=[[k+str(s),None,None,[],[q],[s]] for s in seeds for k,old,q,expected,route in cases()]
    Path(path).write_text(json.dumps(rows,indent=1)+'\n')
