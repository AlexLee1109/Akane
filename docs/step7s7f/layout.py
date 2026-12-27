"""Replay actual archived worker results via normal application delivery."""
import json
from pathlib import Path
from unittest.mock import patch
from uuid import UUID
D=Path(__file__).resolve().parent
def data():
    rows=list(map(json.loads,(D/'P1.jsonl').open()))
    job=next(r for r in rows if r['event']=='result' and r['key']=='python')
    q=next(r['user'] for r in rows if r['event']=='reply' and r['key']=='python')
    answer=next(r['answer'] for r in rows if r['event']=='finding' and r['key']=='python')
    for n in (3023,8111):
        yield 'p1',n,q,answer,UUID(job['terminal']['task_id'])
    for name in ('production-qcode_617','block-qloop_3181','production-qboxes_617','base-qalias_2081','base-qvotes_3181','base-qfare_617'):
        rows=list(map(json.loads,(D.parent/'step7s7e'/(name+'.jsonl')).open()))
        work=next(r for r in rows if r['event']=='work')
        answer=next(r['answer'] for r in rows if r['event']=='finding')
        yield name,work['seed'],work['data']['task'],answer,None

def exercise(app,worker,run,source):
    from app import session
    from app.ai.inference.cancellation import TurnCancellationOwner
    from app.ai.contracts import ContextRecord,DelegationResult,required_finding_sources
    from app.ai.reasoning.reasoning import NativeBackgroundExecutor
    worker.session=session
    worker.TurnCancellationOwner=TurnCancellationOwner
    worker.profile=session._PROFILE_ID
    uuid5=worker.uuid5
    for i,(label,seed,text,fact,ident) in enumerate(data()):
        if i: assert app.forget_all_memory()['memory_reset']
        worker.TASK=text
        worker.RETURN='What was the bottom line again? Just remind me here.'
        worker.replay_seed=seed
        run.emit('replay',source=label,seed=seed)
        def fixed(executor,request,*,cancellation):
            cancellation.raise_if_cancelled()
            assert request.task==text
            return DelegationResult(request.request_id,request.conversation_id,request.turn_id,
                'completed',(ContextRecord(fact,required_finding_sources(request)),))
        def stable(key,user):
            return ident if ident and user==text else uuid5(key,user)
        with patch.object(worker,'uuid5',stable),patch.object(NativeBackgroundExecutor,'execute',fixed):
            worker.exercise(app,'protected')
        assert len(app.messages('programs'))==5
