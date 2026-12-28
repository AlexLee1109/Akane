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
    if source=='exactcarry':
        source='fullcarry'
        # Same synthetic conversation ID as the live P1 exchange.
        session_id=app._session_uuid
        app._session_uuid=lambda key: session_id('python' if key=='programs' else key)
        assert str(app._session_uuid('programs'))=='481b1726-d55a-54bb-8c31-3db643d9b61c'
    from transfer_code import cases
    for i,(label,seed,text,fact,ident) in enumerate(cases() if source=="transfer" else data()):
        if source in ('carry','fullcarry'):
            if i>1: break
            from tasks import fixture,setup
            from scripts import evaluate_step7s5d
            from uuid import uuid4
            rows=list(map(json.loads,(D/'P1.jsonl').open()))
            boat=next(r['terminal'] for r in rows if r['event']=='result' and r['key']=='boat')
            if i: assert app.forget_all_memory()['memory_reset']
            with patch.object(evaluate_step7s5d,'uuid4',side_effect=[UUID(boat['task_id']),UUID(boat['runtime_epoch']),uuid4(),uuid4()]):
                setup(app._ensure_store(),fixture()[0])
            if source=='fullcarry':
                from app.ai.contracts import HistoryEntry
                room=next(r for r in rows if r['event']=='reply' and r['key']=='room')
                sid=app._store.create_session().conversation_id
                turn=uuid4()
                app._store.append_turn(sid,HistoryEntry(turn,'user',room['user']),HistoryEntry(turn,'assistant',room['answer']))
        elif i: assert app.forget_all_memory()['memory_reset']
        worker.TASK=text
        worker.RETURN='What was the bottom line again? Just remind me here.'
        worker.replay_seed=seed
        run.emit('replay',source=label,seed=seed)
        def fixed(executor,request,*,cancellation):
            cancellation.raise_if_cancelled()
            assert request.task==text
            sources=required_finding_sources(request)
            if source=='fullcarry':
                sources+=request.reasoning_context.sources
                run.emit('support',count=len(request.reasoning_context.sources))
            return DelegationResult(request.request_id,request.conversation_id,request.turn_id,
                'completed',(ContextRecord(fact,sources),))
        def stable(key,user):
            return ident if ident and user==text else uuid5(key,user)
        with patch.object(worker,'uuid5',stable),patch.object(NativeBackgroundExecutor,'execute',fixed):
            worker.exercise(app,'protected')
        assert len(app.messages('programs'))==5
