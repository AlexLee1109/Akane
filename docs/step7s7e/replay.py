"""Controlled public synthesis from real, already captured Qwen outputs only."""
from unittest.mock import patch
from uuid import uuid4
from read import events

def exercise(app,worker,run,source):
    from app import session
    from app.ai.inference.cancellation import TurnCancellationOwner
    from app.ai.contracts import ContextRecord, DelegationResult, required_finding_sources
    from app.ai.reasoning.reasoning import NativeBackgroundExecutor
    worker.session=session
    worker.TurnCancellationOwner=TurnCancellationOwner
    worker.profile=session._PROFILE_ID
    for i,label in enumerate(['code_617','logs_1291','boxes_617','logic_1291','tie_617','shift_1291','fare_617']):
        name=('check' if source=='team' and i>=5 else source)+'-q'+label
        rows=events(name)
        assert rows[-1]['event']=='complete'
        work,=[r for r in rows if r['event']=='work']
        fact,=[r['answer'] for r in rows if r['event']=='finding']
        if i: assert app.forget_all_memory()['memory_reset']
        worker.TASK=work['data']['task']
        worker.RETURN='What was the bottom line again? Just remind me here.'
        app._l1.model.seed=work['seed']
        run.emit('replay',source=name,seed=work['seed'])
        def fixed(executor, request, *, cancellation):
            cancellation.raise_if_cancelled()
            assert request.task == worker.TASK
            return DelegationResult(request.request_id, request.conversation_id, request.turn_id,
                                    'completed',(ContextRecord(fact,required_finding_sources(request)),))
        with patch.object(NativeBackgroundExecutor,'execute',fixed):
            worker.exercise(app,'protected')
        assert len(app.messages('programs'))==5
