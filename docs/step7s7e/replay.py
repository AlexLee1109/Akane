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
    from worker_keys import worker as result_name, labels, new
    transfer = source.endswith('new')
    combined = source.startswith('full')
    origin = 'combined' if combined else source.removesuffix('new')
    keys = new if transfer else new + labels if combined else labels
    for i,label in enumerate(keys):
        name=result_name('check' if origin=='team' and i>=5 else origin,label)
        rows=events(name)
        assert rows[-1]['event']=='complete'
        work,=[r for r in rows if r['event']=='work']
        fact,=[r['answer'] for r in rows if r['event']=='finding']
        if i: assert app.forget_all_memory()['memory_reset']
        worker.TASK=work['data']['task']
        worker.RETURN='What was the bottom line again? Just remind me here.'
        worker.replay_seed=work['seed']
        run.emit('replay',source=name,seed=work['seed'])
        def fixed(executor, request, *, cancellation):
            cancellation.raise_if_cancelled()
            assert request.task == worker.TASK
            return DelegationResult(request.request_id, request.conversation_id, request.turn_id,
                                    'completed',(ContextRecord(fact,required_finding_sources(request)),))
        with patch.object(NativeBackgroundExecutor,'execute',fixed):
            worker.exercise(app,'protected')
        assert len(app.messages('programs'))==5
