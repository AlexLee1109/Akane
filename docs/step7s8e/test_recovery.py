"""Replay C's actual pressure readings with fake weights and the real sequential application."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from app import session
from app.ai.inference import resources
from app.ai.memory.storage import JSONContinuityStore
from app.ai.memory.findings import recover_findings


def test_fresh_admission_after_repeated_pressure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/'tests'))
    import test_lazy_duplex as fixture
    rows = list(map(json.loads, (Path(__file__).parents[1]/'step7s8c/GI.jsonl').read_text().splitlines()))
    stopped, denied = [resources.MemoryReading(**r['memory']) for r in rows if r['event']=='denied']
    recovered = next(resources.MemoryReading(**r['memory']) for r in rows if r['event']=='reclaim'
                     and r['arch']=='qwen35' and r['target']==0.5)
    assert stopped.pressure == denied.pressure == 2 and recovered.pressure == 1
    env = fixture.LazyDuplexTests()
    try:
        env.create(exclusive=True,concurrent=False,spoken=True)
        app = env.companion
        def worker(token):
            env.read = lambda: stopped
            assert token._parent._signal.wait(2)
            token.raise_if_cancelled()
        env.worker = worker
        # Use the same paging baseline as the recorded reading once the worker starts.
        env.read = lambda: replace(stopped,pressure=1,available_vm_bytes=12*2**30)
        original = app._restore_foreground
        def after_close(**kw):
            if not kw.get('retry'):
                assert [m.closed for m in env.models] == [1,1]
                env.read = lambda: denied
            return original(**kw)
        with patch.object(app,'_restore_foreground',after_close):
            task = UUID(env.turn()['task']['task_id'])
            result = env.finish(task)
        assert result.status == fixture.TaskState.CANCELLED and result.payload is None
        assert result.cancellation_cause.origin == 'native_resource_guard'
        assert app.task('popup',task)['failure']=='l2_resources'
        assert app._residency.phase == 'restore_failed'
        due = app._residency.retry_after
        assert len(env.admissions)==3 and len(env.models)==2
        env.read = lambda: recovered
        with patch.object(resources,'monotonic',return_value=due-.001), pytest.raises(session.ForegroundParked):
            env.turn('early','Early draft')
        assert len(env.admissions)==3
        env.read = lambda: denied
        with patch.object(resources,'monotonic',return_value=due), pytest.raises(session.ForegroundParked):
            env.turn('still-unsafe','Unsent draft')
        assert app._residency.retry_after == due+5 and app._residency.phase=='restore_failed'
        assert len(env.admissions)==4 and len(env.models)==2
        env.read = lambda: recovered
        with patch.object(resources,'monotonic',return_value=due+5):
            assert env.turn('healthy','Hello.')['outcome']=='completed'
        assert app.foreground_ready and env.attempts == ['gemma4','qwen35','gemma4']
        assert [(n,wait) for _,n,wait in env.admissions[2:]] == [
            (resources.UNIFIED_NATIVE_MEMORY.gemma_allocation_bytes,True)]*3
        current = app._session('popup')
        app.close()
        assert all(m.closed==1 for m in env.models)
        with JSONContinuityStore(app.root,current.profile_id) as store:
            messages=store.transcript(current.conversation_id)
            assert len(messages)==4 and messages[0].text==fixture.SOURCE
            assert messages[0].turn_id==messages[1].turn_id==task
            assert messages[2].turn_id==messages[3].turn_id!=task
            assert messages[2].text=='Hello.' and messages[3].text=='Direct fixture reply.'
            assert not recover_findings(store,current,uuid4())
    finally:
        env.doCleanups()
