import os
from unittest.mock import patch

import pytest
from app import config
from scripts.gguf_fixture import metadata_only_gguf


def test_saved_idle_and_live_override(tmp_path,monkeypatch):
    key='NEXT_L2_IDLE_UNLOAD_SECONDS'
    with patch.dict(os.environ,clear=True):
        monkeypatch.setattr(config,'_local_secrets',None)
        monkeypatch.setattr(config,'PROJECT_ROOT',tmp_path)
        active=config.load_settings({})
        active.next_l1_model_path.parent.mkdir()
        active.next_l1_model_path.write_bytes(metadata_only_gguf('gemma4'))
        active.next_l2_model_path.write_bytes(metadata_only_gguf('qwen35'))
        prefs=tmp_path/'prefs'
        for duration in (60,120,300):
            view=config.runtime_preferences(prefs,active,{key:duration})
            assert view['restart_required']==(duration!=60)
            assert config.load_settings(config.read_runtime_preferences(prefs)).next_l2_idle_unload_seconds==duration
        for invalid in (False,0,-1,86401,1.5,'300'):
            with pytest.raises(ValueError):
                config.runtime_preferences(prefs,active,{key:invalid})
        os.environ['AKANE_'+key]='2.5'
        view=config.runtime_preferences(prefs,active)
        assert key in view['overrides'] and view['configured']['idle_unload_seconds']==2.5
        with pytest.raises(ValueError,match='override'):
            config.runtime_preferences(prefs,active,{key:60})
        os.environ['AKANE_NEXT_L2_CONCURRENT']='true'
        view=config.runtime_preferences(prefs,active)
        assert not view['saved_concurrent'] and view['configured']['concurrent']
        assert not view['effective']['concurrent'] and view['restart_required']
        del os.environ['AKANE_NEXT_L2_CONCURRENT']
        del os.environ['AKANE_'+key]
        assert config.runtime_preferences(prefs,active,reset=True)['values'][key]==60


@pytest.mark.parametrize('duration',[60,120,300])
def test_idle_window_begins_after_release(duration):
    from threading import Event
    from uuid import UUID
    import test_lazy_duplex as duplex
    case=duplex.LazyDuplexTests()
    entered,finish=Event(),Event()
    def hold(token):
        entered.set()
        assert finish.wait(3)
        return '{"text":"Complete."}'
    try:
        case.create(profiled=True)
        case.companion._l2.model.idle_seconds=duration
        case.worker=hold
        job=UUID(case.turn()['task']['task_id'])
        assert entered.wait(2)
        with case.scheduler._condition:
            assert case.scheduler._idle_until is None and not case.models[-1].closed
        finish.set()
        assert case.finish(job).status==duplex.TaskState.COMPLETED
        with case.scheduler._condition:
            assert case.scheduler._condition.wait_for(lambda:case.scheduler._idle_until is not None,1)
            assert case.scheduler._idle_until==duration
        case.expire_idle(case.models[-1])
        assert case.status()['last_unload_reason']=='idle'
    finally:
        finish.set()
        case.doCleanups()
