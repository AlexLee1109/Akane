"""Local application, synthetic profiles and real L2 scheduler."""
from dataclasses import replace
import json
from time import monotonic
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

import test_lazy_duplex as duplex
from app.ai.inference.model import GenerationMetrics
from app.ai.reasoning.tasks import TaskState
from app.diagnostics import TerminalHistory, _classify


@pytest.fixture
def pair():
    case = duplex.LazyDuplexTests()
    try:
        case.create(profiled=True)
        yield case
    finally:
        case.doCleanups()


@pytest.mark.parametrize('reason,expected', [('length','finding_exhausted'),('reasoning_incomplete','reasoning_incomplete'),
                                            ('stop','malformed_finding'), ('closed','missing_end_turn')])
def test_failure_is_terminal_private_and_durable(pair,reason,expected):
    def worker(token):
        start = monotonic()
        pair.models[-1].last_metrics = GenerationMetrics(
            335,256, sampled_tokens=1276, reasoning_tokens=1023, finding_tokens=253,
            started_monotonic=start, finding_started_monotonic=start+40,
            generator_exit_monotonic=start+58, finish_reason=reason)
        return '{"text":"PRIVATE_SAMPLE"'
    pair.worker = worker
    task = UUID(pair.turn()['task']['task_id'])
    result = pair.finish(task)
    assert result.status==TaskState.FAILED and not result.payload
    app = pair.companion
    row = app.task('popup',task)['terminal']
    assert row['failure']==expected and row['sampled_tokens']==1276 and row['finding_tokens']==253
    assert (row['reasoning_seconds'],row['finding_seconds'])==(40,18)
    assert row['pressure']==1 and row['lease']=='simultaneous'
    assert not list(app.root.rglob('findings/*.json'))
    history = TerminalHistory(app._store._profile_dir, app._residency, 'sequential')
    assert history.rows[-1]==row and history.writable
    path, = app.root.rglob('l2-diagnostics.json')
    assert not (path.stat().st_mode & 0o077)
    assert 'PRIVATE_SAMPLE' not in path.read_text() and duplex.SOURCE.strip() not in path.read_text()


def test_history_bound_and_delivery_failure(pair):
    task = UUID(pair.turn()['task']['task_id'])
    result = pair.finish(task)
    assert result.status==TaskState.COMPLETED and result.terminal['failure'] is None
    scheduler = pair.scheduler
    scheduler.record_delivery_failure(result.profile_id,task,'private diagnostic')
    assert scheduler.history.rows[-1]['failure']=='delivery_failed'
    with scheduler._condition:
        entry = scheduler._entry(result.profile_id,task)
        for _ in range(36):
            copy = replace(entry, job=replace(entry.job,job_id=uuid4()), result=replace(result,terminal=None))
            scheduler.history.record(copy, 5)
    assert len(scheduler.history.rows)==32
    assert 'private diagnostic' not in json.dumps(scheduler.history.rows)


@pytest.mark.parametrize('error,classification',[
    ('L2ResourceError: Unsafe macOS memory pressure level 2','memory_pressure'),
    ('L2ResourceError: Host swap increased','paging_guard'),
    ('L2ResourceError: Qwen L2 initialization failed.','construction_failed'),
    ('L2CapacityError: insufficient memory','admission_refused'),
    ('L2ResourceError: Invalid counters','invalid_counters')])
def test_resources(error, classification):
    result = SimpleNamespace(status=TaskState.FAILED, error=error, execution_timed_out=False,cancellation_cause=None)
    job = SimpleNamespace(delivery_error=None,invalidated=False)
    assert _classify(SimpleNamespace(result=result,job=job),'')==classification


def test_restart_discovery_and_relocation_after_failure(pair, tmp_path):
    from app.ai.memory.files import LOCAL_PROFILE_ID, _active_root, _publish
    from app.ai.memory.migration import relocate
    from app.ai.memory.storage import JSONContinuityStore

    pair.worker = lambda _: 'malformed'
    row = pair.finish(UUID(pair.turn()['task']['task_id'])).terminal
    assert row['failure'] == 'malformed_finding'
    (tmp_path / 'app').mkdir()
    old = tmp_path / 'app/memory'
    with JSONContinuityStore(old, LOCAL_PROFILE_ID, single_profile=True) as store:
        store.create_session()
        _publish(store._profile_dir, 'l2-diagnostics.json', {'tasks': [row]}, None)

    def reopen(path):
        assert _active_root(tmp_path) == path
        with JSONContinuityStore(path, LOCAL_PROFILE_ID, project=tmp_path) as store:
            assert TerminalHistory(store._profile_dir, None, 'sequential').rows == (row,)

    reopen(old)
    relocate(tmp_path, check_idle=lambda _: None)
    target = tmp_path / 'data'
    reopen(target)
    (target / 'l2-diagnostics.json').chmod(0o644)
    with pytest.raises(ValueError, match='private'):
        _active_root(tmp_path)


def test_failure_recovery_through_retention_and_multiple_reloads(pair):
    def broken(_):
        raise RuntimeError('private fixture error')
    for i in range(36):
        pair.worker = broken if i % 2 else lambda _: 'malformed'
        task = UUID(pair.turn(str(i), session=f'round{i}')['task']['task_id'])
        result = pair.finish(task)
        assert result.status == TaskState.FAILED and not result.payload
        assert result.terminal['failure'] == ('native_exception' if i % 2 else 'malformed_finding')
        if i % 9 == 8:
            pair.expire_idle(pair.models[-1])
        assert pair.scheduler.pending_background_count() == 0
    assert len(pair.scheduler.history.rows) == len(pair.scheduler._jobs) == 32
    assert all(model.closed == 1 for model in pair.models[1:])
    assert not pair.gemma.closed
    pair.worker = lambda _: '{"text":"Complete."}'
    result = pair.finish(UUID(pair.turn('recovered')['task']['task_id']))
    assert result.status == TaskState.COMPLETED and result.terminal['failure'] is None
    assert len(pair.scheduler.history.rows) == 32
