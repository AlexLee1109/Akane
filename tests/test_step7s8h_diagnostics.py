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
