"""Live L2 metrics must be scoped to the active scheduler lease."""
from types import SimpleNamespace
from threading import Event
from uuid import uuid4

from app.ai.background.scheduler import InferenceScheduler, _Background
from app.ai.background.contracts import TaskState


def test_live_native_progress_is_not_residency_or_previous_job():
    metrics = SimpleNamespace(sampled_tokens=27, reasoning_tokens=25, finding_tokens=0,
                              reasoning_closed=False, generator_exit_monotonic=1.0)
    owner = SimpleNamespace(metrics=metrics, resident=True)
    owner.generation_metrics = lambda: (owner.resident, owner.metrics)
    scheduler = InferenceScheduler(lazy_l2=owner)
    profile_id, job_id = uuid4(), uuid4()
    job = SimpleNamespace(profile_id=profile_id, job_id=job_id, status=TaskState.LOADING)
    entry = _Background(job, None, Event(), False)
    scheduler._active = entry
    assert scheduler.background_progress(profile_id, job_id) == {'stage': 'loading', 'sampled_tokens': 0}
    assert scheduler.background_progress(uuid4(), job_id) is None
    assert scheduler.background_progress(profile_id, uuid4()) is None
    job.status = TaskState.RUNNING
    entry.native_metrics_before = metrics
    entry.native_borrowed = True
    assert scheduler.background_progress(profile_id, job_id) == {'stage': 'preparing', 'sampled_tokens': 0}
    owner.metrics = SimpleNamespace(sampled_tokens=0, reasoning_tokens=0, finding_tokens=0,
                                    reasoning_closed=False, generator_exit_monotonic=None)
    assert scheduler.background_activity()['active_execution']['stage'] == 'prefill_or_first_token'
    owner.metrics.sampled_tokens = 30
    owner.metrics.reasoning_tokens = 29
    progress = scheduler.background_activity()['active_execution']
    assert progress['stage'] == 'reasoning' and progress['sampled_tokens'] == 30
    assert 'job_id' not in progress and 'profile_id' not in progress
    owner.metrics.reasoning_closed = True
    owner.metrics.finding_tokens = 3
    assert scheduler.background_progress(profile_id, job_id)['stage'] == 'final_generation'
    owner.metrics.generator_exit_monotonic = 2.0
    assert scheduler.background_progress(profile_id, job_id)['stage'] == 'finalizing'
    owner.resident = False
    assert scheduler.background_progress(profile_id, job_id)['stage'] == 'releasing'
    scheduler._active = None
    assert 'active_execution' not in scheduler.background_activity()
