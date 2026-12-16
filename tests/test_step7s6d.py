"""Separate executor completion, native release and observable publication."""

from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Event
from uuid import uuid4

import pytest

from app.ai.contracts import (ContextRecord, ContextSnapshot, DelegationRequest, DelegationResult,
                              required_finding_sources)
from app.ai.provenance import SourceAttribution
from app.ai.reasoning.findings import validated_finding
from app.ai.reasoning.scheduler import InferenceScheduler
from app.ai.reasoning.tasks import AuthorizedTask, TaskState


@pytest.mark.parametrize('cancel', [False, True])
def test_completed_worker_is_unpublished_until_handoff_and_archive(cancel):
    profile, session, turn, epoch = (uuid4() for _ in range(4))
    now = datetime.now(timezone.utc)
    source = ContextRecord('test task', (SourceAttribution('user', f'{turn}:user'),))
    request = DelegationRequest(turn, session, turn, source.text, ContextSnapshot(session, profile_id=profile),
                                source_context=(source,), session_created_at=now)
    request = AuthorizedTask(profile, session, now, turn, 0, request, 2, 2).detached_request(epoch)
    generated, release = Event(), Event()
    events = []

    class Worker:
        def execute(self, task, *, cancellation):
            assert task == request
            events.append('generated')
            finding = ContextRecord('answer', required_finding_sources(task))
            return DelegationResult(turn, session, turn, 'completed', (finding,))

    @contextmanager
    def handoff(token):
        yield
        generated.set()
        assert release.wait(5)
        events.append('restoration attempted')

    def archive(task, payload, cancellation):
        assert validated_finding(task, payload, 100).text == 'answer'
        assert scheduler.get_result(profile, turn) is None
        assert not scheduler.get_job(profile, turn).result_ready
        events.append('archived')

    scheduler = InferenceScheduler(native_handoff=handoff)
    try:
        reserved = scheduler.submit_background(profile, request, Worker(), reserve=True, commit_finding=archive)
        assert reserved.status == TaskState.RESERVED and not scheduler.cancel_background(profile, turn)
        assert not events
        queued = scheduler.publish_reserved(profile, turn, queue_seconds=5)
        assert generated.wait(5)
        active = scheduler.get_job(profile, turn)
        assert active.public_status == 'running' and scheduler.get_result(profile, turn) is None
        if cancel:
            assert scheduler.cancel_background(profile, turn)
            assert scheduler.get_job(profile, turn).public_status == 'cancelling'
        release.set()
        result = scheduler.wait_result(profile, turn, timeout=5)
        job = scheduler.get_job(profile, turn)
        assert reserved.status_version < queued.status_version < active.status_version < job.status_version
        assert events == ['generated', 'restoration attempted'] + ([] if cancel else ['archived'])
        assert result.status == (TaskState.CANCELLED if cancel else TaskState.COMPLETED)
        assert (result.payload is None) == cancel
        assert job.receipt().runtime_epoch == epoch and job.receipt().status == ('cancelled' if cancel else 'completed')
        view = job.public_data(result, remote=False, progress=None)
        assert view['status_version'] == job.status_version
        assert view['status'] == job.dialogue_status(result, repeats_request=False).state == (
            'cancelled' if cancel else 'ready')
    finally:
        release.set()
        scheduler.shutdown(timeout=5)
