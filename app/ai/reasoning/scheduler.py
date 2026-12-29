"""One cooperative inference gate, foreground leases, and an explicit L2 queue."""

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import isfinite
from threading import Condition, Event, Thread, current_thread, get_ident
from time import monotonic
from uuid import UUID
from weakref import ReferenceType, ref

from ..contracts import matches_request, DelegationRequest, DelegationResult
from ..inference.cancellation import CancellationCause, CancellationSignal, CancellationToken, GenerationCancelled
from .tasks import (
    BackgroundIntelligence, BackgroundJob, BackgroundResult, TaskState, execution_deadline, generation_progress,
)
from ..inference.resources import LazyL2


class QueueFull(RuntimeError):
    """The bounded pending queue has no free slot."""


class JobNotFound(LookupError):
    """No job is available to this profile."""


class JobConflict(ValueError):
    """A stable task identity was reused for different work."""


class SchedulerClosed(RuntimeError):
    """Shutdown has begun; new work is rejected."""


@dataclass(slots=True)
class _Background:
    job: BackgroundJob
    worker: BackgroundIntelligence | None
    signal: Event
    maintenance: bool
    commit_finding: Callable[[DelegationRequest, DelegationResult, CancellationToken], None] | None = None
    withdraw: Callable[[DelegationRequest], None] | None = None
    result: BackgroundResult | None = None
    pin_id: UUID | None = None
    queue_deadline: float | None = None
    expires: float | None = None
    retired_worker: ReferenceType[BackgroundIntelligence] | None = None
    native_borrowed: bool = False
    native_metrics_before: object | None = None
    submitted: float | None = None
    started: float | None = None
    ended: float | None = None
    load_seconds: float | None = None
    residency: str | None = None
    metrics: object | None = None
    failure_stage: str | None = None

    def update(self, **changes):
        """Publish a new immutable job snapshot under the scheduler condition."""
        self.job = replace(self.job, status_version=self.job.status_version + 1, **changes)


@dataclass(slots=True)
class _Foreground:
    profile_id: UUID
    request_id: UUID
    token: CancellationToken
    signal: Event
    thread_id: int


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class InferenceScheduler:
    """Cooperating operations share one resource; this class never loads a model.

    Foreground work executes in its caller's thread. One lazily started thread
    executes explicitly submitted background jobs. A detached completion may
    call its dedicated store publisher before releasing the result.
    """

    def __init__(
        self, *, max_pending_background: int = 4, max_pending_foreground: int = 8,
        max_retained_terminal_jobs: int = 32, prioritize_tasks: bool = False,
        detached_retention_seconds: float = 900.0,
        clock: Callable[[], float] = monotonic, utc_clock: Callable[[], datetime] = _utc_now,
        lazy_l2: LazyL2 | None = None, native_handoff=None,
    ) -> None:
        if any(type(limit) is not int or limit < 1 for limit in (
            max_pending_background, max_pending_foreground, max_retained_terminal_jobs,
        )):
            raise ValueError("Queue bounds must be positive integers.")
        self._background_limit = max_pending_background
        self._foreground_limit = max_pending_foreground
        self._retained_limit = max_retained_terminal_jobs
        if not isfinite(detached_retention_seconds) or detached_retention_seconds <= 0:
            raise ValueError('Detached retention must be finite and positive.')
        self._detached_retention = detached_retention_seconds
        self._prioritize_tasks = prioritize_tasks
        self._clock = clock
        self._utc_clock = utc_clock
        self._condition = Condition()
        self._background: deque[_Background] = deque()
        self._foreground: deque[_Foreground] = deque()
        self._jobs: dict[UUID, _Background] = {}
        self._requests: dict[tuple[UUID, UUID], UUID] = {}
        self._active: _Background | _Foreground | None = None
        self._background_pauses = 0
        self._maintenance_after = 0.0
        self._thread: Thread | None = None
        self._stopping = False
        self._lazy_l2 = lazy_l2
        self.native_handoff = native_handoff
        self.maintenance_handoff = None
        self.history = None
        self._idle_until = None
        self._evicting = False
        self._foreground_reclaim = False

    def _timestamp(self) -> datetime:
        value = self._utc_clock()
        if value.utcoffset() is None:
            raise ValueError("Task timestamps must include a timezone.")
        return value

    def _available(self) -> None:
        if self._stopping:
            raise SchedulerClosed("Inference scheduler is shutting down.")

    def _entry(self, profile_id: UUID, job_id: UUID) -> _Background:
        self._expire_detached()
        entry = self._jobs.get(job_id)
        if entry is None or entry.job.profile_id != profile_id:
            raise JobNotFound("Job is not retained for this profile (unknown or evicted).")
        return entry

    def _remove(self, entry):
        del self._jobs[entry.job.job_id]
        del self._requests[entry.job.profile_id, entry.job.request.request_id]

    def _expire_detached(self):
        now = self._clock()
        for entry in tuple(self._jobs.values()):
            if entry.expires is not None and now >= entry.expires and entry.pin_id is None:
                self._remove(entry)
            elif (entry.job.status == TaskState.PENDING and entry.queue_deadline is not None
                    and now >= entry.queue_deadline):
                self._background.remove(entry)
                self._finish(entry, None, 'Task expired before an L2 slot became available.')

    def _start_worker(self):
        if self._thread is None:
            worker = Thread(target=self._run, name='akane-next-background', daemon=True)
            worker.start()
            self._thread = worker

    def _enqueue(self, entry):
        if entry.maintenance and self.native_handoff is not None and self._lazy_l2 and not self._lazy_l2.ready:
            self._maintenance_after = monotonic() + 1.0
        if self._prioritize_tasks and not entry.maintenance:
            position = next((i for i, queued in enumerate(self._background) if queued.maintenance), len(self._background))
            self._background.insert(position, entry)
            if isinstance(self._active, _Background) and self._active.maintenance:
                self._request_cancel(self._active, 'task_priority')
        else:
            self._background.append(entry)
        self._condition.notify_all()

    def task_status(self, job, *, remote):
        result = progress = None
        if job.status in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED):
            with suppress(JobNotFound):
                result = self.get_result(job.profile_id, job.job_id)
        elif (not remote and job.acquired_monotonic is not None
              and job.status in (TaskState.LOADING, TaskState.RUNNING)):
            progress = self.background_progress(job.profile_id, job.job_id)
        return job.public_data(result, remote=remote, progress=progress)

    def submit_background(
        self, profile_id: UUID, request: DelegationRequest, worker: BackgroundIntelligence, *,
        job_id: UUID | None = None, budget_seconds: float = 30.0,
        cancellation: CancellationToken | None = None, maintenance: bool = False,
        reserve: bool = False,
        commit_finding: Callable[[DelegationRequest, DelegationResult, CancellationToken], None] | None = None,
        withdraw: Callable[[DelegationRequest], None] | None = None,
    ) -> BackgroundJob:
        job_id = request.request_id if job_id is None else job_id
        if not all(isinstance(value, UUID) for value in (
            profile_id, job_id, request.request_id, request.conversation_id, request.turn_id,
        )):
            raise ValueError("Task identifiers must be UUIDs.")
        if not isfinite(budget_seconds) or budget_seconds <= 0:
            raise ValueError("Execution budget must be finite and positive.")
        if not request.task.strip() or not callable(getattr(worker, "execute", None)):
            raise ValueError("A task and an explicit work executor are required.")
        if cancellation is not None and cancellation.turn_id != request.turn_id:
            raise ValueError("Cancellation token belongs to another turn.")
        if request.snapshot is not None and request.snapshot.profile_id not in (None, profile_id):
            raise ValueError("Task snapshot belongs to another profile.")
        if reserve != (request.detached is not None) or reserve and (cancellation is not None or maintenance):
            raise ValueError('Only detached work can reserve a slot, with independent cancellation.')
        if commit_finding is not None and (not reserve or not callable(commit_finding)):
            raise ValueError('A finding publisher requires a detached reservation.')
        with self._condition:
            self._available()
            self._expire_detached()
            if job_id in self._jobs:
                entry = self._entry(profile_id, job_id)
                original_worker = entry.retired_worker() if entry.retired_worker is not None else entry.worker
                if (entry.job.request != request or entry.job.budget_seconds != budget_seconds
                        or original_worker is not worker or entry.maintenance != maintenance):
                    raise JobConflict("Job ID was already submitted with different work.")
                return entry.job
            if (profile_id, request.request_id) in self._requests:
                raise JobConflict("Delegation request already has a different job ID.")
            if maintenance and self.maintenance_handoff and (self._active or self.pending_background_count()):
                raise QueueFull("Maintenance yielded to existing work.")
            if self.pending_background_count() >= self._background_limit:
                raise QueueFull("Background pending queue is full.")
            # Reserve retention capacity before starting work. Never evict an
            # active/pending job or a result pinned for pending/in-flight delivery.
            while len(self._jobs) >= self._retained_limit:
                candidates = [item for item in self._jobs.values()
                              if item.result is not None and item.pin_id is None and item is not self._active]
                if not candidates:
                    raise QueueFull("Result retention is full of active or pinned work.")
                victim = min(candidates, key=lambda item: item.result.completed_at)
                self._remove(victim)
            signal = CancellationSignal('background_scheduler')
            token = CancellationToken(request.turn_id, signal, _parent=cancellation)
            job = BackgroundJob(job_id, profile_id, request, self._timestamp(), budget_seconds, token)
            if reserve:
                job = replace(job, status=TaskState.RESERVED)
            entry = _Background(job, worker, signal, maintenance, commit_finding, withdraw, submitted=self._clock())
            if not token.cancelled:
                self._start_worker()
            self._jobs[job_id] = entry
            self._requests[profile_id, request.request_id] = job_id
            if token.cancelled:
                self._finish(entry, None, None)
            elif not reserve:
                self._enqueue(entry)
            self._condition.notify_all()
            return entry.job

    def publish_reserved(self, profile_id, job_id, *, queue_seconds):
        if not isfinite(queue_seconds) or queue_seconds <= 0:
            raise ValueError('Queue wait must be finite and positive.')
        with self._condition:
            entry = self._entry(profile_id, job_id)
            if entry.job.request.detached is None:
                raise JobConflict('Only detached work can be published from a reservation.')
            if entry.job.status == TaskState.RESERVED:
                entry.update(status=TaskState.PENDING)
                if self._stopping:
                    self._request_cancel(entry, 'shutdown')
                    self._finish(entry, None, None)
                else:
                    entry.queue_deadline = self._clock() + queue_seconds
                    self._enqueue(entry)
            return entry.job

    def discard_reserved(self, profile_id, job_id):
        with self._condition:
            entry = self._jobs.get(job_id)
            if entry is not None and entry.job.profile_id == profile_id and entry.job.status == TaskState.RESERVED:
                self._remove(entry)
                self._condition.notify_all()

    def get_job(self, profile_id: UUID, job_id: UUID) -> BackgroundJob:
        with self._condition:
            return self._entry(profile_id, job_id).job

    def get_result(self, profile_id: UUID, job_id: UUID) -> BackgroundResult | None:
        with self._condition:
            return self._entry(profile_id, job_id).result

    def detached_jobs(self, profile_id, conversation_id, created_at):
        with self._condition:
            self._expire_detached()
            return tuple(entry.job for entry in self._jobs.values()
                         if entry.job.profile_id == profile_id and entry.job.request.conversation_id == conversation_id
                         and entry.job.request.session_created_at == created_at and entry.job.request.detached is not None
                         and entry.job.status != TaskState.RESERVED)

    def ready_delivery(self, profile_id):
        with self._condition:
            self._expire_detached()
            jobs = (entry for entry in self._jobs.values() if entry.job.profile_id == profile_id
                    and entry.job.request.detached is not None and entry.job.result_ready
                    and entry.pin_id is None and entry.job.delivery_error is None)
            first = min(jobs, key=lambda entry: entry.result.completed_at, default=None)
            return first.job if first is not None else None

    def record_delivery_failure(self, profile_id, task_id, message):
        with self._condition:
            entry = self._entry(profile_id, task_id)
            if entry.job.delivered_turn_id is None:
                entry.update(delivery_error=message)
                self._record_terminal(entry)

    def restore_detached(self, request, payload, completed_at, *, budget_seconds, withdraw=None):
        """Register an already validated archived finding without queuing work."""
        if (request.detached is None or payload.status != 'completed' or completed_at.utcoffset() is None
                or not matches_request(request, payload)):
            raise ValueError('Only a completed archived result may restore a detached task.')
        profile_id, task_id = request.snapshot.profile_id, request.request_id
        with self._condition:
            self._available()
            self._expire_detached()
            if task_id in self._jobs or (profile_id, task_id) in self._requests:
                raise JobConflict('An archived task is already registered.')
            if len(self._jobs) >= self._retained_limit:
                return False
            signal = CancellationSignal('background_scheduler')
            token = CancellationToken(request.turn_id, signal)
            job = BackgroundJob(task_id, profile_id, request, completed_at, budget_seconds, token,
                                status=TaskState.COMPLETED)
            result = BackgroundResult(task_id, profile_id, request.conversation_id, TaskState.COMPLETED,
                                      payload, completed_at)
            self._jobs[task_id] = _Background(job, None, signal, False, withdraw=withdraw, result=result,
                                               expires=self._clock() + self._detached_retention)
            self._requests[profile_id, task_id] = task_id
            return True

    def pending_background_count(self) -> int:
        with self._condition:
            self._expire_detached()
            return len(self._background) + sum(entry.job.status == TaskState.RESERVED for entry in self._jobs.values())

    def pin_result(self, profile_id: UUID, job_id: UUID, pin_id: UUID) -> tuple[BackgroundJob, BackgroundResult]:
        with self._condition:
            entry = self._entry(profile_id, job_id)
            if entry.result is None or not entry.job.result_ready:
                raise JobConflict("Result is incomplete, invalidated, or already delivered.")
            if entry.pin_id not in (None, pin_id):
                raise JobConflict("Result is already reserved for another delivery.")
            entry.pin_id = pin_id
            return entry.job, entry.result

    def unpin_result(self, profile_id: UUID, job_id: UUID, pin_id: UUID) -> None:
        with self._condition:
            entry = self._entry(profile_id, job_id)
            if entry.pin_id != pin_id:
                raise JobConflict("Delivery does not own this result pin.")
            entry.pin_id = None

    def consume_result(self, profile_id: UUID, job_id: UUID, *, pin_id: UUID, turn_id: UUID,
                       release_pin: bool = False) -> BackgroundJob:
        with self._condition:
            entry = self._entry(profile_id, job_id)
            if entry.pin_id != pin_id or entry.job.invalidated:
                raise JobConflict("Delivery is not owned or was invalidated.")
            if entry.job.delivered_turn_id not in (None, turn_id):
                raise JobConflict("Result was delivered to another turn.")
            if entry.job.delivered_turn_id is None:
                entry.update(delivered_turn_id=turn_id, delivery_error=None)
            if release_pin:
                entry.pin_id = None
            return entry.job

    def invalidate_result(self, profile_id: UUID, job_id: UUID) -> None:
        """Explicitly withdraw completed findings without rewriting their outcome."""
        with self._condition:
            entry = self._entry(profile_id, job_id)
            if entry.pin_id is not None:
                raise JobConflict("Remove the reserved attachment before invalidating its result.")
            if not entry.job.invalidated:
                if entry.withdraw and entry.job.status == TaskState.COMPLETED:
                    entry.withdraw(entry.job.request)
                entry.update(invalidated=True)

    def wait_result(self, profile_id: UUID, job_id: UUID, *, timeout: float | None = None) -> BackgroundResult:
        with self._condition:
            entry = self._entry(profile_id, job_id)
            if not self._condition.wait_for(lambda: entry.result is not None, timeout):
                raise TimeoutError("Background work has not stopped.")
            return entry.result

    def cancel_background(self, profile_id: UUID, job_id: UUID) -> bool:
        with self._condition:
            entry = self._entry(profile_id, job_id)
            if entry.result is not None:
                return False
            if entry.job.status == TaskState.RESERVED:
                return False
            self._request_cancel(entry, 'background_cancel')
            if entry.job.status == TaskState.PENDING:
                self._background.remove(entry)
                self._finish(entry, None, None)
            self._condition.notify_all()
            return True

    def _request_cancel(self, entry: _Background, origin: str) -> None:
        if entry.job.cancellation_requested_monotonic is None:
            entry.update(cancellation_requested_monotonic=self._clock())
        entry.signal.set(origin)

    def require_background_owner(
        self, profile_id: UUID, request_id: UUID, *, cancellation: CancellationToken,
    ) -> None:
        """A model-backed executor must already be running in its granted slot."""
        with self._condition:
            if (not isinstance(self._active, _Background) or current_thread() is not self._thread
                    or self._active.job.profile_id != profile_id
                    or self._active.job.request.request_id != request_id
                    or self._active.job.cancellation is not cancellation):
                raise RuntimeError("Native background execution requires its scheduler-owned lease.")

    def borrow_background_model(self, model, cancellation):
        """Called by an authorized executor after validating its granted job."""
        if self._lazy_l2 is None:
            return model, cancellation
        with self._condition:
            entry = self._active
            if (not isinstance(entry, _Background) or current_thread() is not self._thread
                    or entry.job.cancellation is not cancellation or model is not self._lazy_l2):
                raise RuntimeError('Lazy L2 access requires its active executor lease.')

        def mark_aborting():
            with self._condition:
                if self._active is entry and entry.job.status == TaskState.LOADING:
                    entry.update(load_aborting=True)
                    self._condition.notify_all()

        entry.residency = 'warm' if self._lazy_l2.ready else 'cold'
        loading = self._clock()
        try:
            model = self._lazy_l2.acquire(cancellation, mark_aborting)
        finally:
            entry.load_seconds = self._clock() - loading if entry.residency == 'cold' else 0
        entry.started = self._clock()
        with self._condition:
            cancellation.raise_if_cancelled()
            # Warm residency can carry metrics from an earlier job. Associate
            # only a newly created metrics object with this execution lease.
            entry.native_metrics_before = getattr(model, 'last_metrics', None)
            entry.native_borrowed = True
            if entry.job.status == TaskState.LOADING:
                entry.update(status=TaskState.RUNNING)
                self._condition.notify_all()
            return model, CancellationToken(cancellation.turn_id, entry.signal, _parent=cancellation,
                _deadline=self._clock() + entry.job.budget_seconds, _clock=self._clock,
                _deadline_origin='background_lease')

    def _native_progress(self, entry):
        """Called under the scheduler condition; no inference or prompt reads."""
        if self._lazy_l2 is None or not isinstance(entry, _Background):
            return None
        if not entry.native_borrowed:
            return {'stage': 'loading' if entry.job.status == TaskState.LOADING else 'acquiring',
                    'sampled_tokens': 0}
        resident, metrics = self._lazy_l2.generation_metrics()
        return generation_progress(resident, metrics, entry.native_metrics_before)

    def background_progress(self, profile_id, job_id):
        with self._condition:
            entry = self._active
            if (isinstance(entry, _Background) and entry.job.profile_id == profile_id
                    and entry.job.job_id == job_id):
                return self._native_progress(entry)
            return None

    def background_activity(self):
        with self._condition:
            entry = self._active
            activity = {'active_jobs': int(isinstance(entry, _Background)),
                        'pending_jobs': self.pending_background_count()}
            progress = self._native_progress(entry)
            if progress is not None:
                # /health is unauthenticated: include counts, never IDs, prompts
                # or private reasoning text.
                activity['active_execution'] = {**progress,
                    'task_state': entry.job.status.value.lower(), 'maintenance': entry.maintenance}
            return activity

    @contextmanager
    def foreground(
        self, profile_id: UUID, request_id: UUID, *, cancellation: CancellationToken,
    ) -> Iterator[CancellationToken]:
        if not isinstance(profile_id, UUID) or not isinstance(request_id, UUID):
            raise ValueError("Foreground identifiers must be UUIDs.")
        signal = CancellationSignal('foreground_scheduler')
        ticket = _Foreground(
            profile_id, request_id,
            CancellationToken(cancellation.turn_id, signal, _parent=cancellation), signal, get_ident(),
        )
        with self._condition:
            self._available()
            ticket.token.raise_if_cancelled()
            tickets = (*self._foreground, *((self._active,) if isinstance(self._active, _Foreground) else ()))
            if any(item.profile_id == profile_id and item.request_id == request_id for item in tickets):
                raise JobConflict("Foreground request already owns or is waiting for inference.")
            if len(self._foreground) >= self._foreground_limit:
                raise QueueFull("Foreground pending queue is full.")
            self._foreground.append(ticket)
            if isinstance(self._active, _Background):
                self._request_cancel(self._active, 'foreground_preemption')
            self._condition.notify_all()
            try:
                self._condition.wait_for(lambda: (
                    self._stopping or ticket.token.cancelled
                    or (self._active is None and not self._evicting and self._foreground[0] is ticket)
                ))
                ticket.token.raise_if_cancelled()
                self._available()
                self._foreground.popleft()
                self._active = ticket
            finally:
                if ticket in self._foreground:
                    self._foreground.remove(ticket)
                    self._condition.notify_all()
        try:
            yield ticket.token
        finally:
            with self._condition:
                if self._active is not ticket:
                    raise RuntimeError("Stale foreground resource owner.")
                self._active = None
                self._condition.notify_all()

    def cancel_foreground(self, profile_id: UUID, request_id: UUID) -> bool:
        """Signal and wake a queued/running request; host calls this on interruption."""
        with self._condition:
            tickets = (*self._foreground, *((self._active,) if isinstance(self._active, _Foreground) else ()))
            for ticket in tickets:
                if ticket.profile_id == profile_id and ticket.request_id == request_id:
                    ticket.signal.set('foreground_cancel')
                    self._condition.notify_all()
                    return True
            return False

    def request_foreground_reclaim(self) -> bool:
        """Ask the native worker to stop and release its model on its own thread."""
        with self._condition:
            if self._lazy_l2 is None:
                return False
            if isinstance(self._active, _Background):
                self._request_cancel(self._active, 'foreground_preemption')
                self._foreground_reclaim = True
            elif self._lazy_l2.ready:
                self._foreground_reclaim = True
            if self._foreground_reclaim:
                self._condition.notify_all()
            return self._foreground_reclaim or self._evicting

    def reclaim_for_foreground(self, cancellation: CancellationToken) -> bool:
        if not self.request_foreground_reclaim():
            return False
        deadline = monotonic() + 2.0
        with self._condition:
            while self._foreground_reclaim or self._evicting:
                cancellation.raise_if_cancelled()
                self._available()
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(min(0.05, remaining))
            return True

    @contextmanager
    def pause_background(self, *, cancellation: CancellationToken, drain_active: bool = True,
                         drain_loading: bool = False) -> Iterator[None]:
        """Give a foreground pass dispatch priority and stop preemptible maintenance."""
        with self._condition:
            self._available()
            cancellation.raise_if_cancelled()
            self._background_pauses += 1
            if (isinstance(self._active, _Background) and self._active.maintenance
                    and not (self.maintenance_handoff and not drain_active
                             and self._active.job.status == TaskState.RUNNING)):
                self._request_cancel(self._active, 'foreground_preemption')
        try:
            with self._condition:
                drain_eviction = drain_active or drain_loading or self.native_handoff is None
                while (drain_eviction and self._evicting) or (isinstance(self._active, _Background)
                        and (drain_active or drain_loading and self._active.job.status == TaskState.LOADING)):
                    self._available()
                    cancellation.raise_if_cancelled()
                    # The other scheduler owns cancellation of this L1 token.
                    self._condition.wait(0.05)
                self._available()
                cancellation.raise_if_cancelled()
            yield
        finally:
            with self._condition:
                self._background_pauses -= 1
                if self.native_handoff is not None:
                    self._maintenance_after = monotonic() + 1.0
                self._condition.notify_all()

    def _record_terminal(self, entry):
        if self.history is None or entry.job.request.detached is None or entry.result is None:
            return
        try:
            row = self.history.record(entry, self._clock())
            entry.result = replace(entry.result, terminal=row)
        except Exception:
            # Telemetry must never roll back an authorized publication or break the queue.
            self.history.writable = False

    def _finish(
        self, entry: _Background, payload: DelegationResult | None, error: str | None,
        observed_cancellation: CancellationCause | None = None,
    ) -> None:
        """Only the owning worker or cancellation of a pending job may finalize."""
        if entry.result is not None or (
            entry.job.status in (TaskState.LOADING, TaskState.RUNNING) and self._active is not entry
        ) or (
            entry.job.status == TaskState.PENDING and not entry.job.cancellation.cancelled and error is None
        ):
            raise RuntimeError("Duplicate or stale background completion.")
        generation = payload.generation if payload is not None else None
        matches_job = payload is not None and matches_request(entry.job.request, payload)
        worker_cause = payload.cancellation_cause if matches_job else None
        cause = worker_cause or observed_cancellation
        # A cancellation request may arrive during handoff after the worker observed its deadline.
        timed_out = matches_job and payload.status == "failed" and execution_deadline(worker_cause)
        if not timed_out and (entry.job.cancellation.cancelled or (payload is not None and payload.status == "cancelled")):
            status, payload, error = TaskState.CANCELLED, None, None
            entry.signal.set()
            cause = cause or entry.job.cancellation.cause
        elif error is not None:
            status, payload = TaskState.FAILED, None
        elif payload is None:
            raise RuntimeError("Uncancelled work returned no result.")
        elif not matches_job:
            status, payload, error = TaskState.FAILED, None, "Work returned stale or mismatched delegation IDs."
        elif payload.status == "failed":
            status, error, payload = TaskState.FAILED, payload.error, None
        else:
            # The scheduler condition linearizes cancellation against durable
            # finding publication. Ready is observable only after the write.
            try:
                if entry.commit_finding is not None and not entry.job.invalidated:
                    entry.commit_finding(entry.job.request, payload, entry.job.cancellation)
            except GenerationCancelled as interruption:
                status, payload = TaskState.CANCELLED, None
                entry.signal.set()
                cause = interruption.cause or entry.job.cancellation.cause
            except Exception as failure:
                status, payload, error = TaskState.FAILED, None, f'Finding archive failed: {failure}'
            else:
                status = TaskState.COMPLETED
        entry.commit_finding = None
        entry.update(status=status)
        entry.result = BackgroundResult(
            entry.job.job_id, entry.job.profile_id, entry.job.request.conversation_id,
            status, payload, self._timestamp(), error, generation, cancellation_cause=cause,
        )
        self._record_terminal(entry)
        entry.metrics = entry.native_metrics_before = None
        # Results outlive execution. Keep the original identity for replay
        # without retaining a compaction executor's capture and prepared prompt.
        try:
            entry.retired_worker = ref(entry.worker)
        except TypeError:
            pass  # Some slotted executors need a strong reference for replay.
        else:
            entry.worker = None
        if entry.job.request.detached is not None:
            entry.expires = self._clock() + self._detached_retention
        self._condition.notify_all()

    def _run(self) -> None:
        try:
            self._serve_background()
        finally:
            if self._lazy_l2 is not None:
                try:
                    self._lazy_l2.unload('shutdown')
                except Exception:
                    pass  # The awaiting shutdown caller checks for an unreleased owner.

    def _wait_for_dispatch(self):
        """Wait under the condition for work or a lazy-owner idle action."""
        if self._lazy_l2 is None:
            self._condition.wait_for(lambda: self._stopping or (
                self._background and self._active is None and not self._foreground and not self._background_pauses
            ))
            self._expire_detached()
            return None
        while not self._stopping:
            if self._foreground_reclaim and self._active is None:
                self._foreground_reclaim = False
                if self._lazy_l2.ready:
                    self._evicting = True
                    return 'foreground_preemption'
                self._condition.notify_all()
            pending = self.pending_background_count()
            available = self._active is None and not self._foreground and not self._background_pauses
            timeout = None
            if self._background and available:
                self._idle_until = None
                quiet = self._maintenance_after - monotonic()
                if not (self._background[0].maintenance and not self._lazy_l2.ready and quiet > 0):
                    return None
                # Keep the real queue entry and immutable capture. New user work wakes
                # this wait and takes priority. Never mark deferred history processed.
                timeout = quiet
            if pending or self._active is not None or not self._lazy_l2.ready:
                self._idle_until = None
            else:
                now = self._clock()
                if self._idle_until is None:
                    self._idle_until = now + self._lazy_l2.idle_seconds
                remaining = self._idle_until - now
                if remaining <= 0 and available:
                    self._evicting = True
                    return 'idle'
                if remaining > 0:
                    timeout = min(remaining, 60)
            # Wake for queued expiry even when a foreground pause prevents dispatch.
            deadlines = [entry.queue_deadline for entry in self._background if entry.queue_deadline is not None]
            if deadlines:
                until_expiry = max(0, min(deadlines) - self._clock())
                timeout = until_expiry if timeout is None else min(timeout, until_expiry)
            if self._lazy_l2.idle_health_check is not None and self._active is None and self._lazy_l2.ready:
                if timeout is None or timeout > 1:
                    if not self._condition.wait(1):
                        return 'check_pressure'
                    continue
            self._condition.wait(timeout)
        return None

    def _serve_background(self) -> None:
        while True:
            with self._condition:
                evict = self._wait_for_dispatch()
                if self._stopping:
                    return
                if not evict:
                    if not self._background:
                        continue
                    entry = self._background.popleft()
                    if entry.job.cancellation.cancelled:
                        self._finish(entry, None, None)
                        del entry
                        continue
                    now = self._clock()
                    token = CancellationToken(entry.job.request.turn_id, entry.signal, _parent=entry.job.cancellation,
                        _deadline=now + entry.job.budget_seconds if self._lazy_l2 is None else None, _clock=self._clock,
                        _deadline_origin='background_lease')
                    status = (TaskState.LOADING if self._lazy_l2 is not None and not self._lazy_l2.ready
                              else TaskState.RUNNING)
                    entry.update(cancellation=token, status=status, acquired_monotonic=now)
                    self._active = entry
            if evict == 'check_pressure':
                if self._lazy_l2.idle_health_check():
                    continue
                with self._condition:
                    self._evicting = True
                evict = 'resource_pressure'
            if evict:
                try:
                    self._lazy_l2.unload(evict)
                except Exception:
                    pass  # The owner exposes the failure and refuses reuse.
                finally:
                    with self._condition:
                        self._evicting = False
                        self._idle_until = None
                        self._condition.notify_all()
                continue
            payload, error, observed_cancellation = None, None, None
            try:
                token.raise_if_cancelled()
                if entry.worker is None:
                    raise RuntimeError('Running work has no executor.')
                handoff = self.maintenance_handoff if entry.maintenance and self.maintenance_handoff else self.native_handoff
                with handoff(token) if handoff is not None else nullcontext():
                    if not self._lazy_l2:
                        entry.started = self._clock()
                    try:
                        payload = entry.worker.execute(entry.job.request, cancellation=token)
                    except Exception:
                        entry.failure_stage = 'stale_task' if entry.job.request.detached else 'worker_failed'
                        raise
                    else:
                        executor = getattr(entry.worker, 'executor', entry.worker)
                        entry.metrics = getattr(executor, 'terminal_metrics', None)
                        entry.failure_stage = getattr(executor, 'failure_stage', None)
                        del executor
                    finally:
                        entry.ended = self._clock()
                if not isinstance(payload, DelegationResult) or payload.status not in ("completed", "failed", "cancelled"):
                    payload, error = None, "Executor returned an invalid DelegationResult."
            except GenerationCancelled as interruption:
                observed_cancellation = interruption.cause
                entry.signal.set()
            except BaseException as exception:
                error = f"{type(exception).__name__}: {exception}"
            finally:
                with self._condition:
                    try:
                        self._finish(entry, payload, error, observed_cancellation)
                    finally:
                        self._active = None
                        if entry.result is not None:
                            entry.result = replace(entry.result, released_monotonic=self._clock())
                        # The worker may sleep indefinitely after the retention table evicts this job.
                        del entry, payload, token
                        self._condition.notify_all()

    def request_shutdown(self) -> None:
        """Close admission and signal queued and active operations without joining."""
        with self._condition:
            if self._stopping:
                return
            self._stopping = True
            while self._background:
                entry = self._background.popleft()
                self._request_cancel(entry, 'shutdown')
                self._finish(entry, None, None)
            for ticket in self._foreground:
                ticket.signal.set('shutdown')
            if self._active is not None:
                if isinstance(self._active, _Background):
                    self._request_cancel(self._active, 'shutdown')
                else:
                    self._active.signal.set('shutdown')
            self._condition.notify_all()

    def shutdown(self, *, wait: bool = True, timeout: float | None = None) -> None:
        with self._condition:
            if wait and (current_thread() is self._thread or (
                isinstance(self._active, _Foreground) and self._active.thread_id == get_ident()
            )):
                raise RuntimeError("Release your inference lease or use shutdown(wait=False).")
            self.request_shutdown()
            deadline = monotonic() + timeout if timeout is not None else None
            if wait and not self._condition.wait_for(lambda: self._active is None, timeout):
                raise TimeoutError("Work has not reached a safe cancellation checkpoint.")
        if wait and self._thread is not None:
            self._thread.join(None if deadline is None else max(0, deadline - monotonic()))
            if self._thread.is_alive():
                raise TimeoutError("Background worker has not stopped.")
            if self._lazy_l2 is not None and self._lazy_l2.snapshot()['loaded']:
                raise RuntimeError('Qwen L2 shutdown left an unreleased model.')
