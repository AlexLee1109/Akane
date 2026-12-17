"""L2 execution contract, task budgets and immutable lifecycle views."""

from dataclasses import asdict, dataclass, replace
from datetime import datetime
from enum import Enum
from hashlib import sha256
from math import isfinite
from typing import Protocol
from uuid import UUID

from ..contracts import (
    DelegationRequest, DelegationResult, DetachedBinding, GenerationInfo, TaskStatus, TaskReceipt,
)
from ..inference.cancellation import CancellationCause, CancellationToken


class BackgroundIntelligence(Protocol):
    def execute(
        self, request: DelegationRequest, *, cancellation: CancellationToken
    ) -> DelegationResult:
        """Return attributed work data for L1 to consider."""
        ...


@dataclass(frozen=True, slots=True)
class BackgroundLimits:
    max_prompt_tokens: int = 2048
    max_output_tokens: int = 128
    max_result_chars: int = 2048
    max_seconds: float = 20.0

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1 for value in (
            self.max_prompt_tokens, self.max_output_tokens, self.max_result_chars,
        )) or not isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError("Background budgets must be finite and positive.")


# Terminal opt-in is separate from the application default.
DEFAULT_AUTODELEGATION = False


@dataclass(frozen=True, slots=True)
class AutoDelegationLimits:
    task_tokens: int = 256
    source_tokens: int = 1024
    source_characters: int = 4096
    output_tokens: int = 128
    prompt_tokens: int = 2048
    result_characters: int = 2048
    seconds: float = 20.0
    wait_seconds: float | None = None
    drain_seconds: float = 5.0
    min_task_tokens: int = 0
    detached_queue_seconds: float | None = None

    def __post_init__(self):
        if type(self.min_task_tokens) is not int or not 0 <= self.min_task_tokens <= self.task_tokens:
            raise ValueError('Invalid automatic task admission floor.')
        if self.detached_queue_seconds is not None and (
            not isfinite(self.detached_queue_seconds) or self.detached_queue_seconds <= 0
        ):
            raise ValueError('Detached task queue time must be finite and positive.')
        if any(type(value) is not int or value<1 for value in (
            self.task_tokens,self.source_tokens,self.source_characters,self.output_tokens,
            self.prompt_tokens,self.result_characters)) or any(
                not isfinite(value) or value <= 0 for value in (self.seconds, self.drain_seconds)
            ) or (self.wait_seconds is not None and (
                not isfinite(self.wait_seconds) or self.wait_seconds < self.seconds
            )):
            raise ValueError('Automatic task bounds must be positive.')

    def worker_limits(self, seconds=None) -> BackgroundLimits:
        return BackgroundLimits(self.prompt_tokens, self.output_tokens, self.result_characters,
                                self.seconds if seconds is None else seconds)


QUALIFIED_FINDING_TOKENS = 256
PRODUCTION_AUTODELEGATION_LIMITS = AutoDelegationLimits(
    task_tokens=1024, output_tokens=192, wait_seconds=24.0, min_task_tokens=40,
)


@dataclass(frozen=True, slots=True)
class AuthorizedTask:
    profile_id: UUID
    session_id: UUID
    session_created_at: datetime
    turn_id: UUID
    revision: int | None
    request: DelegationRequest
    task_tokens: int
    source_tokens: int

    def detached_request(self, runtime_epoch: UUID) -> DelegationRequest:
        request = self.request
        binding = DetachedBinding(runtime_epoch, sha256(request.task.encode()).hexdigest(),
                                  request.reasoning_context.sources)
        return replace(request, delivery_turn_id=None, source_turn_id=request.turn_id, detached=binding)


def production_limits(*, bounded_reasoning, remote_timeout, execution_seconds):
    limits = PRODUCTION_AUTODELEGATION_LIMITS
    if bounded_reasoning:
        limits = replace(limits, output_tokens=QUALIFIED_FINDING_TOKENS)
    if remote_timeout is not None:
        seconds = remote_timeout + 2  # Allow cleanup outside the transport deadline.
        return replace(limits, seconds=seconds, wait_seconds=max(limits.wait_seconds, seconds))
    if execution_seconds is not None:
        return replace(limits, seconds=execution_seconds, wait_seconds=max(limits.wait_seconds, execution_seconds),
                       detached_queue_seconds=limits.wait_seconds)
    return limits


def terminal_budgets(decision_protocol: str) -> tuple[BackgroundLimits, AutoDelegationLimits]:
    """One bounded worker budget shared by all terminal chat startup paths."""
    if decision_protocol == "intent-only":
        limits = AutoDelegationLimits(task_tokens=1024, output_tokens=384, seconds=40.0)
        return limits.worker_limits(), limits
    return BackgroundLimits(), AutoDelegationLimits()


class TaskState(str, Enum):
    RESERVED = "RESERVED"
    PENDING = "PENDING"
    LOADING = "LOADING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


def execution_deadline(cause: CancellationCause | None) -> bool:
    return (cause is not None and cause.deadline_monotonic is not None
            and cause.origin in ('background_lease', 'background_executor'))


@dataclass(frozen=True, slots=True)
class BackgroundJob:
    job_id: UUID
    profile_id: UUID
    request: DelegationRequest
    created_at: datetime
    budget_seconds: float
    cancellation: CancellationToken
    status: TaskState = TaskState.PENDING
    acquired_monotonic: float | None = None
    cancellation_requested_monotonic: float | None = None
    invalidated: bool = False
    delivered_turn_id: UUID | None = None
    status_version: int = 1
    load_aborting: bool = False
    delivery_error: str | None = None

    @property
    def conversation_id(self) -> UUID:
        return self.request.conversation_id

    @property
    def request_id(self) -> UUID:
        return self.request.request_id

    @property
    def receipt_status(self) -> str:
        status = self.status.value.lower()
        if self.invalidated:
            status = 'invalidated'
        elif self.delivered_turn_id is not None:
            status = 'consumed'
        elif self.status in (TaskState.LOADING, TaskState.RUNNING) and (
            self.cancellation_requested_monotonic is not None or self.load_aborting
        ):
            status = 'cancelling'
        elif self.status == TaskState.PENDING:
            status = 'queued'
        return status

    def receipt(self) -> TaskReceipt:
        return TaskReceipt(self.job_id, self.request.turn_id, self.request.detached.runtime_epoch,
                           self.receipt_status, self.status_version)

    @property
    def result_ready(self) -> bool:
        """Publication state only. Pins and delivery authority are checked separately."""
        return self.status == TaskState.COMPLETED and not self.invalidated and self.delivered_turn_id is None

    @property
    def public_status(self) -> str:
        return 'ready' if self.result_ready else self.receipt_status

    @property
    def label(self) -> str:
        return ' '.join(self.request.task.split())[:96]

    def dialogue_status(self, result, *, repeats_request) -> TaskStatus:
        state = self.public_status
        cause = stage = None
        if state == 'failed':
            cause = 'unknown'
            if result and result.local_load_failed:
                cause = 'local worker unavailable'
            elif result and result.execution_timed_out:
                cause = 'execution deadline elapsed'
        elif state == 'cancelled':
            stage = 'while queued' if self.acquired_monotonic is None else 'after worker dispatch began'
        return TaskStatus(state, self.label, stage, self.request.turn_id, cause, repeats_request)

    def manual_data(self):
        return {"job_id": str(self.job_id), "status": self.status.value,
                "source_turn_id": self.request.source_turn_id, "delivered_turn_id": self.delivered_turn_id}

    def public_data(self, result, *, remote, progress):
        data = receipt_data(self.receipt())
        data.update(status=self.public_status, label=self.label)
        if self.delivery_error is not None:
            data['delivery_error'] = self.delivery_error
        generation = result.generation if result is not None else None
        dispatched = self.acquired_monotonic is not None
        # Restoring an archive does not recover its original execution telemetry.
        if self.status == TaskState.COMPLETED and not dispatched:
            dispatched = None
        if result and result.local_load_failed:
            data['failure'] = 'l2_load'
        elif result and result.execution_timed_out:
            data['failure'] = 'execution_timeout'
        elif data['status'] == 'failed':
            data['failure'] = 'execution' if dispatched else 'queue'
        backend = ('remote' if remote else 'local') if dispatched else None
        sampled = generation.sampled_tokens if generation is not None and backend == 'local' else None
        started = sampled > 0 if sampled is not None else None
        if dispatched is False or self.status == TaskState.LOADING or data.get('failure') == 'l2_load':
            started = False
        cause = result.cancellation_cause if result is not None else self.cancellation.cause
        if ((cause and cause.origin == 'native_resource_guard') or (result and not result.local_load_failed
                and (result.error or '').startswith(('L2CapacityError:', 'L2ResourceError:')))):
            data['failure'] = 'l2_resources'
        data['execution'] = {'backend': backend, 'dispatched': dispatched, 'inference_started': started}
        if progress is not None:
            data['execution']['progress'] = progress
            if progress.get('sampled_tokens') is not None:
                data['execution']['inference_started'] = bool(
                    progress['sampled_tokens'] or progress.get('reasoning_tokens') or progress.get('finding_tokens'))
        return data


def receipt_data(receipt):
    return {name: str(value) if isinstance(value, UUID) else value for name, value in asdict(receipt).items()}


@dataclass(frozen=True, slots=True)
class BackgroundResult:
    job_id: UUID
    profile_id: UUID
    conversation_id: UUID
    status: TaskState
    payload: DelegationResult | None
    completed_at: datetime
    error: str | None = None
    generation: GenerationInfo | None = None
    released_monotonic: float | None = None
    cancellation_cause: CancellationCause | None = None

    @property
    def local_load_failed(self) -> bool:
        return (self.error or '').startswith(('L2ResourceError:', 'L2LoadTimeout:'))

    @property
    def execution_timed_out(self) -> bool:
        return self.status == TaskState.FAILED and execution_deadline(self.cancellation_cause)

    def __post_init__(self) -> None:
        if self.status not in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED):
            raise ValueError("Results must have a terminal state.")
        if (self.status == TaskState.COMPLETED) != (self.payload is not None):
            raise ValueError("Only completed work may publish a payload.")
        if (self.status == TaskState.FAILED) != (self.error is not None):
            raise ValueError("Only failed work must carry an error.")
        if self.payload is not None and (
            self.payload.status != "completed" or self.payload.conversation_id != self.conversation_id
        ):
            raise ValueError("Result payload must be completed work from the same conversation.")


def generation_progress(resident, metrics, previous):
    if not resident:
        # The sequential handoff can release the owner before publication.
        return {'stage': 'releasing'}
    if metrics is None or metrics is previous:
        return {'stage': 'preparing', 'sampled_tokens': 0}
    sampled = getattr(metrics, 'sampled_tokens', None)
    reasoning = getattr(metrics, 'reasoning_tokens', None)
    finding = getattr(metrics, 'finding_tokens', None)
    if getattr(metrics, 'generator_exit_monotonic', None) is not None:
        stage = 'finalizing'
    elif not (sampled or reasoning or finding):
        stage = 'prefill_or_first_token'
    elif reasoning is not None:
        stage = 'final_generation' if getattr(metrics, 'reasoning_closed', False) else 'reasoning'
    else:
        stage = 'generating'
    return {'stage': stage, 'sampled_tokens': sampled,
            'reasoning_tokens': reasoning, 'finding_tokens': finding}
