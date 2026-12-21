"""Run bounded L2 work and check detached results at the publication boundary."""

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from threading import Event
from time import monotonic
from uuid import UUID

from ..inference.resources import LazyL2
from ..contracts import (ContextRecord, DelegationRequest, DelegationResult, GenerationInfo,
                         ReasoningContext, required_finding_sources)
from ..memory.storage import JSONContinuityStore
from ..memory.findings import archive_finding, committed_origin
from ..inference.cancellation import CancellationToken, GenerationCancelled
from ..inference.model import ContextBudgetExceeded, DialogueModel, PreparedPrompt
from . import findings
from .scheduler import InferenceScheduler
from .tasks import BackgroundIntelligence, BackgroundLimits, TaskState, execution_deadline


@dataclass(frozen=True, slots=True)
class DetachedExecutor:
    store: JSONContinuityStore
    executor: BackgroundIntelligence
    max_result_characters: int

    def commit_finding(self, request, result, cancellation):
        finding = findings.validated_finding(request, result, self.max_result_characters)
        archive_finding(self.store, request, finding, cancellation)

    def execute(self, request, *, cancellation):
        cancellation.raise_if_cancelled()
        committed_origin(self.store, request)
        result = self.executor.execute(request, cancellation=cancellation)
        if result.status == 'completed':
            cancellation.raise_if_cancelled()
            findings.validated_finding(request, result, self.max_result_characters)
            committed_origin(self.store, request)
        return result


class NativeBackgroundExecutor:
    """Call only through the shared scheduler. This class never loads/closes a model.

    last_output is bounded diagnostic text, labelled by last_status; only the
    returned completed findings are eligible for later explicit L1 consideration.
    """

    def __init__(
        self, profile_id: UUID, model: DialogueModel | LazyL2, scheduler: InferenceScheduler, *,
        limits: BackgroundLimits = BackgroundLimits(),
        automatic_limits: BackgroundLimits | None = None,
        deliberate: bool = False,
        bounded_reasoning: bool = False,
        validate_context: Callable[[DelegationRequest, CancellationToken], ReasoningContext] | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if not isinstance(profile_id, UUID):
            raise ValueError("An explicit profile UUID is required.")
        self.profile_id = profile_id
        self._model = model
        self._scheduler = scheduler
        self.limits = limits
        self.automatic_limits = automatic_limits
        self.deliberate = deliberate
        self.bounded_reasoning = deliberate and bounded_reasoning
        self._validate_context = validate_context
        self._clock = clock
        self.last_prompt: PreparedPrompt | None = None
        self.last_output = ""
        self.last_status = TaskState.PENDING
        self.last_cancellation = None

    def execute(
        self, request: DelegationRequest, *, cancellation: CancellationToken,
    ) -> DelegationResult:
        self.last_prompt = None
        self.last_output = ""
        self.last_status = TaskState.RUNNING
        self.last_cancellation = None
        self.failure_stage = 'stale_task'
        self.terminal_metrics = None
        started = self._clock()
        automatic = self.automatic_limits if request.automatic else None
        limits = automatic or self.limits
        model = self._model
        lazy = isinstance(model, LazyL2)
        token = cancellation if lazy else CancellationToken(
            request.turn_id, Event(), _parent=cancellation,
            _deadline=started + limits.max_seconds, _clock=self._clock, _deadline_origin='background_executor',
        )
        try:
            self._scheduler.require_background_owner(self.profile_id, request.request_id, cancellation=cancellation)
            if request.detached is not None and automatic is None:
                raise ValueError('Detached work requires structured automatic execution limits.')
            if cancellation.turn_id != request.turn_id:
                raise ValueError("Cancellation token belongs to another turn.")
            if not all(isinstance(value, UUID) for value in (request.request_id, request.conversation_id, request.turn_id)):
                raise ValueError("Task identifiers must be UUIDs.")
            if not request.task.strip() or request.owner != "l1":
                raise ValueError("An explicit nonempty delegated task is required.")
            if request.snapshot is not None and (
                request.snapshot.profile_id not in (None, self.profile_id)
                or request.snapshot.conversation_id != request.conversation_id
            ):
                raise ValueError("Task context belongs to another profile or conversation.")
            token.raise_if_cancelled()
            if automatic:
                findings._require_current_user_source(request)
            context = request.reasoning_context
            expected_context = request.detached.context_sources if request.detached is not None else ()
            if expected_context != context.sources:
                raise ValueError('The exact authorized supplemental context is unavailable for execution.')
            if lazy:
                self.failure_stage = 'construction_failed'
                model, lease = self._scheduler.borrow_background_model(model, cancellation)
                started = self._clock()
                token = CancellationToken(request.turn_id, Event(), _parent=lease,
                                          _deadline=started + limits.max_seconds, _clock=self._clock,
                                          _deadline_origin='background_executor')
            self.failure_stage = 'stale_task'
            if self._validate_context is not None and request.detached is not None:
                context = self._validate_context(request, token)
            self.failure_stage = 'native_exception'
            if automatic:
                prompt, context = findings._fit_automatic_finding(
                    model, request, limits, context, deliberate=self.deliberate,
                    bounded_reasoning=self.bounded_reasoning, cancellation=token,
                )
            else:
                prompt = findings._prepare_work(model, request.task, request.source_context, limits)
            self.last_prompt = prompt
            token.raise_if_cancelled()
            if (len(prompt.tokens) > limits.max_prompt_tokens
                    or len(prompt.tokens) + prompt.reasoning_tokens + prompt.max_tokens > model.context_size):
                raise ContextBudgetExceeded("Task prompt exceeds its exact token allowance.")
            wire_limit = limits.max_result_chars * 12 + 64 if automatic else limits.max_result_chars
            with closing(model.stream(prompt, cancellation=token)) as output:
                for text in output:
                    token.raise_if_cancelled()
                    remaining = wire_limit - len(self.last_output)
                    self.last_output += text[:remaining]
                    if len(text) > remaining:
                        raise ValueError("Background result exceeded its character limit; diagnostic is incomplete.")
                    if "<think>" in self.last_output or "</think>" in self.last_output:
                        raise ValueError("Unexpected reasoning-channel marker; result was not published.")
            token.raise_if_cancelled()
            metrics = getattr(model, "last_metrics", None)
            if metrics is not None and metrics.finish_reason == "length":
                self.failure_stage = 'finding_exhausted'
                raise ValueError("Output token limit reached; diagnostic result is incomplete.")
            if metrics is not None and metrics.finish_reason in ('reasoning_limit', 'reasoning_timeout', 'reasoning_incomplete'):
                self.failure_stage = 'reasoning_incomplete'
                raise ValueError(f'Qwen stopped before completing private reasoning ({metrics.finish_reason}).')
            if automatic and metrics is not None and metrics.finish_reason != 'stop':
                self.failure_stage = 'missing_end_turn'
                raise ValueError('Automatic findings require a normal generation stop.')
            self.failure_stage = 'malformed_finding'
            if not self.last_output.strip():
                raise ValueError("The model returned an empty task result.")
            finding = findings._finding_text(self.last_output, limits.max_result_chars) if automatic else self.last_output
            if automatic:
                token.raise_if_cancelled()
            sources = (*required_finding_sources(request), *context.sources)
            self.failure_stage = None
            self.last_status = TaskState.COMPLETED
            return DelegationResult(
                request.request_id, request.conversation_id, request.turn_id, "completed",
                (ContextRecord(finding, sources),), generation=self._generation(started, model),
            )
        except GenerationCancelled as error:
            self.last_cancellation = error.cause
            timed_out = request.detached is not None and execution_deadline(error.cause)
            self.last_status = TaskState.FAILED if timed_out else TaskState.CANCELLED
            return DelegationResult(
                request.request_id, request.conversation_id, request.turn_id, "failed" if timed_out else "cancelled",
                error="The local reasoning execution deadline elapsed." if timed_out else None,
                generation=self._generation(started, model),
                cancellation_cause=error.cause,
            )
        except Exception as error:
            if isinstance(error, ContextBudgetExceeded):
                self.failure_stage = 'context_exhausted'
            elif str(error) == 'Qwen final finding did not finish with its verified end-of-turn token.':
                self.failure_stage = 'missing_end_turn'
            self.last_status = TaskState.FAILED
            return DelegationResult(
                request.request_id, request.conversation_id, request.turn_id, "failed",
                error=f"{type(error).__name__}: {error}", generation=self._generation(started, model),
            )

    def _generation(self, started: float, model) -> GenerationInfo:
        metrics = getattr(model, "last_metrics", None) if self.last_prompt is not None else None
        # A preparation failure must never reuse the preceding generation's metrics.
        if metrics is not None and (metrics.started_monotonic is None or metrics.started_monotonic < started):
            metrics = None
        self.terminal_metrics = metrics
        first_token = (
            metrics.started_monotonic + metrics.first_token_seconds
            if metrics is not None and metrics.first_token_seconds is not None else None
        )
        return GenerationInfo(
            len(self.last_prompt.tokens) if self.last_prompt else 0,
            metrics.sampled_tokens if metrics is not None else None,
            getattr(metrics, 'finding_tokens', None), started, self._clock(), first_token,
            metrics.last_checkpoint_monotonic if metrics is not None else None,
            metrics.generator_exit_monotonic if metrics is not None else None,
            metrics.finish_reason if metrics is not None else None,
        )
