"""Explicit, process-local L1/L2 handoff; L3 alone persists exchanges.

The terminal calls this coordinator serially. The scheduler alone owns concurrent
inference; no host command parses the meaning of conversational text.
"""

from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from time import monotonic
from uuid import UUID, uuid4

from .memory.compaction import CONTEXT_REJECTED
from .memory.maintenance import AutomaticContextManager
from .memory.context import AutomaticContextPolicy, ContextAssembler, ContextAssembly, ContextSelectionStatus
from .reasoning.tasks import (
    AuthorizedTask, AutoDelegationLimits, BackgroundIntelligence, BackgroundJob, BackgroundResult, TaskState,
)
from .inference.resources import LazyL2
from .reasoning.scheduler import InferenceScheduler, JobConflict, JobNotFound, QueueFull, SchedulerClosed
from .contracts import (
    matches_request,
    AttachedResult, ContextRecord, ContextSnapshot, ConversationContext, ConversationSession, DelegationRequest,
    DeliveryClaim, HistoryEntry, InteractionRequest, MemoryOperation, ReasoningContext, ReasoningMemory,
    TaskReference, InteractionEvent, ReplyCancelled, ReplyCompleted, ReplyFailed, ReplyTextDelta, TaskReceipt,
    SourceAttribution,
)
from .memory.files import ContinuityConflict, SessionNotFound
from .memory.storage import ContinuityStore, JSONContinuityStore
from .memory.memory import credential_bearing
from .memory.retrieval import RecallFocus, related_exchanges
from .memory.findings import earlier_task_source, committed_origin, delivery_uri, recover_findings, withdraw_finding
from .inference.cancellation import CancellationToken, GenerationCancelled, TurnCancellationOwner
from .inference.model import ChatMessage, DialogueModel
from .reasoning.findings import validated_finding
from .reasoning.reasoning import DetachedExecutor
from .conversation.dialogue import InteractionModel


class CommitPending(RuntimeError):
    """Retry the exact accepted exchange, without generating again."""

    def __init__(self, message: str, *, generation_id: UUID | None = None):
        super().__init__(message)
        self.generation_id = generation_id


class InferenceDraining(RuntimeError):
    """Timed-out inference still owns the shared model."""


class _DelegationBudgetExceeded(ValueError):
    pass


@dataclass(slots=True)
class _Selection:
    job_id: UUID
    pin_id: UUID
    armed: bool = True


@dataclass(frozen=True, slots=True)
class _Exchange:
    user: HistoryEntry
    reply: HistoryEntry
    revision: int | None
    attachment: _Selection | None
    automatic: bool = False
    delivery: DeliveryClaim | None = None


@dataclass(frozen=True, slots=True)
class _Admission:
    request: DelegationRequest
    user: HistoryEntry
    reply: HistoryEntry


@dataclass(frozen=True, slots=True)
class _Acknowledgment:
    job: BackgroundJob
    chunks: tuple[ReplyTextDelta, ...]


class ConversationHost:
    def __init__(
        self, profile_id: UUID, conversation_id: UUID, interaction: InteractionModel,
        scheduler: InferenceScheduler, executor: BackgroundIntelligence, *,
        store: ContinuityStore | None = None, max_result_characters: int = 2048,
        max_selected_memories: int = 4, automatic_context: AutomaticContextPolicy | None = None,
        automatic_delegation: bool = False, delegation_limits: AutoDelegationLimits = AutoDelegationLimits(),
        background_scheduler: InferenceScheduler | None = None,
        maintenance_model: DialogueModel | LazyL2 | None = None,
        maintenance_scheduler: InferenceScheduler | None = None,
        asynchronous_delegation: bool = False, overlap_safe: bool = False, foreground_guard=None,
    ) -> None:
        if store is not None and store.profile_id != profile_id:
            raise ValueError("Store belongs to another profile.")
        if max_result_characters < 1:
            raise ValueError("Result character allowance must be positive.")
        self.profile_id = profile_id
        self.interaction = interaction
        self.scheduler = scheduler
        self.background_scheduler = scheduler if background_scheduler is None else background_scheduler
        self.executor = executor
        self.store = store
        self.session = store.get_session(conversation_id) if store else ConversationSession(
            conversation_id, profile_id, datetime.now(timezone.utc),
        )
        if type(max_selected_memories) is not int or max_selected_memories < 1:
            raise ValueError("Selected memory bound must be a positive integer.")
        self._max_memories = max_selected_memories
        self._context_assembler: ContextAssembler | None = None
        self._use_summary = False
        self._memory_ids: tuple[UUID, ...] = ()
        self._memory_focus: RecallFocus | None = None
        self.last_context_assembly: ContextAssembly | None = None
        self._automatic_policy = automatic_context
        if automatic_context is not None and not isinstance(store, JSONContinuityStore):
            raise ValueError("Automatic context requires JSON persistence.")
        maintenance_owner = self.background_scheduler if maintenance_scheduler is None else maintenance_scheduler
        if automatic_context is not None and maintenance_owner is not scheduler and maintenance_model is None:
            raise ValueError("Independent maintenance requires a model for the background scheduler.")
        self.automatic = (AutomaticContextManager(
            store, interaction._model if maintenance_model is None else maintenance_model,
            maintenance_owner, automatic_context,
            # Native chat must remain available even on sequential local
            # hardware. Resolve the vocabulary again after a residency change.
            count_literal=(self._count_literal if interaction.permanent else None))
                          if automatic_context is not None else None)
        self._summary_override = None
        self._excluded_memory_ids = ()
        self._removed_memory_ids = set()
        self._characters = max_result_characters
        self._selection: _Selection | None = None
        self._pending: _Exchange | None = None
        self._busy = False
        self.last_request: InteractionRequest | None = None
        self.last_foreground_wait_seconds: float | None = None
        if type(automatic_delegation) is not bool:
            raise ValueError('Automatic delegation enablement must be Boolean.')
        self._delegate_enabled = automatic_delegation
        self._delegate_limits = delegation_limits
        if asynchronous_delegation and (self.background_scheduler is scheduler or not isinstance(store, JSONContinuityStore)
                                        or not interaction._intent_only):
            raise ValueError('Asynchronous delegation requires independent schedulers, JSON storage and intent-only routing.')
        self._async = asynchronous_delegation
        self._overlap_safe = asynchronous_delegation and overlap_safe
        self._foreground_guard = foreground_guard
        self.runtime_epoch = uuid4()
        self._recovered_sessions = {}
        self._uncertain_admission: _Admission | None = None
        self.accepted_turn: UUID | None = None
        self._detached_executor = (DetachedExecutor(store, executor, delegation_limits.result_characters)
                                   if asynchronous_delegation else None)
        self._auto_pin = None
        self._auto_job_id = None
        self._draining_job_id = None
        self._authorized_task = None
        self._delegation_audit = {'enabled':automatic_delegation, 'state':'idle', 'passes':[]}
        if self.automatic is not None:
            self.automatic.activate(self.session)


    def _idle(self) -> None:
        if self._busy:
            raise RuntimeError("A conversation turn is active.")
        if self._pending is not None or self._uncertain_admission is not None:
            raise CommitPending("Exchange commit is pending; use :retry commit before continuing.")

    def _current(self) -> ConversationSession:
        if self.store is None:
            return self.session
        current = self.store.get_session(self.session.conversation_id)
        if current.created_at != self.session.created_at:
            raise JobConflict("Session was deleted and replaced.")
        return current

    def _snapshot(self, token: CancellationToken):
        self._current()
        return self.store.snapshot(
            self.session.conversation_id, max_recent_turns=self.interaction.recent.max_turns,
            cancellation=token,
        ) if self.store else None

    def _assembler(self) -> ContextAssembler:
        if not isinstance(self.store, JSONContinuityStore):
            raise ValueError("Explicit L3 context selection requires JSON persistence.")
        if self._context_assembler is None:
            self._context_assembler = ContextAssembler(self.store, max_memories=self._automatic_policy.max_memories
                                                        if self._automatic_policy else self._max_memories)
        return self._context_assembler

    def _selected_context(self, token: CancellationToken, *, use_summary: bool,
                          memory_ids: tuple[UUID, ...]) -> ContextAssembly:
        self._current()
        return self._assembler().assemble(
            self.session, use_summary=use_summary, memory_ids=memory_ids,
            max_recent_turns=self.interaction.recent.max_turns, cancellation=token,
        )

    def select_summary(self, enabled: bool = True) -> None:
        self._idle()
        if type(enabled) is not bool:
            raise ValueError("Summary selection must be explicitly enabled or disabled.")
        if enabled:
            self._selected_context(TurnCancellationOwner().begin(uuid4()),
                                   use_summary=True, memory_ids=self._memory_ids)
        self._summary_override = enabled
        self._use_summary = enabled
        self.last_context_assembly = None

    def select_memories(self, memory_ids: tuple[UUID, ...]) -> None:
        self._idle()
        identifiers = self._assembler().memory_ids(memory_ids)
        self._selected_context(TurnCancellationOwner().begin(uuid4()),
                               use_summary=self._use_summary, memory_ids=identifiers)
        self._memory_ids = identifiers
        self._removed_memory_ids.difference_update(identifiers)
        self.last_context_assembly = None

    def remove_memory(self, memory_id: UUID) -> None:
        self._idle()
        if not isinstance(memory_id, UUID):
            raise ValueError("Memory identifiers must be UUIDs.")
        self._memory_ids = tuple(value for value in self._memory_ids if value != memory_id)
        self._removed_memory_ids.add(memory_id)
        self.last_context_assembly = None

    def context_status(self) -> ContextSelectionStatus:
        return ContextSelectionStatus(
            self.profile_id, self.session.conversation_id, self._use_summary, self._memory_ids,
            self.last_context_assembly.summary_state if self.last_context_assembly else None,
            self.interaction.last_context_budget if self.last_context_assembly else None,
        )

    def submit(self, task: str, *, source_context: tuple[ContextRecord, ...] = (), source_turn_id=None) -> BackgroundJob:
        self._idle()
        self.require_inference_ready()
        token = TurnCancellationOwner().begin(uuid4())
        snapshot = self._snapshot(token)
        if source_turn_id is not None:
            source = next((entry for entry in self.store.transcript(self.session.conversation_id)
                           if entry.turn_id == source_turn_id and entry.role == 'user'), None)
            if source is None:
                raise KeyError('Original user source was not found.')
            source_context = (ContextRecord(source.text, (source.source,)),)
        recent = self.interaction.recent.context(self.session.conversation_id, snapshot)
        source = next((entry.turn_id for entry in reversed(recent) if entry.role == "user"), None)
        request = DelegationRequest(
            uuid4(), self.session.conversation_id, source or token.turn_id, task,
            snapshot, source_context=source_context, session_created_at=self.session.created_at,
            source_turn_id=source,
        )
        return self.background_scheduler.submit_background(self.profile_id, request, self.executor)

    def status(self, job_id: UUID, *, manual_session=None) -> BackgroundJob:
        job = self.background_scheduler.get_job(self.profile_id, job_id)
        if manual_session is not None and (
                manual_session.profile_id != self.profile_id or job.request.snapshot is None or job.request.automatic
                or job.request.conversation_id != manual_session.conversation_id
                or job.request.session_created_at != manual_session.created_at):
            raise JobNotFound("No matching manual job in this session.")
        return job

    def show(self, job_id: UUID) -> BackgroundResult:
        result = self.background_scheduler.get_result(self.profile_id, job_id)
        if result is None:
            raise JobConflict("Job has not completed.")
        return result

    def cancel(self, job_id: UUID) -> None:
        self._idle()
        if self._selection is not None and self._selection.job_id == job_id:
            self.unattach()
        if not self.background_scheduler.cancel_background(self.profile_id, job_id):
            self.background_scheduler.invalidate_result(self.profile_id, job_id)

    def _validate(self, job: BackgroundJob, result: BackgroundResult) -> None:
        current = self._current()
        request, payload = job.request, result.payload
        if request.detached is not None:
            raise JobConflict('Detached work has no attachment target in this phase.')
        if request.delivery_turn_id is not None and (
                not self._busy or self.last_request is None
                or request.delivery_turn_id != self.last_request.turn_id
                or request.snapshot is not None and request.snapshot.revision != current.revision):
            raise JobConflict('Automatic result is stale or not bound to this active user turn.')
        if (job.profile_id != self.profile_id or result.profile_id != self.profile_id
                or request.conversation_id != current.conversation_id
                or result.conversation_id != current.conversation_id
                or request.session_created_at != current.created_at):
            raise JobConflict("Result belongs to another profile, session, or session incarnation.")
        if (not job.result_ready or result.status != TaskState.COMPLETED
                or payload is None or payload.status != "completed" or not payload.findings
                or not any(record.text.strip() for record in payload.findings)):
            raise JobConflict("Result is incomplete, cancelled, invalidated, empty, or consumed.")
        if (result.job_id != job.job_id or not matches_request(request, payload)):
            raise JobConflict("Result does not match its originating request.")
        if request.snapshot is not None:
            if (request.snapshot.profile_id != self.profile_id
                    or request.snapshot.revision > current.revision
                    or (request.source_turn_id is not None and request.source_turn_id not in
                        {entry.turn_id for entry in request.snapshot.recent})):
                raise JobConflict("Invalid source context anchor.")
        if sum(len(record.text) for record in payload.findings) > self._characters:
            raise JobConflict("Result exceeds the character allowance.")
        if any(not any(source.owner == "l2" and source.source_id for source in record.sources)
               for record in payload.findings):
            raise JobConflict("Generated findings require L2 provenance.")

    def attach(self, job_id: UUID) -> BackgroundJob:
        self._idle()
        if self._selection is not None and self._selection.job_id != job_id:
            raise JobConflict("Remove the pending attachment before selecting another.")
        selection = self._selection or _Selection(job_id, uuid4())
        job, result = self.background_scheduler.pin_result(self.profile_id, job_id, selection.pin_id)
        try:
            self._validate(job, result)
        except BaseException:
            self.background_scheduler.unpin_result(self.profile_id, job_id, selection.pin_id)
            self._selection = None
            raise
        selection.armed = True
        self._selection = selection
        return job

    def unattach(self) -> None:
        self._idle()
        if self._selection is not None:
            self.background_scheduler.unpin_result(self.profile_id, self._selection.job_id, self._selection.pin_id)
            self._selection = None

    def switch_session(self, conversation_id: UUID | None = None) -> ConversationSession:
        self._idle()
        if self.store:
            session = self.store.get_session(conversation_id) if conversation_id else self.store.create_session()
        else:
            if conversation_id is not None:
                raise ValueError("Resuming a session requires JSON persistence.")
            session = ConversationSession(uuid4(), self.profile_id, datetime.now(timezone.utc))
        self.unattach()
        if self.automatic is not None:
            self.automatic.activate(session)
        self._summary_override = None
        self._excluded_memory_ids = ()
        self._removed_memory_ids.clear()
        self.session = session
        self._use_summary = False
        self._memory_ids = ()
        self._memory_focus = None
        self.last_context_assembly = None
        self._auto_job_id = self._auto_pin = self._authorized_task = None
        self._delegation_audit = {'enabled':self._delegate_enabled,'state':'idle','passes':[]}
        return session

    def set_automatic_delegation(self, enabled: bool) -> None:
        self._idle()
        if type(enabled) is not bool:
            raise ValueError('Automatic delegation enablement must be Boolean.')
        self._delegate_enabled = enabled
        self._delegation_audit = {'enabled':enabled, 'state':'idle', 'passes':[]}

    def delegation_status(self):
        # Copy nested per-pass diagnostics so callers cannot alter live authority.
        from copy import deepcopy
        result = deepcopy(self._delegation_audit)
        result['enabled'] = self._delegate_enabled
        if self._auto_job_id is not None:
            job = self.background_scheduler.get_job(self.profile_id, self._auto_job_id)
            result['job'] = {'job_id':job.job_id,'status':job.status.value,
                             'acquired_monotonic':job.acquired_monotonic,
                             'cancellation_requested_monotonic':job.cancellation_requested_monotonic,
                             'delivered_turn_id':job.delivered_turn_id}
        return result

    def delegation_metrics(self):
        """Numeric timings and status only, suitable for production diagnostics."""
        audit = self._delegation_audit
        result = audit.get('result')
        metrics = result.generation if result else None
        return {
            'state': audit['state'], 'handoff': audit.get('handoff'),
            'cancellation_origin': audit.get('cancellation_origin'),
            'first_visible_seconds': audit.get('first_visible_total_seconds'),
            'total_seconds': audit.get('total_seconds'),
            'background_pending': audit.get('background_pending'),
            'background_wait_seconds': audit.get('background_wait_seconds'),
            'worker_status': result.status.value if result else audit.get('worker_status'),
            'worker_prompt_tokens': metrics.prompt_tokens if metrics else None,
            'worker_sampled_tokens': metrics.sampled_tokens if metrics else None,
            'worker_seconds': metrics.finished_monotonic - metrics.started_monotonic if metrics else None,
            'worker_lease_released_at': result.released_monotonic if result else None,
            'passes': [
                {'mode': item['mode'], 'prompt_tokens': item['prompt_tokens'],
                 'first_visible_seconds': item['first_visible_seconds'],
                 'foreground_wait_seconds': item['foreground_wait_seconds'],
                 'reused_prompt_tokens': getattr(item['metrics'], 'reused_prompt_tokens', None),
                 'sampled_tokens': getattr(item['metrics'], 'sampled_tokens', None),
                 'model_seconds': getattr(item['metrics'], 'total_seconds', None)}
                for item in audit['passes']
            ],
        }

    def require_inference_ready(self) -> None:
        if self._uncertain_admission is not None:
            raise CommitPending('Acknowledgment commit is uncertain; retry commit before continuing.')
        if self._draining_job_id is None:
            return
        try:
            result = self.background_scheduler.get_result(self.profile_id, self._draining_job_id)
        except JobNotFound:
            # Only terminal entries can be evicted.
            self._draining_job_id = None
            return
        if result is None:
            raise InferenceDraining('Analysis timed out and the model is still stopping. Try again after it stops.')
        if result.status == TaskState.COMPLETED:
            self.background_scheduler.invalidate_result(self.profile_id, result.job_id)
        self._draining_job_id = None

    @property
    def pending_commit_generation(self) -> UUID | None:
        """The pending exchange supported by the detached-work recovery action."""
        if self._uncertain_admission is not None:
            return self._uncertain_admission.request.turn_id
        if self._pending is not None and self._pending.delivery is not None:
            return self._pending.delivery.target_turn_id
        return None

    def cancel_turn(self, turn_id: UUID) -> bool:
        """Wake scheduler waits after the interaction owner signals its token."""
        changed = self.scheduler.cancel_foreground(self.profile_id, turn_id)
        if (self._busy and self.last_request is not None and self.last_request.turn_id == turn_id
                and self._auto_job_id is not None):
            changed = self.background_scheduler.cancel_background(self.profile_id, self._auto_job_id) or changed
        return changed

    def _count_literal(self, text):
        return self.interaction._model.count_literal(text)

    def _refresh_request(self, request, token, *, skip_memory=False):
        if self.automatic is not None:
            self.last_context_assembly = self._assembler().assemble(
                self.session, use_summary=self._summary_override is not False,
                memory_ids=() if skip_memory else self._memory_ids,
                max_recent_turns=self.interaction.recent.max_turns, cancellation=token, automatic=True,
                memory_token_budget=self._automatic_policy.memory_tokens,
                protected_exchanges=self._automatic_policy.protected_exchanges,
                segment_mode=self._automatic_policy.segment_exchanges is not None,
                max_summary_segments=self._automatic_policy.max_summary_segments,
                summary_token_budget=self._automatic_policy.summary_tokens,
                automatic_memory_exclusions=None if skip_memory else tuple(self._removed_memory_ids),
                memory_query=request.text if self._automatic_policy.advanced_memory else None,
                memory_focus=self._memory_focus,
                include_analysis=not (request.context.attached_results or request.acknowledge_work
                                      or request.context.memory_operation),
            )
            self._excluded_memory_ids = self.last_context_assembly.excluded_memory_ids
        elif self._use_summary or self._memory_ids:
            self.last_context_assembly = self._selected_context(
                token, use_summary=self._use_summary, memory_ids=() if skip_memory else self._memory_ids,
            )
        else:
            # A foreground lease may have waited behind native cleanup. Ordinary
            # and manual-attachment turns need the same fresh source boundary.
            return replace(request, context=replace(request.context, snapshot=self._snapshot(token)))
        context = replace(self.last_context_assembly.context,
                          attached_results=request.context.attached_results,
                          delegation_failure=request.context.delegation_failure,
                          memory_operation=request.context.memory_operation,
                          task_support=request.context.task_support)
        return replace(request, context=context)

    def _check_authorized(self, authorized, cancellation):
        cancellation.raise_if_cancelled()
        current = self._current()
        if (authorized.profile_id != self.profile_id or authorized.session_id != current.conversation_id
                or authorized.session_created_at != current.created_at
                or authorized.turn_id != cancellation.turn_id
                or authorized.revision is not None and authorized.revision != current.revision):
            raise JobConflict('Automatic task source/session/revision is stale.')

    def _authorize_task(self, decision, request, cancellation, *, source_tokens=None):
        cancellation.raise_if_cancelled()
        current = self._current()
        snapshot = request.context.snapshot
        if (request.turn_id != cancellation.turn_id or request.conversation_id != current.conversation_id
                or snapshot is not None and (snapshot.profile_id != self.profile_id or snapshot.revision != current.revision)):
            raise JobConflict('Automatic decision does not own the active interaction context.')
        limits = self._delegate_limits
        if decision.scope != 'provided-information' or decision.context_refs != ('u0',):
            raise ValueError('Only current supplied-information analysis is authorized.')
        intent_only = getattr(self.interaction, '_intent_only', False)
        if intent_only != (decision.task is None):
            raise ValueError('Task specification does not match the selected protocol.')
        # The host alone supplies task text in Step5A5. Do not reword, trim, or
        # replace it with a generated placeholder. The native worker receives
        # this same exact source again as attributed source_context.
        task = request.text if intent_only else decision.task
        if not isinstance(task, str) or not task.strip() or not 0 < len(task) <= (limits.source_characters if intent_only else 1024) or len(request.text)>limits.source_characters:
            raise _DelegationBudgetExceeded('Automatic task/source character bound exceeded.')
        task_tokens = (source_tokens if intent_only and source_tokens is not None else
                       len(self.interaction._model.prepare((ChatMessage('user', task),), max_tokens=1).tokens))
        source_tokens = (task_tokens if intent_only else
                         len(self.interaction._model.prepare((ChatMessage('user',request.text),), max_tokens=1).tokens))
        if task_tokens>limits.task_tokens or source_tokens>limits.source_tokens:
            raise _DelegationBudgetExceeded('Automatic task/source exact token bound exceeded.')
        worker_limits = getattr(self.executor, 'automatic_limits', None) or getattr(self.executor, 'limits', None)
        if worker_limits is not None and (worker_limits.max_output_tokens>limits.output_tokens
                or worker_limits.max_prompt_tokens>limits.prompt_tokens
                or worker_limits.max_result_chars>limits.result_characters or worker_limits.max_seconds>limits.seconds):
            raise ValueError('Injected worker exceeds automatic task resource authority.')
        # L2 needs the source revision for delivery checks. L1 owns the snapshot contents.
        anchor = (ContextSnapshot(snapshot.conversation_id, snapshot.revision, profile_id=snapshot.profile_id)
                  if snapshot is not None else None)
        sources = (ContextRecord(request.text, (request.source,)),)
        support = request.context.task_support
        if support is not None:
            if not self._async or getattr(self.executor, 'independent_resources', False):
                raise JobConflict('Earlier-message context is only authorized for local asynchronous work.')
            tokens = self.interaction._model.prepare((ChatMessage('user', support.text),), max_tokens=1).tokens
            if len(tokens) > 400:
                raise _DelegationBudgetExceeded('The attached message exceeds its background context allowance.')
            sources += (support,)
        context = (self._reasoning_context(request, cancellation)
                   if self._async and self.interaction.uses_spoken_decisions
                   and not getattr(self.executor, 'independent_resources', False) else ReasoningContext())
        delegated = DelegationRequest(request.turn_id, current.conversation_id, request.turn_id, task, anchor,
                        source_context=sources,
                        session_created_at=current.created_at, delivery_turn_id=request.turn_id,
                        reasoning_context=context)
        authorized = AuthorizedTask(self.profile_id,current.conversation_id,current.created_at,request.turn_id,
                                    snapshot.revision if snapshot else None,delegated,task_tokens,source_tokens)
        self._check_authorized(authorized,cancellation)
        return authorized

    def _reasoning_context(self, request, cancellation):
        snapshot = request.context.snapshot
        support = request.context.task_support
        budget = 1000
        recent, memories = [], []
        assembly = self.last_context_assembly
        approved = assembly.memories if assembly else ()
        projection = request.context.l3_projection
        analysis = projection.analysis if projection else None
        if analysis and analysis.size > budget:
            analysis = None
        # Reserve the selected approvals before spending the allowance on optional dialogue.
        used = set()
        if support is not None:
            used.update(support.sources)
        for memory in approved:
            cancellation.raise_if_cancelled()
            source = memory.source.attribution
            if (source not in used and len(memory.content) <= budget
                    and not credential_bearing(memory.content, memory.details)):
                memories.append(ReasoningMemory.from_record(memory))
                used.add(source)
                budget -= len(memory.content)
                if len(memories) == 2:
                    break
        # Never replay the explicit attachment or a pending work request.
        if snapshot is not None:
            suppressed = {status.origin_turn for status in request.context.task_statuses
                          if status.state != 'consumed'}
            if analysis and not analysis.origin:
                suppressed.add(analysis.task_id)
            # Route exact approved duplicates through the worker's approval
            # recheck, including changes made while the worker is loading.
            groups = {}
            if assembly is not None:
                # A mixed turn remains dialogue for L1, but its indivisible source
                # cannot back a worker receipt once an approved span was replaced.
                suppressed.update(assembly.superseded_turns)
                for pair in assembly.historical_exchanges:
                    groups[pair[0].turn_id] = pair
            for entry in snapshot.recent:
                if entry.outcome == 'completed':
                    groups.setdefault(entry.turn_id, []).append(entry)
            exchanges = tuple(group for turn, group in groups.items() if turn not in suppressed
                              and len(group) == 2 and group[0].role == 'user' and group[1].role == 'assistant'
                              and group[0].source not in used
                              and sum(len(e.text) for e in group) <= budget
                              and all(entry.text.strip() and not credential_bearing(entry.text, None) for entry in group))
            chosen = set()
            for exchange in related_exchanges(request.text, exchanges, cancellation=cancellation):
                size = sum(len(entry.text) for entry in exchange)
                if size <= budget:
                    chosen.add(exchange[0].turn_id)
                    budget -= size
            recent = [ContextRecord(entry.text, (entry.source,)) for exchange in exchanges
                      if exchange[0].turn_id in chosen for entry in exchange]
        supplied = {request.text, *(r.text for r in recent), *(m.record.text for m in memories)}
        if support:
            supplied.add(support.text)
        if analysis and (analysis.finding.text in supplied or analysis.size > budget):
            analysis = None
        history = ()
        if projection and projection.history:
            if analysis:
                budget -= analysis.size
            for group in projection.history_groups(supplied, analysis):
                size = sum(len(r.text) for r in group)
                if len(recent) + len(history) + len(group) <= 4 and size <= budget:
                    history += group
                    budget -= size
                    supplied.update(r.text for r in group)
        return ReasoningContext(tuple(recent), tuple(memories), analysis, history)

    @contextmanager
    def _foreground_lease(self, turn_id, cancellation):
        # A local protected worker waits for this foreground turn before parking.
        # Pause new dispatch and preempt maintenance without waiting on that worker.
        handoff = self.background_scheduler.native_handoff is not None
        pause_options = {'drain_active': False} if self._overlap_safe or handoff else {}
        with (self.scheduler.foreground(self.profile_id, turn_id, cancellation=cancellation) as token,
              self.background_scheduler.pause_background(cancellation=token, **pause_options)
              if (self.background_scheduler is not self.scheduler
                  and not getattr(self.executor, 'independent_resources', False)) else nullcontext(),
              self._foreground_guard(token) if self._foreground_guard is not None else nullcontext()):
            yield token

    def _foreground_events(self, request, cancellation, *, automatic=False, skip_memory=False):
        waiting = monotonic()
        terminal = None
        with self._foreground_lease(request.turn_id, cancellation) as token:
            self.last_foreground_wait_seconds = monotonic()-waiting
            # The status-only pass uses the already authorized request as its
            # source anchor and needs no new transcript or memory projection.
            if not (request.acknowledge_work and self.interaction.uses_isolated_acknowledgment):
                request = (self._refresh_request(request, token, skip_memory=True) if skip_memory
                           else self._refresh_request(request, token))
            source_tokens = None
            if (request.control_mode == 'decision' and self.interaction._intent_only
                    and not self.interaction.uses_spoken_decisions and self._delegate_limits.min_task_tokens):
                source = self.interaction._model.prepare((ChatMessage('user', request.text),), max_tokens=1)
                source_tokens = len(source.tokens)
                if source_tokens < self._delegate_limits.min_task_tokens:
                    request = replace(request, control_mode='plain')
            if self._async and request.control_mode in ('decision', 'plain') and not request.context.attached_results:
                jobs = self.background_scheduler.detached_jobs(self.profile_id, self.session.conversation_id,
                                                                self.session.created_at)
                visible_jobs = [job for job in jobs if not job.invalidated]
                statuses = []
                for job in visible_jobs[-4:]:
                    state = job.receipt_status
                    result = None
                    if state == 'failed' and not getattr(self.executor, 'independent_resources', False):
                        # Terminal receipts can expire between the snapshot and this lookup.
                        with suppress(JobNotFound):
                            result = self.background_scheduler.get_result(self.profile_id, job.job_id)
                    origin = job.request
                    # An exact repeat of the latest accepted request needs no
                    # second task. New intervening evidence or support can
                    # change the meaning, so leave those choices to L1.
                    repeats_request = (
                        request.control_mode == 'decision' and state in ('queued', 'loading', 'running', 'completed')
                        and request.context.snapshot is not None
                        and origin.snapshot.revision + 1 == request.context.snapshot.revision
                        and origin.task == request.text and origin.supporting_source == request.context.task_support
                    )
                    statuses.append(job.dialogue_status(result, repeats_request=repeats_request))
                if statuses:
                    request = replace(
                        request, context=replace(request.context, task_statuses=tuple(statuses)),
                        control_mode='plain' if any(status.repeats_request for status in statuses) else request.control_mode,
                    )
            if automatic and self._authorized_task is not None:
                # Final ownership may have waited behind another caller. A fresh
                # snapshot must not legitimize findings bound to an older revision.
                self._check_authorized(self._authorized_task,token)
            elif automatic and request.context.delegation_failure is not None:
                failed_snapshot = self.last_request.context.snapshot
                if failed_snapshot is not None and self._current().revision != failed_snapshot.revision:
                    raise JobConflict('Automatic decision was superseded before the reply.')
            self.last_request = request
            for item in request.context.attached_results:
                job, result = self.status(item.job_id), self.show(item.job_id)
                if item.claim is None:
                    self._validate(job, result)
                else:
                    self._validate_delivery(item.claim, job, result, token.turn_id)
            output = self.interaction.stream(request,cancellation=token)
            try:
                for event in output:
                    if event.kind == 'reply_delegated':
                        self._authorized_task = self._authorize_task(event.decision, request, token,
                                                                     source_tokens=source_tokens)
                    elif automatic and self._delegate_limits.wait_seconds is not None and event.kind == 'reply_failed':
                        self._delegation_audit['error'] = event.message
                        budget = self.interaction.last_automatic_info
                        exhausted = budget is not None and budget.error and any(
                            item.claim is not None for item in request.context.attached_results)
                        event = ReplyFailed(request.turn_id, 'The selected result exceeds this turn’s context budget.'
                                            if exhausted else 'Message and recent dialogue exceed the context budget.'
                                            if self.interaction.permanent and budget and budget.error
                                            else 'The reply could not be completed.')
                    if self._foreground_guard is not None and event.kind in (
                            'reply_completed', 'reply_cancelled', 'reply_failed', 'reply_delegated'):
                        terminal = event
                    else:
                        yield event
            finally:
                output.close()
                if automatic:
                    self._delegation_audit['passes'].append({
                        'mode':request.control_mode,'prompt_tokens':len(self.interaction.last_prompt.tokens) if self.interaction.last_prompt else None,
                        'wire':self.interaction.last_control_raw,'decision':self.interaction.last_decision,
                        'metrics':self.interaction.last_generation_metrics,
                        'first_visible_seconds':self.interaction.last_visible_seconds,
                        'foreground_wait_seconds':self.last_foreground_wait_seconds,
                    })
        if terminal is not None:
            yield terminal

    def _wait_for_automatic_result(self, job, cancellation, started):
        limits = self._delegate_limits
        if limits.wait_seconds is None:
            return self.background_scheduler.wait_result(self.profile_id, job.job_id)
        try:
            wait = max(0.0, limits.wait_seconds - (monotonic() - started))
            return self.background_scheduler.wait_result(self.profile_id, job.job_id, timeout=wait)
        except TimeoutError:
            self._delegation_audit['worker_status'] = 'timed_out'
            self.background_scheduler.cancel_background(self.profile_id, job.job_id)
            try:
                late = self.background_scheduler.wait_result(self.profile_id, job.job_id, timeout=limits.drain_seconds)
            except TimeoutError:
                self._draining_job_id = job.job_id
                cancellation.raise_if_cancelled()
                raise InferenceDraining('Analysis timed out and the model is still stopping.') from None
            if late.status == TaskState.COMPLETED:
                self.background_scheduler.invalidate_result(self.profile_id, job.job_id)
            raise

    def _failure_data(self, turn_id, category):
        return ContextRecord(
            f'Analysis unavailable ({category}). No completed findings.',
            (SourceAttribution('l1', f'host-task-failure:{turn_id}'),),
        )

    def _final_events(self, cancellation, *, attached=(), failure=None, skip_memory=False):
        if failure is not None:
            self._delegation_audit['failure'] = failure
        self._delegation_audit['handoff'] = 'completed-findings' if attached else 'failure-data-no-findings'
        if failure is not None and self.interaction._intent_only:
            cancellation.raise_if_cancelled()
            self._delegation_audit['state'] = 'failed'
            # Report an application error through the normal terminal event.
            # The transcript retains the failed turn without assistant dialogue.
            yield ReplyFailed(cancellation.turn_id, 'Automatic analysis could not be completed. Try a narrower request.')
            return
        self._delegation_audit['state'] = 'final'
        final_context = replace(self.last_request.context, attached_results=attached, delegation_failure=failure)
        final_request = replace(self.last_request, context=final_context, control_mode='final')
        with closing(self._foreground_events(final_request, cancellation, automatic=True, skip_memory=skip_memory)) as output:
            for event in output:
                if event.kind != 'reply_started':
                    yield event
        self._delegation_audit['state'] = self.interaction.last_control_status

    def _turn_events(self, request, cancellation, *, skip_memory=False):
        if not self._delegate_enabled:
            yield from self._foreground_events(request,cancellation,skip_memory=skip_memory)
            return
        self._delegation_audit['state'] = 'deciding'
        delegated = False
        attached = request.context.attached_results
        # Explicit detached selection has already authorized the one finding.
        # Gemma presents it as dialogue while the host buffers and commits it.
        mode = ('plain' if attached and attached[0].claim is not None and self.interaction.uses_isolated_acknowledgment
                else 'final' if attached else 'decision')
        initial = replace(request, control_mode=mode)
        try:
            with closing(self._foreground_events(initial,cancellation,automatic=True,skip_memory=skip_memory)) as output:
                for event in output:
                    if event.kind == 'reply_delegated':
                        delegated = True
                    else:
                        yield event
        except _DelegationBudgetExceeded:
            if self._delegate_limits.wait_seconds is None:
                raise
            cancellation.raise_if_cancelled()
            yield from self._final_events(cancellation, failure=self._failure_data(request.turn_id, 'input limit'),
                                          skip_memory=skip_memory)
            return
        if not delegated:
            self._delegation_audit['state'] = self.interaction.last_control_status
            return
        # The complete L1 stream and foreground context manager have unwound.
        authorized = self._authorized_task
        self._check_authorized(authorized,cancellation)
        self._delegation_audit.update(state='queued', authorized=authorized,
            task_origin=('host-grounded u0' if getattr(self.interaction, '_intent_only', False)
                         else 'l1-model specification'))
        if self._async:
            yield from self._acknowledge(authorized, cancellation, skip_memory=skip_memory)
            return
        failure = None
        attached = ()
        try:
            started = monotonic()
            job = self.background_scheduler.submit_background(self.profile_id,authorized.request,self.executor,
                                                   budget_seconds=self._delegate_limits.seconds,cancellation=cancellation)
            self._auto_job_id = job.job_id
            if self._delegate_limits.wait_seconds is not None:
                self._delegation_audit['background_pending'] = self.background_scheduler.pending_background_count()
            result = self._wait_for_automatic_result(job, cancellation, started)
            job = self.background_scheduler.get_job(self.profile_id, job.job_id)
            if job.acquired_monotonic is not None:
                self._delegation_audit['background_wait_seconds'] = job.acquired_monotonic - started
            self._delegation_audit.update(result=result,state='handoff')
            self._check_authorized(authorized,cancellation)
            if result.status != TaskState.COMPLETED:
                failure = self._failure_data(request.turn_id, result.status.value.lower())
            else:
                pin = _Selection(job.job_id,uuid4(),False)
                job,result = self.background_scheduler.pin_result(self.profile_id,job.job_id,pin.pin_id)
                try:
                    self._validate(job,result)
                    if getattr(self.executor, 'automatic_limits', None) is not None:
                        original = authorized.request.source_context[0].sources[0]
                        expected = (SourceAttribution('l2', f'model-generated:{job.request.request_id}'), original)
                        if (job.request != authorized.request or len(result.payload.findings) != 1
                                or result.payload.findings[0].sources != expected):
                            raise ValueError('Automatic findings do not match the authorized source.')
                    if sum(len(record.text) for record in result.payload.findings)>self._delegate_limits.result_characters:
                        raise ValueError('Automatic findings exceed their bound.')
                except BaseException as error:
                    self.background_scheduler.unpin_result(self.profile_id,job.job_id,pin.pin_id)
                    self.background_scheduler.invalidate_result(self.profile_id,job.job_id)
                    if isinstance(error, GenerationCancelled):
                        raise
                    self._check_authorized(authorized,cancellation)
                    raise ValueError(f'Invalid background completion: {error}') from error
                self._auto_pin = self._selection = pin
                attached = (AttachedResult(job.job_id,self.profile_id,job.request,result.payload,
                                          job.created_at,result.completed_at,request.turn_id),)
        except (GenerationCancelled, JobConflict, InferenceDraining, SchedulerClosed):
            # Source/session conflict must not turn into a reply from stale data.
            raise
        except QueueFull:
            failure = self._failure_data(request.turn_id, 'queue full')
        except TimeoutError:
            failure = self._failure_data(request.turn_id, 'timed out')
        except Exception:
            failure = self._failure_data(request.turn_id, 'invalid result or worker failure')
        cancellation.raise_if_cancelled()
        self._check_authorized(authorized,cancellation)
        yield from self._final_events(cancellation, attached=attached, failure=failure, skip_memory=skip_memory)

    def _acknowledge(self, authorized, cancellation, *, skip_memory):
        request = authorized.detached_request(self.runtime_epoch)
        self._delegation_audit['authorized'] = replace(authorized, request=request)
        job = self.background_scheduler.submit_background(self.profile_id, request, self._detached_executor,
            budget_seconds=self._delegate_limits.seconds, reserve=True,
            commit_finding=self._detached_executor.commit_finding, withdraw=partial(withdraw_finding, self.store))
        self._delegation_audit['state'] = 'reserved'
        chunks = []
        completed = False
        try:
            acknowledgment = replace(self.last_request, control_mode='final', acknowledge_work=True)
            with closing(self._foreground_events(acknowledgment, cancellation, automatic=True,
                                                 skip_memory=skip_memory)) as output:
                for event in output:
                    if event.kind == 'reply_text_delta':
                        chunks.append(event)
                    elif event.kind in ('reply_failed', 'reply_cancelled'):
                        yield event
                        return
                    elif event.kind == 'reply_completed':
                        completed = True
            cancellation.raise_if_cancelled()
            if not completed or not ''.join(chunk.text for chunk in chunks).strip():
                yield ReplyFailed(request.turn_id, 'The acknowledgment did not complete.')
                return
            yield _Acknowledgment(job, tuple(chunks))
        finally:
            pending = self._uncertain_admission
            if pending is None or pending.request.request_id != job.job_id:
                self.background_scheduler.discard_reserved(self.profile_id, job.job_id)

    def _publish_admission(self, admission):
        request = admission.request
        limits = self._delegate_limits
        job = self.background_scheduler.publish_reserved(
            self.profile_id, request.request_id,
            queue_seconds=limits.detached_queue_seconds or limits.wait_seconds or limits.seconds,
        )
        self.accepted_turn = request.turn_id
        self._delegation_audit['state'] = 'accepted'
        return job.receipt()

    def earlier_source(self, entries, turn_id):
        try:
            support = earlier_task_source(entries, turn_id)
        except ContinuityConflict as error:
            raise ValueError(str(error)) from error
        if support is not None and credential_bearing(support.text, None):
            raise ValueError('Choose an earlier message that contains no credentials.')
        return support

    def require_ready_task(self, current, use_task):
        if not self._async or use_task.runtime_epoch != self.runtime_epoch:
            raise JobNotFound('No accepted task in this session.')
        self.restore_task_findings(current)
        if not self.scoped_task(current, use_task.task_id).result_ready:
            raise JobConflict('The selected task is unavailable for delivery.')

    def scoped_task(self, session, task_id):
        if not self._async or session.profile_id != self.profile_id:
            raise JobNotFound('No accepted task in this session.')
        job = self.status(task_id)
        request = job.request
        if (request.detached is None or request.detached.runtime_epoch != self.runtime_epoch
                or job.status == TaskState.RESERVED or job.request.conversation_id != session.conversation_id
                or request.session_created_at != session.created_at):
            raise JobNotFound('No accepted task in this session.')
        return job

    def restore_task_findings(self, session):
        if not self._async or session.profile_id != self.profile_id:
            return
        key = session.conversation_id, session.created_at
        restored = self._recovered_sessions.setdefault(key, set())
        if restored is None:
            return
        try:
            findings = recover_findings(self.store, session, self.runtime_epoch)
        except (ContinuityConflict, SessionNotFound, OSError, ValueError) as error:
            # Archived recovery is optional; current scheduler state is not.
            # Fail closed for the invalid archive without hiding valid live jobs.
            # All records remain untouched for diagnosis or a later restart.
            print(f'[Akane:warning] Archived finding recovery withheld: {type(error).__name__}.', flush=True)
            self._recovered_sessions[key] = None
            return
        for request, payload, completed_at in findings:
            if request.request_id in restored:
                continue
            try:
                validated_finding(request, payload, self._delegate_limits.result_characters)
            except ValueError:
                continue
            if not self.background_scheduler.restore_detached(request, payload, completed_at,
                                                              budget_seconds=self._delegate_limits.seconds,
                                                              withdraw=partial(withdraw_finding, self.store)):
                return
            restored.add(request.request_id)
        self._recovered_sessions[key] = None

    def _pin_delivery(self, reference, turn_id, *, session=None):
        current = self._current() if session is None else session
        job = self.scoped_task(current, reference.task_id)
        if reference.runtime_epoch != self.runtime_epoch:
            raise JobNotFound('No accepted task in this session.')
        pin_id = uuid4()
        job, result = self.background_scheduler.pin_result(self.profile_id, job.job_id, pin_id)
        try:
            finding = validated_finding(job.request, result.payload, self._delegate_limits.result_characters)
            claim = DeliveryClaim(reference, pin_id, self.profile_id, current.conversation_id, current.created_at,
                turn_id, current.revision, job.request.detached.source_sha256, sha256(finding.text.encode()).hexdigest())
            self._validate_delivery(claim, job, result, turn_id, session=session)
            attachment = AttachedResult(job.job_id, self.profile_id, job.request, result.payload,
                                        job.created_at, result.completed_at, turn_id, claim)
            return claim, attachment
        except BaseException:
            self.background_scheduler.unpin_result(self.profile_id, job.job_id, pin_id)
            raise

    def _validate_delivery(self, claim, job, result, turn_id, *, session=None):
        current = self._current() if session is None else self.store.get_session(session.conversation_id)
        request = job.request
        if (self.scoped_task(current, claim.task.task_id) != job or claim.profile_id != self.profile_id
                or claim.task.runtime_epoch != self.runtime_epoch or claim.conversation_id != current.conversation_id
                or claim.session_created_at != current.created_at or claim.expected_revision != current.revision
                or claim.target_turn_id != turn_id or request.detached.source_sha256 != claim.source_sha256
                or job.invalidated or job.delivered_turn_id is not None or result.status != TaskState.COMPLETED
                or result.job_id != job.job_id or result.profile_id != self.profile_id):
            raise JobConflict('The selected task or target exchange changed.')
        finding = validated_finding(request, result.payload, self._delegate_limits.result_characters)
        committed_origin(self.store, request, delivery=claim)
        if sha256(finding.text.encode()).hexdigest() != claim.finding_sha256:
            raise JobConflict('The selected finding changed.')

    def deliver_continuation(self, session, task, cancellation):
        """Synthesize and durably commit one assistant-originated delivery."""
        turn_id = cancellation.turn_id
        pin, item = self._pin_delivery(task, turn_id, session=session)
        consumed = False
        try:
            with self._foreground_lease(turn_id, cancellation) as token:
                snapshot = self.store.snapshot(session.conversation_id,
                    max_recent_turns=self.interaction.recent.max_turns, cancellation=token)
                index = max(i for i, entry in enumerate(snapshot.recent) if entry.role == 'user')
                # Native chat templates require a user carrier. Reuse the last
                # actual statement and retain earlier dialogue as context.
                context = ConversationContext(snapshot=replace(snapshot, recent=snapshot.recent[:index]),
                                              attached_results=(item,))
                mode = 'plain' if self.interaction.uses_isolated_acknowledgment else 'final'
                request = InteractionRequest(session.conversation_id, turn_id, snapshot.recent[index].text,
                                             context, control_mode=mode, continuation=True)
                chunks = []
                completed = False
                with closing(self.interaction.stream(request, cancellation=token)) as events:
                    for event in events:
                        if event.kind == 'reply_text_delta':
                            chunks.append(event.text)
                        elif event.kind == 'reply_completed':
                            completed = True
                        elif event.kind == 'reply_failed':
                            raise ValueError(event.message)
                if not completed or not ''.join(chunks).strip():
                    token.raise_if_cancelled()
                    raise ValueError('Gemma did not complete the analytical continuation.')
            self._validate_delivery(pin, self.status(task.task_id), self.show(task.task_id), turn_id, session=session)
            reply = HistoryEntry(turn_id, 'assistant', ''.join(chunks), attribution=SourceAttribution(
                'l1', f'{session.profile_id}:{session.conversation_id}:{turn_id}:assistant', delivery_uri(task.task_id)))
            try:
                self.store.commit_continuation(pin, reply, cancellation)
            except Exception:
                if not self.store.continuation_committed(pin):
                    raise
            self.background_scheduler.consume_result(self.profile_id, task.task_id, pin_id=pin.pin_id,
                                                       turn_id=turn_id, release_pin=True)
            consumed = True
        finally:
            if not consumed:
                self.background_scheduler.unpin_result(self.profile_id, task.task_id, pin.pin_id)

    def _commit_delivery(self, exchange, cancellation=None):
        claim = exchange.delivery
        def confirm():
            try:
                return self.store.confirm_turn(claim.conversation_id, claim.session_created_at,
                    claim.expected_revision + 1, exchange.user, exchange.reply)
            except SessionNotFound:
                return False

        try:
            job = self.status(claim.task.task_id)
            self._validate_delivery(claim, job, self.show(job.job_id), claim.target_turn_id)
            committed = self.store.append_turn(claim.conversation_id, exchange.user, exchange.reply,
                expected_revision=claim.expected_revision, expected_created_at=claim.session_created_at,
                cancellation=cancellation, delivery=claim)
            if committed != claim.expected_revision + 1:
                raise ContinuityConflict('The result was written at the wrong target revision.')
        except Exception as error:
            try:
                confirmed = confirm()
            except Exception as read_error:
                raise CommitPending('Result exchange commit is uncertain. Retry commit to verify it.',
                                    generation_id=claim.target_turn_id) from read_error
            if not confirmed:
                if isinstance(error, (ContinuityConflict, SessionNotFound, GenerationCancelled, JobConflict, JobNotFound)):
                    self._pending = None
                    if cancellation is None:
                        self.background_scheduler.unpin_result(self.profile_id, claim.task.task_id, claim.pin_id)
                    raise
                raise CommitPending('Could not save the result exchange. Retry commit without generating again.',
                                    generation_id=claim.target_turn_id) from error
        job = self.background_scheduler.consume_result(self.profile_id, claim.task.task_id, pin_id=claim.pin_id,
                                                       turn_id=claim.target_turn_id, release_pin=True)
        self._pending = None
        self.accepted_turn = claim.target_turn_id
        if self.automatic is not None:
            self.automatic.observe(claim.conversation_id, self.interaction.last_automatic_info,
                                   context_size=self.interaction._model.context_size)
        return job.receipt()

    def replay_exchange(self, current, turn_id, task, text):
        """Only replay a committed acknowledgment or an already-consumed selection."""
        try:
            if task is None:
                receipt, (user, reply) = self.detached_exchange(current.conversation_id, turn_id)
            else:
                job = self.scoped_task(current, task.task_id)
                if job.delivered_turn_id != turn_id or job.request.detached.runtime_epoch != task.runtime_epoch:
                    raise JobNotFound('The result exchange is unavailable.')
                pair = tuple(entry for entry in self.store.transcript(current.conversation_id) if entry.turn_id == turn_id)
                if len(pair) != 2 or pair[1].outcome != 'completed':
                    raise JobNotFound('The result exchange is unavailable.')
                user, reply = pair
                receipt = job.receipt()
        except JobNotFound as error:
            raise JobConflict('This request ID has already been admitted for this session.') from error
        if text != user.text:
            raise JobConflict('This request ID was admitted with different text.')
        return receipt, reply.text

    def detached_exchange(self, conversation_id, task_id, *, runtime_epoch=None):
        """Internal, session-scoped receipt lookup and exact acknowledgment replay."""
        if runtime_epoch is not None and runtime_epoch != self.runtime_epoch:
            return TaskReceipt(task_id, task_id, runtime_epoch, 'expired'), ()
        try:
            job = self.status(task_id)
        except JobNotFound:
            if runtime_epoch is not None:
                return TaskReceipt(task_id, task_id, runtime_epoch, 'expired'), ()
            raise
        if (job.request.detached is None or job.status == TaskState.RESERVED
                or job.request.conversation_id != conversation_id):
            raise JobNotFound('No accepted task in this session.')
        try:
            pair = committed_origin(self.store, job.request)
        except (ContinuityConflict, SessionNotFound) as error:
            raise JobNotFound('No accepted task in this session.') from error
        return job.receipt(), pair

    def _confirm_admission(self, admission):
        request = admission.request
        try:
            return self.store.confirm_turn(request.conversation_id, request.session_created_at,
                request.snapshot.revision + 1, admission.user, admission.reply)
        except SessionNotFound:
            return False

    def _commit_acknowledgment(self, acknowledgment, user_time, cancellation):
        request = acknowledgment.job.request
        admission = _Admission(request, HistoryEntry(request.turn_id, 'user', request.task, created_at=user_time,
                                                      attribution=request.source_context[0].sources[0]),
                               HistoryEntry(request.turn_id, 'assistant',
                                            ''.join(chunk.text for chunk in acknowledgment.chunks),
                                            created_at=datetime.now(timezone.utc)))
        cancellation.raise_if_cancelled()
        try:
            committed = self.store.append_turn(request.conversation_id, admission.user, admission.reply,
                expected_revision=request.snapshot.revision, expected_created_at=request.session_created_at,
                cancellation=cancellation)
            if committed != request.snapshot.revision + 1:
                raise ContinuityConflict('Acknowledgment is recorded at the wrong origin revision.')
        except Exception:
            try:
                confirmed = self._confirm_admission(admission)
            except Exception as error:
                self._uncertain_admission = admission
                raise CommitPending('Acknowledgment commit is uncertain; retry commit to check the saved exchange.',
                                    generation_id=request.turn_id) from error
            if not confirmed:
                raise
        receipt = self._publish_admission(admission)
        if self.automatic is not None:
            self.automatic.observe(request.conversation_id, self.interaction.last_automatic_info,
                                   context_size=self.interaction._model.context_size)
        return receipt

    def stream(self, text: str, *, cancellation: CancellationToken, skip_memory: bool = False,
               use_task: TaskReference | None = None,
               memory_operation: MemoryOperation | None = None,
               task_support: ContextRecord | None = None) -> Iterator[InteractionEvent]:
        self._idle()
        self.require_inference_ready()
        self._busy = True
        self.accepted_turn = None
        self.last_request = None
        self.last_context_assembly = None
        self.last_foreground_wait_seconds = None
        self._auto_pin = self._authorized_task = None
        self._auto_job_id = None
        self._delegation_audit = {'enabled':self._delegate_enabled,'state':'starting','turn_id':cancellation.turn_id,'passes':[]}
        started = False
        acknowledgment_commit = False
        pieces = []
        outcome = 'failed'
        selection = None
        delivery = None
        delivery_chunks = []
        snapshot = None
        user_time = datetime.now(timezone.utc)
        interaction_started = monotonic()
        try:
            attached = ()
            if use_task is not None:
                if self._selection is not None:
                    raise JobConflict('Detach the manual result before using a background task.')
                delivery, attachment = self._pin_delivery(use_task, cancellation.turn_id)
                attached = (attachment,)
            elif self._selection is not None and self._selection.armed:
                selection = self._selection
                job,result = self.background_scheduler.pin_result(self.profile_id,selection.job_id,selection.pin_id)
                self._validate(job,result)
                attached = (AttachedResult(job.job_id,self.profile_id,job.request,result.payload,
                                          job.created_at,result.completed_at,cancellation.turn_id),)
                selection.armed = False
            request = InteractionRequest(self.session.conversation_id,cancellation.turn_id,text,
                                         ConversationContext(attached_results=attached,
                                                             memory_operation=None if skip_memory else memory_operation,
                                                             task_support=task_support))
            output = self._turn_events(request,cancellation,skip_memory=skip_memory)
            try:
                for event in output:
                    if delivery is not None and event.kind == 'reply_text_delta':
                        delivery_chunks.append(event)
                        continue
                    if delivery is not None and event.kind == 'reply_completed':
                        # The provenance URI and the reply share one atomic transcript append.
                        # If the process dies before in-memory consumption, recovery sees the marker.
                        attribution = SourceAttribution('l1',
                            f'{self.profile_id}:{delivery.conversation_id}:{cancellation.turn_id}:assistant',
                            delivery_uri(delivery.task.task_id))
                        self._pending = _Exchange(HistoryEntry(cancellation.turn_id, 'user', text, created_at=user_time),
                            HistoryEntry(cancellation.turn_id, 'assistant', ''.join(chunk.text for chunk in delivery_chunks),
                                         created_at=datetime.now(timezone.utc), attribution=attribution),
                            delivery.expected_revision, None,
                            delivery=delivery)
                        receipt = self._commit_delivery(self._pending, cancellation)
                        yield from delivery_chunks
                        yield ReplyCompleted(cancellation.turn_id, task=receipt)
                        continue
                    if isinstance(event, _Acknowledgment):
                        acknowledgment_commit = True
                        receipt = self._commit_acknowledgment(event, user_time, cancellation)
                        self._delegation_audit['first_visible_total_seconds'] = monotonic() - interaction_started
                        yield from event.chunks
                        yield ReplyCompleted(cancellation.turn_id, task=receipt)
                        continue
                    if self.last_request is not None:
                        snapshot = self.last_request.context.snapshot
                    if event.kind == 'reply_started':started = True
                    elif event.kind == 'reply_text_delta':
                        if 'first_visible_total_seconds' not in self._delegation_audit:
                            self._delegation_audit['first_visible_total_seconds'] = monotonic()-interaction_started
                        pieces.append(event.text)
                    elif event.kind == 'reply_completed':outcome = 'completed'
                    elif event.kind == 'reply_cancelled':outcome = 'cancelled'
                    yield event
            finally:
                output.close()
        except GenerationCancelled as error:
            outcome = 'cancelled'
            self._delegation_audit['state'] = 'cancelled'
            if error.cause is not None:
                self._delegation_audit['cancellation_origin'] = error.cause.origin
            yield ReplyCancelled(cancellation.turn_id)
        except GeneratorExit:
            if self.accepted_turn != cancellation.turn_id:
                outcome = 'cancelled'
                self._delegation_audit['state'] = 'cancelled'
            raise
        except CommitPending:
            raise
        except Exception as error:
            if use_task is not None and isinstance(error, (JobNotFound, JobConflict)):
                raise
            self._delegation_audit.update(state='failed',error=f'{type(error).__name__}: {error}')
            if not self._delegate_enabled:
                raise  # Preserve previous explicit-host exception contract.
            message = str(error) if self._delegate_limits.wait_seconds is None or isinstance(error, InferenceDraining) else (
                'The conversation changed before this reply completed.' if isinstance(error, (JobConflict, SessionNotFound))
                else 'The reply could not be completed.'
            )
            yield ReplyFailed(cancellation.turn_id,message)
        finally:
            self._busy = False
            if delivery is not None:
                if self._pending is None and self.accepted_turn != cancellation.turn_id:
                    self.background_scheduler.unpin_result(self.profile_id, delivery.task.task_id, delivery.pin_id)
            elif acknowledgment_commit:
                self._delegation_audit['total_seconds'] = monotonic() - interaction_started
            elif started:
                source = None
                info = self.interaction.last_automatic_info
                if (self.interaction.permanent and outcome == 'failed' and info and info.error
                        and self.interaction.last_prompt is None):
                    source = SourceAttribution('user',
                        f'{self.profile_id}:{self.session.conversation_id}:{cancellation.turn_id}:user',
                        CONTEXT_REJECTED)
                self._pending = _Exchange(
                    HistoryEntry(cancellation.turn_id,'user',text,created_at=user_time,attribution=source),
                    HistoryEntry(cancellation.turn_id,'assistant',''.join(pieces),outcome,created_at=datetime.now(timezone.utc)),
                    snapshot.revision if snapshot else None,self._auto_pin or selection,self._auto_pin is not None)
                try:
                    self.retry_commit()
                finally:
                    self._delegation_audit['total_seconds'] = monotonic()-interaction_started

    def retry_commit(self) -> TaskReceipt | None:
        if self._busy:
            raise RuntimeError("A conversation turn is active.")
        if self._uncertain_admission is not None:
            admission = self._uncertain_admission
            if self.session.conversation_id != admission.request.conversation_id:
                raise CommitPending('Retry the originating session before continuing.')
            receipt = None
            try:
                confirmed = self._confirm_admission(admission)
            except Exception as error:
                raise CommitPending('Acknowledgment commit is still uncertain. Retry commit to verify it.',
                                    generation_id=admission.request.turn_id) from error
            if confirmed:
                receipt = self._publish_admission(admission)
            else:
                self.background_scheduler.discard_reserved(self.profile_id, admission.request.request_id)
            self._uncertain_admission = None
            return receipt
        exchange = self._pending
        if exchange is None:
            raise CommitPending("No exchange commit is pending.")
        if exchange.delivery is not None:
            return self._commit_delivery(exchange)
        try:
            self._current()
            if self.store:
                self.store.append_turn(
                    self.session.conversation_id, exchange.user, exchange.reply,
                    expected_revision=exchange.revision,
                )
        except Exception as error:
            if (isinstance(error, (ContinuityConflict, SessionNotFound, JobConflict))
                    and exchange.automatic and exchange.attachment is not None):
                selection = exchange.attachment
                self.background_scheduler.unpin_result(self.profile_id, selection.job_id, selection.pin_id)
                self.background_scheduler.invalidate_result(self.profile_id, selection.job_id)
                self._selection = None
                self._pending = replace(exchange, attachment=None)
            raise CommitPending(f"Commit failed: {error}; use :retry commit (no regeneration).") from error
        if exchange.attachment is not None and exchange.reply.outcome == "completed":
            selection = exchange.attachment
            self.background_scheduler.consume_result(
                self.profile_id, selection.job_id, pin_id=selection.pin_id, turn_id=exchange.user.turn_id,
            )
            self.background_scheduler.unpin_result(self.profile_id, selection.job_id, selection.pin_id)
            self._selection = None
        if exchange.attachment is not None and exchange.reply.outcome != 'completed' and exchange.automatic:
            selection = exchange.attachment
            self.background_scheduler.unpin_result(self.profile_id,selection.job_id,selection.pin_id)
            self.background_scheduler.invalidate_result(self.profile_id,selection.job_id)
            self._selection = None
        self._pending = None
        self._update_memory_focus(exchange)
        if self.automatic is not None and (exchange.reply.outcome == 'completed' or (
                self.interaction.permanent and self.interaction.last_automatic_info
                and self.interaction.last_automatic_info.error)):
            self.automatic.observe(self.session.conversation_id, self.interaction.last_automatic_info,
                                   context_size=self.interaction._model.context_size)

    def _update_memory_focus(self, exchange):
        previous = self._memory_focus
        self._memory_focus = None
        assembly, info = self.last_context_assembly, self.interaction.last_automatic_info
        request = self.last_request
        if (self._automatic_policy is None or not self._automatic_policy.advanced_memory
                or exchange.reply.outcome != 'completed' or assembly is None or info is None
                or request is None or request.turn_id != exchange.user.turn_id or request.context.attached_results):
            return
        for record, quote in zip(assembly.memories, assembly.context.l3_projection.memories):
            if quote.reference not in info.included_memories:
                continue
            if quote.retrieval == 'related':
                remaining = 2
            elif quote.retrieval == 'followup' and previous is not None:
                remaining = previous.remaining - 1
            else:
                continue
            if remaining:
                self._memory_focus = RecallFocus(exchange.user.turn_id, record.memory_id, remaining)
            break

    def automatic_status(self):
        if self.automatic is None:
            return {'enabled': False}
        info = self.interaction.last_automatic_info if self.last_request is not None and self.last_request.conversation_id == self.session.conversation_id else None
        assembly = self.last_context_assembly
        included = set(info.included_memories) if info else set()
        excluded = set(info.excluded_memories) if info else set()
        records = assembly.memories if assembly else ()
        ranges = []
        if assembly:
            if assembly.summary:
                ranges.append({'reference':'legacy', 'start':0, 'end':len(assembly.summary.covered_turn_ids)})
            ranges.extend({'reference':f's{index}', 'start':segment.start, 'end':segment.end}
                          for index,segment in enumerate(assembly.segments,1))
            for item in ranges:
                item['visible'] = item['reference'] in info.included_segments if info else None
        return {
            'enabled': True, 'maintenance_enabled': self.automatic.enabled, 'maintenance': self.automatic.status(self.session.conversation_id),
            'periodic': self.automatic.periodic_status(),
            'prompt': info, 'summary_state': assembly.summary_state if assembly else None,
            'covered_turn_ids': assembly.context.l3_projection.covered_turn_ids if assembly and assembly.context.l3_projection else (),
            'stored_segments': len(assembly.segments) if assembly else 0,
            'summary_ranges': tuple(ranges),
            'included_segments': info.included_segments if info else (),
            'omitted_segments': info.omitted_segments if info else (),
            'selected_memory_ids': tuple(record.memory_id for index, record in enumerate(records, 1) if f'm{index}' in included),
            'excluded_memory_ids': (*sorted(self._removed_memory_ids, key=str), *self._excluded_memory_ids, *(record.memory_id for index, record in enumerate(records, 1) if f'm{index}' in excluded)),
        }

    def close(self) -> None:
        if self._busy:
            raise RuntimeError("Cannot close an active conversation.")
        if self.automatic is not None:
            self.automatic.close()
        if self._uncertain_admission is not None:
            self.background_scheduler.discard_reserved(self.profile_id, self._uncertain_admission.request.request_id)
            self._uncertain_admission = None
        if self._pending is not None and self._pending.delivery is not None:
            claim = self._pending.delivery
            self.background_scheduler.unpin_result(self.profile_id, claim.task.task_id, claim.pin_id)
            self._pending = None
        if self._selection is not None:
            self.background_scheduler.unpin_result(self.profile_id, self._selection.job_id, self._selection.pin_id)
            self._selection = None
