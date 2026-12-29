"""Own one application lifetime, its active turn and session-scoped replay state."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack, closing, suppress
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import fcntl
from functools import partial
from hashlib import sha256
import logging
import os
from pathlib import Path
from threading import Condition, Event, Lock, Thread, Timer
from time import monotonic
from uuid import UUID, uuid4, uuid5

from app.diagnostics import TerminalHistory
from app.config import (
    SETTINGS, next_data_directory, next_preferences_directory, runtime_preferences, validate_storage_path,
)

from app.ai.memory.context import AutomaticContextPolicy
from app.ai.memory.compaction import EXTRACTIVE
from app.ai.reasoning.tasks import TaskState, production_limits, receipt_data
from app.ai.inference import resources
from app.ai.inference.resources import (
    L2ResourceError, LocalResidency, NativeMemoryPolicy, guarded_l2_load, load_model, local_native_memory,
    LazyL2,
)
from app.ai.reasoning.reasoning import NativeBackgroundExecutor
from app.ai.reasoning.remote import RemoteL2
from app.ai.reasoning.scheduler import InferenceScheduler, JobConflict, JobNotFound
from app.ai.memory.storage import JSONContinuityStore, reset_profile
from app.ai.memory.memory import JSONMemoryStore, MemoryApproval, memory_details
from app.ai.memory.files import LOCAL_PROFILE_ID as _PROFILE_ID, ContinuityConflict, SessionNotFound
from app.ai.memory.findings import check_reasoning_context
from app.ai.contracts import ContextRecord, MemoryOperation, TaskReference
from app.ai.inference.cancellation import CancellationSignal, CancellationToken, GenerationCancelled, TurnCancellationOwner
from app.ai.conversation.dialogue import InteractionModel, load_l1_prompt, permanent_prompt
from app.ai.inference.model import DialogueModel, NativeModel
from app.ai.host import ConversationHost, InferenceDraining


_LOG = logging.getLogger(__name__)


class ApplicationBusy(RuntimeError):
    """The host is in use or closing."""


class ForegroundParked(ApplicationBusy):
    """The local foreground model is releasing, parked or recovering."""


@dataclass(frozen=True)
class ActiveTurn:
    session: str
    request_id: str
    token: CancellationToken
    previous: list[dict] | None
    use_task: TaskReference | None = None
    memory_operation: MemoryOperation | None = None
    task_support: ContextRecord | None = None

    @property
    def turn_id(self):
        return self.token.turn_id


@dataclass(frozen=True, slots=True)
class ReplayedTurn:
    turn_id: UUID
    previous: list[dict] | None
    result: dict


@dataclass(frozen=True, slots=True)
class _RequestRecord:
    turn_id: UUID
    use_task: TaskReference | None
    context_turn_id: UUID | None


@dataclass(frozen=True, slots=True)
class _ModelRuntime:
    model: DialogueModel | LazyL2 | None
    scheduler: InferenceScheduler


def _open_runtime(startup, path: Path, *, role: str = 'shared', context_size: int = 4096,
                  native_stop=None, native_memory_policy=None, profile=None) -> _ModelRuntime:
    if role == 'shared':
        model = NativeModel(path)
        startup.callback(model.close)
    else:
        try:
            if role == 'l2':
                model = load_model(NativeModel, path, context_size, 'L2', guard=guarded_l2_load,
                                   cancellation=CancellationToken(uuid4(), Event()), on_abort=lambda: None)
            elif native_stop is not None:
                model = _load_gemma(path, context_size, native_stop, memory_policy=native_memory_policy, profile=profile)
            else:
                model = load_model(NativeModel, path, context_size, 'L1', guard=None)
            startup.callback(model.close)
        except Exception as error:
            raise RuntimeError(f'{role.upper()} initialization failed for {path.name}: {error}') from error
    scheduler = InferenceScheduler(prioritize_tasks=True) if role == 'l2' else InferenceScheduler()
    startup.callback(scheduler.shutdown)
    return _ModelRuntime(model, scheduler)


def _load_gemma(path, context_size, stop, *, memory_policy=None, restoring=False, profile=None):
    memory = ({} if memory_policy is None else
              {'allocation_bytes': memory_policy.gemma_allocation_bytes, 'memory_policy': memory_policy})
    return load_model(
        partial(NativeModel, profile=profile) if profile else NativeModel,
        path, context_size, 'L1', guard=guarded_l2_load, exact_context=restoring,
        cancellation=CancellationToken(uuid4(), stop), on_abort=lambda: None, name='Gemma L1',
        wait_for_reclaim=restoring, **memory,
    )


# Cooperative production qualification is separate from experimental permission.
_QUALIFIED_PAIRS = frozenset()


def _cooperative_pair(settings, gemma, qwen):
    return (settings.next_l2_concurrent and settings.qualified_local_l2 and settings.deliberate_l2
            and settings.l2_execution_seconds == 120
            and gemma.reason == qwen.reason == 'qualified'
            and (gemma.embedding, gemma.outputs, qwen.embedding, qwen.outputs) in _QUALIFIED_PAIRS
            and resources.calibrated_host())


def _pair_blocker(settings, gemma, qwen):
    if not settings.qualified_local_l2:
        return 'Requires local lazy Gemma 4096 and Qwen 2048 with the standard model paths.'
    if not settings.deliberate_l2 or not 120 <= settings.l2_execution_seconds <= 144:
        return 'Requires automatic asynchronous reasoning with a 120 to 144 second worker budget.'
    for name, profile in (('Gemma', gemma), ('Qwen', qwen)):
        if profile.reason != 'qualified':
            return f'{name} native profile failed validation ({profile.reason}).'
    if (gemma.embedding, gemma.outputs, qwen.embedding, qwen.outputs) != ('on', 'last', 'auto', 'last'):
        return 'Requires the calibrated embedding and last-output profiles.'
    if not resources.calibrated_host():
        return 'Requires a verified 18 GiB Apple M3 Pro host.'
    return None


def _profile_memory(policy, blocker, gemma, qwen):
    # Only a complete, file-bound pair can use the measured construction costs.
    if policy is resources.UNIFIED_NATIVE_MEMORY and blocker is None and gemma.identity and qwen.identity:
        return resources.OPTIMIZED_NATIVE_MEMORY
    return policy


def _sampling_together(*streams):
    # Count only intersecting token spans of two still-open generators. Dispatch,
    # prefill and a resident but idle context do not establish sampling progress.
    if any(m is None or m.first_token_seconds is None or m.last_checkpoint_monotonic is None
           or m.started_monotonic is None or m.sampled_tokens < 2 for m in streams):
        return False
    start = max(m.started_monotonic + m.first_token_seconds for m in streams)
    return (start < min(m.last_checkpoint_monotonic for m in streams)
            and all(m.generator_exit_monotonic is None for m in streams))


def _open_lazy_runtime(startup, path, *, context_size, idle_seconds, native_handoff=None, native_memory_policy=None,
                       idle_health_check=None, reclaim_after_release=None, profile=None, turns=None,
                       verify_release=False):
    factory = partial(NativeModel, profile=profile, turns=turns) if profile else NativeModel
    acquire = partial(load_model, factory, path, context_size, 'L2', guard=guarded_l2_load, exact_context=True)

    def load(cancellation, on_abort):
        options = {}
        if native_memory_policy is not None:
            options.update(allocation_bytes=native_memory_policy.qwen_allocation_bytes,
                           memory_policy=native_memory_policy,
                           wait_for_reclaim=reclaim_after_release())
        return acquire(cancellation=cancellation, on_abort=on_abort, **options)

    owner = LazyL2(path, context_size, idle_seconds, load, idle_health_check=idle_health_check, turns=turns,
                   verify_release=verify_release)
    scheduler = InferenceScheduler(prioritize_tasks=True, lazy_l2=owner, native_handoff=native_handoff)
    startup.callback(scheduler.shutdown)
    return _ModelRuntime(owner, scheduler)


class Application:
    """Coordinate startup, reset and shutdown around one ConversationHost."""

    runtime_name = "akane_next"

    def __init__(self, *, policy: AutomaticContextPolicy | None = None,
                 native_memory_policy: NativeMemoryPolicy | None = None) -> None:
        self.settings = SETTINGS
        self.root = next_data_directory(self.settings.project_root)
        self.preferences = next_preferences_directory(self.settings.project_root)
        if policy is None:
            policy = AutomaticContextPolicy(
                segment_exchanges=4, periodic_recent=6, advanced_memory=True,
                periodic_interval_seconds=float(os.environ.get("AKANE_NEXT_REFRESH_SECONDS", "300")))
        self.policy = policy
        self._lock = Condition()
        self._close_lock = Lock()
        self._native_stop = Event()
        self._residency = LocalResidency(self._lock, native_memory_policy)
        self._gemma_profile = None
        self._qwen_profile = None
        self._pair_blocker = 'Requires independent local Metal owners with verified native profiles.'
        self._owner = TurnCancellationOwner()
        self._active: ActiveTurn | None = None
        self._recall_pending = False
        self._recall_timer: Timer | None = None
        self._recall_stop: Event | None = None
        self._recall_store: JSONMemoryStore | None = None
        self._delivery_thread: Thread | None = None
        self._delivery = None
        self._waiting_for_delivery = 0
        self._closing = False
        self._resetting = False
        self._store = self._l1 = self._l2 = self._host = None
        self._remote = None
        self._server_lock = None
        self._auto_delegation = self.settings.next_auto_delegation
        self._async = (self.settings.next_runtime == 'independent' and self._auto_delegation
                       and self.settings.next_async_delegation)
        self._request_ids: OrderedDict[tuple[UUID, datetime], OrderedDict[str, _RequestRecord]] = OrderedDict()
        self._memory_edit: tuple[tuple[UUID, datetime], MemoryOperation] | None = None
        # Route observations belong to this companion, not the durable dialogue or worker archive.
        self._inference: OrderedDict[tuple[UUID, datetime, UUID], dict] = OrderedDict()

    @staticmethod
    def _session_uuid(session: str) -> UUID:
        return uuid5(_PROFILE_ID, f"session:{session or 'popup'}")

    def _available(self):
        if self._closing:
            raise ApplicationBusy("Akane is shutting down.")
        if self._resetting:
            raise ApplicationBusy("Akane is resetting memory.")

    def _idle(self):
        self._available()
        if self._active is not None:
            raise ApplicationBusy("A reply is already in progress.")
        if self._delivery is not None:
            self._waiting_for_delivery += 1
            try:
                self._delivery[1]._signal.set('foreground_preemption')
                self._lock.wait_for(lambda: self._delivery is None or self._closing)
                self._available()
                if self._active is not None:
                    raise ApplicationBusy("A reply is already in progress.")
            finally:
                self._waiting_for_delivery -= 1

    def _ensure_store(self):
        if self._store is None:
            validate_storage_path(self.settings.project_root, self.root)
            self._store = JSONContinuityStore(self.root, _PROFILE_ID, project=self.settings.project_root)
        return self._store

    def _session(self, key, *, with_entries=False):
        return self._ensure_store().open_session(self._session_uuid(key), with_entries=with_entries)

    def _close_store(self):
        if self._store is not None:
            self._store.close()
            self._store = None

    def _interaction(self, model):
        protocol = 'union'
        if self._auto_delegation:
            protocol = 'spoken' if getattr(model, 'supports_spoken_decisions', False) else 'intent-only'
        if (getattr(model, 'architecture', None) == 'gemma4'
                and callable(getattr(model, 'permanent_prefix', None))
                and (not model.supports_exchange or (self._auto_delegation and protocol != 'spoken'))):
            raise ValueError('Native conversation requires verified spoken routing.')
        previous = self._host.interaction if self._host else None
        identity = previous._identity if previous and previous.permanent else None
        engine = InteractionModel(model, decision_protocol=protocol, identity=identity)
        if identity is not None:
            if engine._static_prefix != previous._static_prefix:
                raise ValueError('Restored Gemma changed the system token sequence.')
            engine._identity_override = previous._identity_override
        return engine

    def _schedule_recall_warm(self, *, requested=False):
        # All callers hold the companion condition. A single timer handles one
        # batch and yields another quiet window before continuing.
        if requested and self.policy.advanced_memory:
            self._recall_pending = True
        if (not self._recall_pending or self._recall_timer is not None or self._closing or self._resetting
                or self._host is None or self._active is not None or self._residency.phase != 'ready'):
            return
        self._recall_stop = Event()
        token = CancellationToken(uuid4(), self._recall_stop)
        timer = Timer(0.5, self._warm_recall, args=(token,))
        timer.daemon = True
        self._recall_timer = timer
        try:
            timer.start()
        except RuntimeError:
            self._recall_timer = self._recall_stop = None

    def _warm_recall(self, token):
        remaining = False
        defer = False
        try:
            with self._lock:
                token.raise_if_cancelled()
                if (self._active is not None or self._delivery is not None or self._residency.phase != 'ready'
                        or any(any(runtime.scheduler.background_activity().values()) for runtime in self._runtimes())):
                    defer = True
                    return
                self._recall_pending = False
            reading = resources.mac_memory()
            if self._residency.policy is not None:
                self._residency.policy.check(reading, reading)
            elif (reading.pressure not in (0, 1) or reading.available < 6
                    or (reading.available_vm_bytes or 0) < resources._VM_RESERVE):
                defer = True
                return
            token.raise_if_cancelled()
            remaining = self._recall_store.warm_semantic(token)
        except GenerationCancelled:
            remaining = True
        except L2ResourceError:
            defer = True
        except (OSError, RuntimeError, ValueError, AttributeError):
            return  # The foreground keeps its existing retrieval path.
        finally:
            with self._lock:
                self._recall_pending |= remaining or defer
                self._recall_timer = self._recall_stop = None
                if not defer:
                    self._schedule_recall_warm()

    def start(self):
        with self._lock, ExitStack() as startup:
            self._available()
            if self._host is not None:
                return
            settings = self.settings
            settings.validate()
            settings.validate_model_files()
            store = self._ensure_store()
            startup.callback(self._close_store)
            lease = os.open(".server.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
                            0o600, dir_fd=store._profile_dir)
            startup.callback(os.close, lease)
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another Akane Next server already owns this data directory.") from error
            session = self._session("popup")
            memory_store = JSONMemoryStore(store, validate=False)
            try:
                warm_memory = bool(memory_store.list_active(repair=False).records)
            except (OSError, TypeError, ValueError):
                print('[Akane:warning] Approved memory unavailable at startup; data preserved.', flush=True)
                warm_memory = False
            remote = None
            local_overlap = False
            native_memory_policy = self._residency.policy
            handoff = None
            if settings.next_runtime == 'independent':
                l1_path, l2_path = settings.next_l1_model_path, settings.next_l2_model_path
                remote = (RemoteL2(settings.next_l2_remote_url, settings.next_l2_remote_token,
                                   timeout=settings.next_l2_remote_timeout) if settings.next_l2_remote_url else None)
                if remote:
                    remote.check_ready()
                    if remote.colocated:
                        raise ValueError('Remote L2 must have a separate native resource host.')
                exclusive = getattr(NativeModel, 'requires_exclusive_local_memory', False) is True
                if exclusive and not remote and not settings.next_l2_lazy_load:
                    raise ValueError('Local independent Metal models require a lazy L2 worker.')
                handoff = self._local_worker_lease if exclusive and not remote else None
                if exclusive and native_memory_policy is None:
                    native_memory_policy = local_native_memory(l1_path, None if remote else l2_path,
                                                               settings.next_l1_context_size,
                                                               settings.next_l2_context_size)
                local_overlap = (handoff is not None and settings.next_l2_concurrent
                                 and getattr(NativeModel, 'supports_independent_overlap', False) is True
                                 and settings.next_l1_context_size <= 4096 and settings.next_l2_context_size <= 2048)
                if handoff is not None:
                    resources.check_model_holders(l2_path)
                resolve = getattr(NativeModel, 'native_profile', None)
                if exclusive and resolve is not None:
                    self._gemma_profile = resolve('L1', l1_path, settings.next_l1_context_size,
                                                  settings.next_l1_outputs, embedding=settings.next_l1_embedding)
                    if handoff is not None:
                        self._residency.adaptive = True
                        self._qwen_profile = resolve('L2', l2_path, settings.next_l2_context_size,
                                                     settings.next_l2_outputs)
                        self._pair_blocker = _pair_blocker(settings, self._gemma_profile, self._qwen_profile)
                        if self._residency.policy is None:
                            native_memory_policy = _profile_memory(
                                native_memory_policy, self._pair_blocker, self._gemma_profile, self._qwen_profile)
                        # Independent context slots only. DeviceTurns would suspend
                        # active Qwen reasoning for the duration of each reply.
                        local_overlap = settings.next_l2_concurrent and self._pair_blocker is None
                        self._residency.experimental = local_overlap
                l1 = _open_runtime(startup, l1_path, role='l1', context_size=settings.next_l1_context_size,
                                   native_stop=self._native_stop if exclusive else None,
                                   native_memory_policy=native_memory_policy, profile=self._gemma_profile)
                if remote:
                    l2 = _ModelRuntime(None, InferenceScheduler())
                    startup.callback(l2.scheduler.shutdown)
                elif settings.next_l2_lazy_load:
                    l2 = _open_lazy_runtime(startup, l2_path, context_size=settings.next_l2_context_size,
                                            idle_seconds=settings.next_l2_idle_unload_seconds, native_handoff=handoff,
                                            native_memory_policy=native_memory_policy if handoff else None,
                                            idle_health_check=self._residency.pair_healthy if local_overlap else None,
                                            reclaim_after_release=self._residency.parked, profile=self._qwen_profile,
                                            turns=self._residency.turns, verify_release=self._residency.experimental)
                else:
                    l2 = _open_runtime(startup, l2_path, role='l2', context_size=settings.next_l2_context_size)
            else:
                l1 = l2 = _open_runtime(startup, Path(settings.model_path))
            host = self._build_continuity_host(
                settings, store, session, memory_store, remote, l1, l2, local_overlap, handoff,
            )
            self._l1, self._l2, self._host, self._server_lock = l1, l2, host, lease
            self._remote = remote
            self._residency.overlap, self._residency.policy = local_overlap, native_memory_policy
            self._recall_store = memory_store
            startup.callback(self._clear_runtime)
            startup.callback(host.close)
            self._start_delivery()
            startup.pop_all()
            self._schedule_recall_warm(requested=warm_memory)

    def _start_delivery(self):
        if self._async:
            thread = Thread(target=self._deliver_ready, name='akane-finding-delivery', daemon=True)
            thread.start()
            self._delivery_thread = thread

    def _build_continuity_host(self, settings, store, session, memory_store, remote,
                               l1, l2, local_overlap, handoff):
        if self._async:
            policy = ('remote' if remote else 'concurrent_when_admitted' if local_overlap
                      else 'sequential' if handoff else settings.next_runtime)
            l2.scheduler.history = TerminalHistory(store._profile_dir, self._residency, policy)
        if local_overlap and handoff and settings.qualified_local_l2:
            l2.scheduler.maintenance_handoff = partial(self._local_worker_lease, require_overlap=True)
        bounded_reasoning = settings.qualified_local_l2 and settings.deliberate_l2
        limits = production_limits(
            bounded_reasoning=bounded_reasoning, remote_timeout=remote.timeout if remote else None,
            execution_seconds=settings.l2_execution_seconds if self._async and not remote else None,
        )
        executor = remote or NativeBackgroundExecutor(_PROFILE_ID, l2.model, l2.scheduler,
            automatic_limits=limits.worker_limits() if self._auto_delegation else None,
            deliberate=settings.deliberate_l2,
            bounded_reasoning=bounded_reasoning,
            validate_context=partial(check_reasoning_context, store, memory_store))
        return ConversationHost(
            _PROFILE_ID, session.conversation_id, self._interaction(l1.model),
            l1.scheduler, executor, store=store,
            automatic_context=self.policy,
            automatic_delegation=self._auto_delegation, delegation_limits=limits,
            background_scheduler=l2.scheduler, maintenance_model=l1.model if remote else l2.model,
            maintenance_scheduler=l1.scheduler if remote else None,
            asynchronous_delegation=self._async,
            overlap_safe=(local_overlap if handoff else all(
                getattr(runtime.model, 'supports_independent_overlap', False) for runtime in (l1, l2))),
            foreground_guard=(partial(self._residency.guard_foreground, scheduler=l2.scheduler,
                                      synchronize=lambda: self._l1.model.synchronize())
                              if handoff or self._gemma_profile is not None else None),
        )

    def _deliver_ready(self):
        with self._lock:
            if self._closing or self._resetting:
                return
            try:
                sessions = self._store.list_sessions()
            except (OSError, ValueError, ContinuityConflict) as error:
                _LOG.warning('Could not enumerate sessions for finding recovery (%s).', type(error).__name__)
                sessions = (self._host.session,)
            for session in sessions:
                self._host.restore_task_findings(session)
        while True:
            with self._lock:
                if self._closing or self._resetting:
                    return
                job = None
                if (self._active is None and not self._waiting_for_delivery and self._residency.phase == 'ready'
                        and self._host.pending_commit_generation is None):
                    job = self._l2.scheduler.ready_delivery(_PROFILE_ID)
                if job is None:
                    self._lock.wait(0.25)
                    continue
                try:
                    session = self._store.get_session(job.request.conversation_id)
                    if session.created_at != job.request.session_created_at:
                        raise SessionNotFound('The originating session was replaced.')
                except SessionNotFound:
                    with suppress(JobNotFound):
                        self._l2.scheduler.invalidate_result(_PROFILE_ID, job.job_id)
                    continue
                except (OSError, ValueError, ContinuityConflict) as error:
                    _LOG.warning('Could not read the delivery session (%s).', type(error).__name__)
                    with suppress(JobNotFound):
                        self._l2.scheduler.record_delivery_failure(_PROFILE_ID, job.job_id,
                            'The finding is saved. Reopen Akane to retry delivery.')
                    continue
                if self._recall_stop is not None:
                    self._recall_stop.set()
                token = CancellationToken(uuid4(), CancellationSignal('finding_delivery'))
                self._delivery = job.job_id, token
            try:
                self._host.deliver_continuation(session, TaskReference(job.job_id, self._host.runtime_epoch), token)
            except GenerationCancelled:
                pass  # A user turn can preempt a delivery before it commits.
            except Exception as error:
                _LOG.warning('Analytical delivery failed (%s): %s', type(error).__name__, error)
                with suppress(JobNotFound):
                    self._l2.scheduler.record_delivery_failure(_PROFILE_ID, job.job_id,
                        'The finding is saved. Reopen Akane to retry delivery.')
            finally:
                with self._lock:
                    self._delivery = None
                    self._lock.notify_all()

    @property
    def ready(self):
        with self._lock:
            return self._host is not None and not self._closing and not self._resetting

    @property
    def foreground_ready(self):
        with self._lock:
            return self.ready and self._residency.phase == 'ready'

    def _park_foreground(self, cancellation, deadline):
        # The shared condition excludes new turns until residency marks the slot releasing.
        while self._active is not None or self._delivery is not None:
            cancellation.raise_if_cancelled()
            if monotonic() >= deadline:
                raise L2ResourceError('Foreground is still active; the local task could not start.')
            self._lock.wait(0.05)
        cancellation.raise_if_cancelled()
        if self._closing or self._resetting or self._residency.phase != 'ready':
            raise L2ResourceError('The local native slot is unavailable.')
        if self._recall_stop is not None:
            self._recall_stop.set()
        return self._l1.model

    def _detach_foreground(self):
        self._l1 = replace(self._l1, model=None)

    def _install_foreground(self, model):
        if self._closing:
            return False
        interaction = self._interaction(model)
        self._l1 = replace(self._l1, model=model)
        self._host.interaction = interaction
        self._residency.phase = 'ready'
        self._schedule_recall_warm()
        return True

    def _restore_foreground(self, *, retry=False):
        with self._lock:
            if retry and (self._closing or self._resetting or not self._residency.retry_due()):
                return
            if self._closing:
                self._residency.phase = 'stopped'
                return
            self._residency.phase = 'restoring'
        settings = self.settings
        load = partial(_load_gemma, settings.next_l1_model_path, settings.next_l1_context_size,
                       self._native_stop, memory_policy=self._residency.policy, restoring=True,
                       profile=self._gemma_profile)
        self._residency.restore(settings.next_l2_model_path, load, self._install_foreground)

    def _local_worker_lease(self, cancellation, *, require_overlap=False):
        return self._residency.worker_lease(
            self._l2.model, cancellation, foreground_path=self.settings.next_l1_model_path,
            park=self._park_foreground, detach=self._detach_foreground, restore=self._restore_foreground, require_overlap=require_overlap,
        )

    def _runtimes(self):
        return tuple(runtime for runtime in (self._l1, self._l2 if self._l2 is not self._l1 else None)
                     if runtime is not None)

    def _concurrency_status(self, l2):
        if not self.settings.next_l2_concurrent:
            return 'disabled', None
        if self._pair_blocker:
            return 'unsupported_backend', self._pair_blocker
        lease, reason = self._residency.decision
        if lease == 'refused':
            return 'refused', reason
        if lease == 'interrupted':
            return 'resource_interruption', reason
        if lease == 'protected':
            return 'protected_fallback', self._residency.capacity_reason or reason
        if lease == 'blocked' or l2.get('lifecycle_state') in ('loading', 'aborting'):
            return 'waiting_for_admission', None
        if l2.get('last_load_failure'):
            return 'refused', l2['last_load_failure']
        if l2.get('ready') and self._l1 and self._l1.model:
            if _sampling_together(getattr(self._l1.model, 'last_metrics', None),
                                  self._l2.model.generation_metrics()[1]):
                return 'simultaneous_generation', None
            return 'both_resident', None
        if l2.get('pending_jobs'):
            return 'waiting_for_admission', None
        if l2.get('last_unload_reason') in ('resource_pressure', 'foreground_preemption'):
            return 'resource_interruption', l2['last_unload_reason']
        return 'experimental_requested', None

    def runtime_status(self, *, check_remote=False):
        if check_remote:
            with self._lock:
                worker = self._remote
            if worker is not None:
                worker.check_ready()
        with self._lock:
            mode = self.settings.next_runtime
            ready = self.ready

            def describe(role, runtime):
                model = runtime.model if runtime else None
                return {'owner': 'shared' if mode == 'shared' else role, 'ready': ready,
                        'model': model.model_path.name if model else None,
                        'architecture': getattr(model, 'architecture', None),
                        'context_size': model.context_size if model else None}

            l2 = describe('l2', self._l2)
            if self._remote is not None:
                l2.update(backend='remote', ready=ready and self._remote.ready,
                          loaded=None, lifecycle_state='remote',
                          architecture='qwen35' if self._remote.ready else None)
            elif self._l2 is not None and isinstance(self._l2.model, LazyL2):
                l2.update(self._l2.model.snapshot(), lazy=True, **self._l2.scheduler.background_activity())
                l2['ready'] = ready and l2['lifecycle_state'] == 'ready'
            l1 = describe('l1', self._l1)
            if self._gemma_profile is not None:
                l1.update(self._gemma_profile.status())
            if self._qwen_profile is not None:
                l2.update(self._qwen_profile.status())
            if self._l2 is not None and self._l2.scheduler.native_handoff is not None:
                l1.update(ready=self.foreground_ready, loaded=self._l1.model is not None,
                          model=self.settings.next_l1_model_path.name,
                          architecture='gemma4', context_size=self.settings.next_l1_context_size,
                          lifecycle_state=self._residency.phase)
                l2['execution_policy'] = 'concurrent_when_admitted' if self._residency.overlap else 'sequential'
                l2['last_lease_mode'], l2['last_lease_reason'] = self._residency.decision
                l2['pair_eligible'] = self._residency.overlap
                l2['cooperative'] = self._residency.turns is not None
                if not self._residency.overlap:
                    l2['pair_disabled_reason'] = ('explicit_sequential' if not self.settings.next_l2_concurrent
                                                  else self._pair_blocker)
            if mode == 'shared':
                # Both roles describe the very same native owner.
                l1 = l2 = {**l2, 'loaded': ready, 'lifecycle_state': 'ready' if ready else 'unavailable'}
            elif self._l2 is None or self._remote is None and not isinstance(self._l2.model, LazyL2):
                l2.update(loaded=ready, lifecycle_state='ready' if ready else 'unavailable')
            state, reason = self._concurrency_status(l2)
            l2.update(concurrent_requested=self.settings.next_l2_concurrent,
                      experimental_allowed=self._residency.experimental,
                      pair_qualified=self._pair_blocker is None and (
                          self._gemma_profile.embedding, self._gemma_profile.outputs,
                          self._qwen_profile.embedding, self._qwen_profile.outputs) in _QUALIFIED_PAIRS,
                      concurrency_state=state, concurrency_reason=reason)
            maintenance = 'l1' if self._remote else ('l2' if mode == 'independent' else 'shared')
            if self._host and self._host.interaction.permanent and self.policy.segment_exchanges:
                manager = self._host.automatic
                maintenance = 'l2' if manager.scheduler.maintenance_handoff else 'extractive'
                status = manager.status(self._host.session.conversation_id)
                if status.method:
                    maintenance = 'extractive' if status.method == EXTRACTIVE else 'l2'
                    l2['history_method'] = 'extractive' if maintenance == 'extractive' else 'semantic'
                l2['history_fallback'] = status.fallback_reason
                l1['system_tokens'] = len(self._host.interaction._static_prefix)
            if not ready:
                background = 'unavailable'
            elif l2.get('lifecycle_state') in ('loading', 'aborting'):
                background = 'admission_pending'
            elif l2.get('last_load_failure'):
                background = 'load_failed'
            elif l2.get('lazy') and l2['lifecycle_state'] == 'unloaded':
                background = 'admission_required'
            else:
                background = 'available' if l2['ready'] else 'unavailable'
            return {'mode': mode, 'l1': l1, 'l2': l2, 'maintenance_owner': maintenance,
                    'background': background,
                    'instance_id': str(self._host.runtime_epoch) if self._host else None,
                    'prompt_revision': self._host.interaction.prompt_revision if self._host else None}

    def runtime_preferences(self, changes=None, *, reset=False):
        with self._lock:
            result = runtime_preferences(self.preferences, self.settings, changes, reset=reset)
            # Desktop bridges can omit the body of a busy (503) health response.
            if self._residency.decision[0] == 'protected' and self._residency.experimental:
                result['protected_fallback'] = self._residency.capacity_reason
            history = self._l2.scheduler.history if self._l2 else None
            if history is not None:
                result['diagnostics'] = [dict(row) for row in history.rows]
                result['diagnostics_persistent'] = history.writable
            loaded = self._host.interaction.prompt_revision if self._host else None
            on_disk = None
            with suppress(OSError, ValueError):
                compiler = permanent_prompt if self._host and self._host.interaction.permanent else load_l1_prompt
                on_disk = sha256(compiler().encode()).hexdigest()
            result['prompt'] = {'active': loaded, 'on_disk': on_disk}
            return result

    def _select(self, session, *, current=None):
        if self._host is None:
            raise ApplicationBusy("Akane is not ready.")
        if current is None:
            current = self._session(session)
        if current.conversation_id != self._host.session.conversation_id:
            self._host.switch_session(current.conversation_id)
        elif current.created_at != self._host.session.created_at:
            raise JobConflict("Session was deleted and replaced.")
        return current

    def select_session(self, session):
        with self._lock:
            self._idle()
            return self._select(session)

    def _message_rows(self, current, entries):
        turns = []
        for entry in entries:
            message = {"id": str(entry.turn_id), "role": entry.role, "content": entry.text,
                       "timestamp": entry.created_at.isoformat(), "outcome": entry.outcome}
            if entry.role == 'assistant' and entry.outcome == 'completed':
                details = self._inference.get((current.conversation_id, current.created_at, entry.turn_id))
                if details is not None:
                    message['inference'] = details.copy()
            turns.append(message)
        return turns

    def snapshot(self, session="popup", *, include_messages=True, include_runtime=False):
        with self._lock:
            self._available()
            current, entries = self._session(session, with_entries=True)
            view = {"revision": current.revision, "version": len(entries) - current.revision,
                    "session_id": str(current.conversation_id)}
            if include_runtime:
                view["model"] = {"loaded": self.foreground_ready}
                if self._async and self.ready:
                    capability = {"runtime_epoch": str(self._host.runtime_epoch)}
                    if self._remote is None:
                        capability["local_task_context"] = True
                    view["background_tasks"] = capability
            if include_messages:
                view["turns"] = self._message_rows(current, entries)
            if (self._active is None and self._host is not None
                    and self._host.session.conversation_id == current.conversation_id
                    and self._host.session.created_at == current.created_at
                    and (pending := self._host.pending_commit_generation) is not None):
                view['pending_commit'] = str(pending)
            return view

    def messages(self, session="popup"):
        return self.snapshot(session)["turns"]

    def _task_session(self, session):
        self._available()
        if not self._async or self._host is None or len(session) > 200:
            raise JobNotFound('No accepted task in this session.')
        current = self._store.get_session(self._session_uuid(session))
        self._host.restore_task_findings(current)
        return current

    def list_tasks(self, session):
        with self._lock:
            current = self._task_session(session)
            jobs = self._l2.scheduler.detached_jobs(_PROFILE_ID, current.conversation_id, current.created_at)
            owner = self.runtime_status()['l2']
            worker = {'backend': 'remote'} if self._remote else {
                'backend': 'local', 'configured_model': owner['model'], 'residency': owner['lifecycle_state'],
            }
            if self._l2.scheduler.native_handoff is not None:
                worker.update(execution_policy=owner['execution_policy'], foreground=self._residency.phase)
            # Report actual foreground ownership, not merely model residency.
            worker['foreground_busy'] = self._active is not None
            if self._delivery is not None and any(job.job_id == self._delivery[0] for job in jobs):
                worker['delivering_task'] = str(self._delivery[0])
            return {'runtime_epoch': str(self._host.runtime_epoch), 'worker': worker,
                    'tasks': [self._l2.scheduler.task_status(job, remote=bool(self._remote)) for job in jobs]}

    def task(self, session, identifier, *, cancel=False):
        with self._lock:
            current = self._task_session(session)
            job = self._host.scoped_task(current, identifier)
            if cancel and job.status in (TaskState.PENDING, TaskState.LOADING, TaskState.RUNNING):
                self._l2.scheduler.cancel_background(_PROFILE_ID, identifier)
                job = self._host.scoped_task(current, identifier)
            return self._l2.scheduler.task_status(job, remote=bool(self._remote))

    def _replay(self, session, current, record, text, include_messages):
        turn_id = record.turn_id
        receipt, reply = self._host.replay_exchange(current, turn_id, record.use_task, text)
        details = self._remember_inference(current, turn_id,
            'selected_finding' if record.use_task is not None else 'delegated', receipt.task_id)
        result = {'reply': reply, 'outcome': 'completed', 'task': receipt_data(receipt), 'inference': details}
        previous = None
        if include_messages:
            snapshot = self.snapshot(session)
            result.update(messages=snapshot['turns'], revision=snapshot['revision'])
            first = next(index for index, item in enumerate(snapshot['turns']) if item['id'] == str(turn_id))
            previous = snapshot['turns'][:first]
        return ReplayedTurn(turn_id, previous, result)

    def _remember_inference(self, session, turn_id, route, task_id=None):
        details = {'route': route, 'l1_model': self._l1.model.model_path.name}
        if task_id is not None:
            details['task_id'] = str(task_id)
        key = (session.conversation_id, session.created_at, turn_id)
        self._inference[key] = details
        self._inference.move_to_end(key)
        if len(self._inference) > 256:
            self._inference.popitem(last=False)
        return details.copy()

    def _completed_inference(self, active, receipt):
        host = self._host
        request = host.last_request
        if request is None or request.turn_id != active.turn_id:
            return None
        if receipt is not None:
            route = 'selected_finding' if active.use_task is not None else 'delegated'
            task_id = receipt.task_id
        elif host._auto_job_id is not None:
            route, task_id = 'delegated', host._auto_job_id
        elif request.context.attached_results:
            route, task_id = 'selected_finding', request.context.attached_results[0].job_id
        elif request.control_mode in ('plain', 'decision'):
            route = 'direct' if request.control_mode == 'plain' else 'structured_reply'
            task_id = None
        else:
            return None
        return self._remember_inference(host.session, active.turn_id, route, task_id)

    def reserve(self, session, request_id, *, include_messages, text=None, use_task=None, context_turn_id=None):
        self._restore_foreground(retry=True)
        with self._lock:
            self._idle()
            if self._recall_stop is not None:
                self._recall_stop.set()
            if self._residency.phase != 'ready':
                if self._residency.phase in ('releasing', 'background'):
                    self._l2.scheduler.request_foreground_reclaim()
                _LOG.warning('Gemma could not accept foreground inference during lifecycle state %s.', self._residency.phase)
                if self._residency.phase in ('release_failed', 'restore_failed'):
                    raise ForegroundParked('Gemma is unavailable after local analysis. Your message is still a draft.')
                raise ForegroundParked('Gemma pauses during local analysis. Send your draft when Gemma is ready.')
            if context_turn_id is not None and (not self._async or self._remote is not None or use_task is not None):
                raise ValueError('Earlier-message context is available for new local asynchronous work.')
            current, entries = (self._session(session, with_entries=True)
                                if (include_messages or context_turn_id is not None) and self._host is not None
                                else (None, ()))
            current = self._select(session, current=current)
            support = self._host.earlier_source(entries, context_turn_id) if context_turn_id is not None else None
            try:
                self._host.require_inference_ready()
            except InferenceDraining as error:
                raise ApplicationBusy(str(error)) from error
            requests = None
            key = (current.conversation_id, current.created_at)
            if self._auto_delegation and request_id:
                requests = self._request_ids.get(key, OrderedDict())
                if request_id in requests:
                    if self._async and text is not None:
                        previous_request = requests[request_id]
                        if previous_request.use_task != use_task or previous_request.context_turn_id != context_turn_id:
                            raise JobConflict('This request ID used a different task selection or attachment.')
                        return self._replay(session, current, requests[request_id], text, include_messages)
                    raise JobConflict('This request ID has already been admitted for this session.')
            if use_task is not None:
                self._host.require_ready_task(current, use_task)
            previous = self._message_rows(current, entries) if include_messages else None
            operation = self._memory_edit[1] if self._memory_edit and self._memory_edit[0] == key else None
            active = ActiveTurn(session, request_id, self._owner.begin(uuid4()), previous, use_task, operation, support)
            self._active = active
            if self._residency.turns:
                self._residency.turns.request(True)
            if requests is not None:
                requests[request_id] = _RequestRecord(active.turn_id, use_task, context_turn_id)
                if len(requests) > 128:
                    requests.popitem(last=False)
                self._request_ids[key] = requests
                self._request_ids.move_to_end(key)
                if len(self._request_ids) > 32:
                    self._request_ids.popitem(last=False)
            return active

    def run_turn(self, active, text, *, skip_memory, on_delta):
        if isinstance(active, ReplayedTurn):
            on_delta(active.result['reply'])
            return active.result
        pieces = []
        outcome, error = "failed", None
        receipt = None
        try:
            with closing(self._host.stream(text, cancellation=active.token, skip_memory=skip_memory,
                                           use_task=active.use_task, memory_operation=active.memory_operation,
                                           **({'task_support': active.task_support} if active.task_support else {}))) as events:
                for event in events:
                    if event.kind == "reply_text_delta":
                        pieces.append(event.text)
                        on_delta(event.text)
                    elif event.kind == "reply_completed":
                        outcome = "completed"
                        receipt = event.task
                    elif event.kind == "reply_cancelled":
                        outcome = "cancelled"
                    elif event.kind == "reply_failed":
                        error = event.message
            result = {"reply": "".join(pieces), "outcome": outcome}
            if receipt is not None:
                result['task'] = receipt_data(receipt)
            if error:
                result["error"] = error
            with self._lock:
                if outcome == 'completed':
                    details = self._completed_inference(active, receipt)
                    if details is not None:
                        result['inference'] = details
                if active.previous is not None and not self._closing:
                    snapshot = self.snapshot(active.session)
                    result.update(messages=snapshot["turns"], revision=snapshot["revision"])
            return result
        except GenerationCancelled:
            return {"reply": "".join(pieces), "outcome": "cancelled"}
        finally:
            with self._lock:
                try:
                    # An editor action during streaming may have replaced the observation.
                    if (outcome == 'completed' and not skip_memory and self._memory_edit
                            and active.memory_operation is self._memory_edit[1]):
                        self._memory_edit = None
                    metrics = self._host.delegation_metrics() if self._auto_delegation and self.settings.timing_enabled else None
                finally:
                    self._owner.finish(active.token.turn_id)
                    self._active = None
                    if self._residency.turns:
                        self._residency.turns.request(False)
                    self._schedule_recall_warm()
                    self._lock.notify_all()
            if metrics is not None:
                with suppress(OSError):
                    print('Akane delegation', metrics, flush=True)

    def cancel(self, session, *, request_id="", generation_id="", origin="user_cancel"):
        with self._lock:
            active = self._active
            if (active is None or active.session != session
                    or request_id and request_id != active.request_id
                    or generation_id and generation_id != str(active.token.turn_id)
                    or self._host.accepted_turn == active.turn_id):
                return False
            self._owner.cancel(active.token.turn_id, origin=origin)
            self._host.cancel_turn(active.token.turn_id)
            return True

    def begin_shutdown(self):
        with self._lock:
            if self._closing:
                return
            self._closing = True
            self._native_stop.set()
            if self._recall_stop is not None:
                self._recall_stop.set()
            if self._delivery is not None:
                self._delivery[1]._signal.set('shutdown')
            self._lock.notify_all()
            if self._active is not None:
                self.cancel(self._active.session, origin="shutdown")
            for runtime in self._runtimes():
                runtime.scheduler.request_shutdown()

    def forget_all_memory(self):
        """Drain old owners and replace continuity without reloading resident weights."""
        # Serialize with close(): shutdown may signal us concurrently, but cannot
        # dispose of the owners or descriptors while this operation holds the lock.
        with self._close_lock, ExitStack() as held:
            with self._lock:
                self._available()
                default = next_data_directory(self.settings.project_root)
                if (not validate_storage_path(self.settings.project_root, default)
                        or self.root != default or self._store is None):
                    raise ValueError('Full reset is available only for the default local memory store.')
                if self._server_lock is None or self._host is None:
                    raise ApplicationBusy('Akane must be running before resetting memory.')
                if self._active is not None or self._residency.phase != 'ready':
                    return {'memory_reset': False, 'reset_started': False,
                            'error': 'A reply or native model handoff is active. Try again when Akane is ready.'}
                directory, lease = self._store.hold_reset(held, self.settings.project_root, default, self._server_lock)
                old_host = self._host
                old_l1, old_l2 = self._l1, self._l2
                runtimes = self._runtimes()
                # Prevent any new reply, memory edit, recovery or delivery from
                # acquiring authority before the old generation has drained.
                self._resetting = True
                recall, delivery = self._recall_timer, self._delivery_thread
            try:
                with self._lock:
                    if self._recall_stop is not None:
                        self._recall_stop.set()
                    if recall is not None:
                        recall.cancel()
                    if self._delivery is not None:
                        self._delivery[1]._signal.set('memory_reset')
                    for runtime in runtimes:
                        runtime.scheduler.request_shutdown()
                    self._lock.notify_all()
                # Never join threads while holding the companion condition.
                if recall is not None:
                    recall.join()
                if delivery is not None:
                    delivery.join()
                old_host.close()
                for runtime in runtimes:
                    runtime.scheduler.shutdown()
                # A scheduler shutdown may unload the lazy L2 owner. Eager
                # owners retain their weights and lose their old logical context.
                for runtime in runtimes:
                    model = runtime.model
                    if model is not None and not isinstance(model, LazyL2):
                        model.clear_conversation_context()
                with self._lock:
                    self._host = None
                    self._delivery_thread = None
                    self._recall_timer = self._recall_stop = self._recall_store = None
                    self._recall_pending = False
                    self._owner = TurnCancellationOwner()
                    self._request_ids.clear()
                    self._inference.clear()
                    self._memory_edit = None
                    self._residency.baseline = None
                    self._close_store()
                    if self._closing:
                        raise ApplicationBusy('Akane is shutting down.')
                # The original server lease is still held. Old stores, workers,
                # sessions, jobs and prompt caches are no longer usable.
                reset_profile(directory, lease, default)
                with self._lock:
                    if self._closing:
                        raise ApplicationBusy('Akane is shutting down.')
                    store = self._ensure_store()
                    session = self._session('popup')
                    memory_store = JSONMemoryStore(store, validate=False)
                    def renew(runtime):
                        previous = runtime.scheduler
                        return replace(runtime, scheduler=InferenceScheduler(
                            prioritize_tasks=previous._prioritize_tasks,
                            lazy_l2=previous._lazy_l2,
                            native_handoff=previous.native_handoff,
                        ))
                    self._l1 = renew(old_l1)
                    self._l2 = self._l1 if old_l2 is old_l1 else renew(old_l2)
                    self._recall_store = memory_store
                    self._host = self._build_continuity_host(
                        self.settings, store, session, memory_store, self._remote,
                        self._l1, self._l2, self._residency.overlap, self._l2.scheduler.native_handoff,
                    )
                    self._start_delivery()
                    self._resetting = False
                    self._lock.notify_all()
                return {'memory_reset': True, 'restart_required': False}
            except BaseException:
                # A partial reset cannot safely resume the old context. Keep
                # admission closed and let the normal shutdown path clean up.
                self.begin_shutdown()
                raise

    def reset(self, session="popup", *, forget=False):
        if forget:
            raise ValueError('Use Akane Settings > Memory > Delete all memory.')
        with self._lock:
            self._idle()
            store = self._ensure_store()
            current = self._session(session)
            active = self._host is not None and current.conversation_id == self._host.session.conversation_id
            if active:
                self._host.unattach()  # Also refuses to discard a pending commit.
                self._host.automatic.cancel()
            store.delete_session(current.conversation_id, expected_revision=current.revision)
            replacement = store.create_session(current.conversation_id)
            if active:
                self._host.switch_session(replacement.conversation_id)

    def retry_commit(self, session, *, generation_id=''):
        with self._lock:
            self._idle()
            if generation_id and (self._host is None
                    or self._host.session.conversation_id != self._session_uuid(session)
                    or str(self._host.pending_commit_generation or '') != generation_id):
                raise JobConflict('No matching exchange commit is pending for this session.')
            current = self._select(session)
            receipt = self._host.retry_commit()
            if receipt is not None:
                route = 'selected_finding' if receipt.status == 'consumed' else 'delegated'
                self._remember_inference(current, self._host.accepted_turn, route, receipt.task_id)
            return self.snapshot(session)

    def optional_context_status(self, session):
        with self._lock:
            if self._active is None and self._host and self._host.session.conversation_id == self._session_uuid(session):
                return self._host.automatic_status()
            return None

    def submit_job(self, session, task, source_turn_id=None):
        with self._lock:
            self._idle()
            if self._remote is not None:
                raise ValueError('Remote L2 accepts only automatic detached tasks.')
            self._select(session)
            try:
                job = self._host.submit(task, source_turn_id=source_turn_id)
            except InferenceDraining as error:
                raise ApplicationBusy(str(error)) from error
            return job.manual_data()

    def job(self, session, job_id, action=None):
        with self._lock:
            self._available()
            if self._host is None:
                raise ApplicationBusy("Akane is not ready.")
            current = self._store.get_session(self._session_uuid(session))
            job = self._host.status(job_id, manual_session=current)
            if action is not None:
                self._idle()
                self._select(session)
                if action == "attach":
                    self._host.attach(job_id)
                else:
                    self._host.cancel(job_id)
                job = self._host.status(job_id)
            result = self._l2.scheduler.get_result(_PROFILE_ID, job_id)
            return {**job.manual_data(), "invalidated": job.invalidated,
                    "error": result.error if result else None,
                    "findings": result.payload.findings if result and result.payload and not job.invalidated else ()}

    def unattach(self, session):
        with self._lock:
            self._idle()
            self._select(session)
            self._host.unattach()

    def memories(self, *, include_evidence=False, proposals=False):
        with self._lock:
            self._available()
            return JSONMemoryStore(self._ensure_store()).editor_rows(proposals=proposals, include_evidence=include_evidence)

    def pending_memory_count(self):
        with self._lock:
            self._available()
            return JSONMemoryStore.pending_count(self._ensure_store())

    def stage_memory(self, draft):
        with self._lock:
            self._available()
            store = JSONMemoryStore(self._ensure_store())
            session_id = self._session_uuid(draft.get('session_id') or 'popup')
            store.stage(session_id, ((UUID(str(draft["source_turn_id"])), draft.get("text", ""),
                                      memory_details(draft.get("details"))),))
            return store.editor_rows(proposals=True)

    def review_memory(self, memory_id, *, approved=None, reject=False, details=None):
        with self._lock:
            self._available()
            store = JSONMemoryStore(self._ensure_store())
            identifier = UUID(str(memory_id))
            if reject:
                store.reject_proposal(identifier)
            else:
                if approved is not True:
                    raise PermissionError("Explicit memory approval is required.")
                record = store.approve_proposal(identifier, approval=MemoryApproval(
                    _PROFILE_ID, identifier, "admit", datetime.now(timezone.utc), True,
                ), expected_revision=store.list_active().revision, details=memory_details(details))
                if record.source and record.status == 'active':
                    source = record.source
                    self._memory_edit = ((source.session_id, source.session_created_at),
                                         MemoryOperation('save', 'committed'))
                    self._schedule_recall_warm(requested=True)
            return store.editor_rows(proposals=True)

    def edit_memory(self, memory_id=None, proposal=None, delete=False, clear=False):
        with self._lock:
            self._available()
            store = JSONMemoryStore(self._ensure_store())

            def approval(identifier, action):
                return MemoryApproval(_PROFILE_ID, identifier, action, datetime.now(timezone.utc), True)

            if clear or delete:
                self._memory_edit = None
                snapshot = store.list_active()
                ids = [row.memory_id for row in snapshot.records] if clear else [UUID(str(memory_id))]
                revision = snapshot.revision
                for identifier in ids:
                    revision = store.delete(identifier, approval=approval(identifier, "delete"),
                                            expected_revision=revision)
            elif proposal is not None:
                action = 'save' if memory_id is None else 'correct'
                session_id = self._session_uuid(proposal.get('session_id') or 'popup')
                if proposal.get("confirmed") is not True:
                    try:
                        session = self._store.get_session(session_id)
                    except (SessionNotFound, OSError):
                        pass
                    else:
                        self._memory_edit = ((session_id, session.created_at), MemoryOperation(action, 'approval_required'))
                    raise PermissionError("Explicit memory approval is required.")
                candidate = store.propose(
                    session_id,
                    UUID(str(proposal["source_turn_id"])), proposal.get("text", ""),
                    details=memory_details(proposal.get("details")),
                )
                key = (session_id, candidate.source.session_created_at)
                try:
                    revision = store.list_active().revision
                    if memory_id is None:
                        store.approve(candidate, approval=approval(candidate.memory_id, "admit"),
                                      expected_revision=revision)
                    else:
                        store.supersede(UUID(memory_id), candidate,
                                        approval=approval(candidate.memory_id, "supersede"), expected_revision=revision)
                except (OSError, ContinuityConflict):
                    self._memory_edit = (key, MemoryOperation(action, 'write_unconfirmed'))
                    raise
                self._memory_edit = (key, MemoryOperation(action, 'committed'))
            if clear or delete or proposal is not None:
                self._schedule_recall_warm(requested=True)
            return store.editor_rows()

    def close(self):
        self.begin_shutdown()
        with self._close_lock, ExitStack() as cleanup:
            cleanup.callback(self._clear_runtime)
            with self._lock:
                self._lock.wait_for(lambda: self._active is None and self._delivery is None
                                    and self._residency.phase != 'restoring')
                if self._server_lock is not None:
                    cleanup.callback(os.close, self._server_lock)
                    self._server_lock = None
                cleanup.callback(self._close_store)
                if self._recall_timer is not None:
                    self._recall_timer.cancel()
                    cleanup.callback(self._recall_timer.join)
                if self._delivery_thread is not None:
                    cleanup.callback(self._delivery_thread.join)
                cleanup.callback(self._close_native_models)
                for runtime in self._runtimes():
                    cleanup.callback(runtime.scheduler.shutdown)
                if self._host is not None:
                    cleanup.callback(self._host.close)
            # Release the application lock before joining the L2 worker.

    def _close_native_models(self):
        with ExitStack() as models:
            for runtime in self._runtimes():
                if runtime.model is not None and not isinstance(runtime.model, LazyL2):
                    models.callback(runtime.model.close)

    def _clear_runtime(self):
        with self._lock:
            self._host = self._l1 = self._l2 = self._server_lock = None
            self._remote = None
            self._recall_store = None
