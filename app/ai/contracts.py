"""Immutable messages crossing layer boundaries; no runtime or backend imports."""

from dataclasses import dataclass, field
from hashlib import sha256
from datetime import date, datetime
from typing import TYPE_CHECKING, Literal, TypeAlias
from uuid import UUID

from .inference.cancellation import CancellationCause, CancellationToken

if TYPE_CHECKING:
    from .memory.context import L3Projection


__all__ = [
    "InteractionRequest", "InteractionEvent", "DelegationRequest",
    "DelegationResult", "ConversationContext", "ContextSnapshot",
    "CancellationToken", "HistoryEntry", "ContextRecord", "SourceAttribution",
    "Profile", "ConversationSession",
    "GenerationInfo",
    "AttachedResult",
]


@dataclass(frozen=True, slots=True)
class SourceAttribution:
    owner: Literal["user", "l1", "l2", "l3", "external"]
    source_id: str
    uri: str | None = None


@dataclass(frozen=True, slots=True)
class DirectDecision:
    text: str


@dataclass(frozen=True, slots=True)
class DelegateDecision:
    task: str | None
    context_refs: tuple[str, ...]
    scope: str = 'provided-information'


@dataclass(frozen=True, slots=True)
class UserTextReceived:
    turn_id: UUID
    text: str
    kind: Literal["user_text_received"] = field(default="user_text_received", init=False)


@dataclass(frozen=True, slots=True)
class ReplyStarted:
    turn_id: UUID
    kind: Literal["reply_started"] = field(default="reply_started", init=False)
    owner: Literal["l1"] = field(default="l1", init=False)


@dataclass(frozen=True, slots=True)
class ReplyTextDelta:
    turn_id: UUID
    text: str
    sources: tuple[SourceAttribution, ...] = ()
    kind: Literal["reply_text_delta"] = field(default="reply_text_delta", init=False)
    owner: Literal["l1"] = field(default="l1", init=False)


@dataclass(frozen=True, slots=True)
class TaskReceipt:
    task_id: UUID
    originating_turn_id: UUID
    runtime_epoch: UUID
    status: str
    status_version: int = 1


@dataclass(frozen=True, slots=True)
class ReplyCompleted:
    turn_id: UUID
    task: TaskReceipt | None = None
    kind: Literal["reply_completed"] = field(default="reply_completed", init=False)
    owner: Literal["l1"] = field(default="l1", init=False)


@dataclass(frozen=True, slots=True)
class ReplyCancelled:
    turn_id: UUID
    kind: Literal["reply_cancelled"] = field(default="reply_cancelled", init=False)
    owner: Literal["l1"] = field(default="l1", init=False)


@dataclass(frozen=True, slots=True)
class ReplyFailed:
    turn_id: UUID
    message: str
    kind: Literal["reply_failed"] = field(default="reply_failed", init=False)
    owner: Literal["l1"] = field(default="l1", init=False)


@dataclass(frozen=True, slots=True)
class ReplyDelegated:
    """Internal L1 control event; host consumes it, never conversational speech."""
    turn_id: UUID
    decision: DelegateDecision
    kind: Literal['reply_delegated'] = field(default='reply_delegated', init=False)
    owner: Literal['l1'] = field(default='l1', init=False)


InteractionEvent: TypeAlias = (
    ReplyStarted
    | ReplyTextDelta
    | ReplyCompleted
    | ReplyCancelled
    | ReplyFailed
    | ReplyDelegated
)

ConversationEvent: TypeAlias = UserTextReceived | InteractionEvent


@dataclass(frozen=True, slots=True)
class Profile:
    profile_id: UUID
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ConversationSession:
    conversation_id: UUID
    profile_id: UUID
    created_at: datetime
    revision: int = 0


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    turn_id: UUID
    role: Literal["user", "assistant"]
    text: str
    outcome: Literal["completed", "cancelled", "failed"] = "completed"
    created_at: datetime | None = None
    profile_id: UUID | None = None
    conversation_id: UUID | None = None
    attribution: SourceAttribution | None = None

    def __post_init__(self) -> None:
        if self.role not in ("user", "assistant"):
            raise ValueError("History roles must be user or assistant.")
        if self.outcome not in ("completed", "cancelled", "failed"):
            raise ValueError("Unknown history outcome.")
        if self.role == "user" and self.outcome != "completed":
            raise ValueError("Only assistant replies have generation outcomes.")
        if self.created_at is not None and self.created_at.utcoffset() is None:
            raise ValueError("History timestamps must include a timezone.")
        if self.attribution is not None:
            expected_owner = "user" if self.role == "user" else "l1"
            if self.attribution.owner != expected_owner or not self.attribution.source_id:
                raise ValueError("History attribution must preserve the speaker's ownership.")

    @property
    def source(self) -> SourceAttribution:
        if self.attribution is not None:
            return self.attribution
        source_id = f"{self.turn_id}:{self.role}"
        if self.profile_id is not None and self.conversation_id is not None:
            source_id = f"{self.profile_id}:{self.conversation_id}:{source_id}"
        return SourceAttribution(
            "user" if self.role == "user" else "l1",
            source_id,
        )


@dataclass(frozen=True, slots=True)
class ContextRecord:
    """A memory, summary, or finding with its supporting sources retained."""

    text: str
    sources: tuple[SourceAttribution, ...]

    def __post_init__(self) -> None:
        if not self.sources:
            raise ValueError("Context records require source attribution.")


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    """L3's bounded read view; never contains the pending interaction turn."""

    conversation_id: UUID
    revision: int = 0
    recent: tuple[HistoryEntry, ...] = ()
    memories: tuple[ContextRecord, ...] = ()
    summary: ContextRecord | None = None
    summary_turn_ids: tuple[UUID, ...] = ()
    owner: Literal["l3"] = field(default="l3", init=False)
    profile_id: UUID | None = None

    def __post_init__(self) -> None:
        if self.revision < 0:
            raise ValueError("Snapshot revision cannot be negative.")
        if (self.summary is None) != (not self.summary_turn_ids):
            raise ValueError("A summary and its covered turn IDs must appear together.")
        if set(self.summary_turn_ids) & {entry.turn_id for entry in self.recent}:
            raise ValueError("Summary coverage must not overlap recent history.")
        for entry in self.recent:
            if entry.conversation_id not in (None, self.conversation_id):
                raise ValueError("Snapshot history belongs to another session.")
            if self.profile_id is not None and entry.profile_id not in (None, self.profile_id):
                raise ValueError("Snapshot history belongs to another profile.")


@dataclass(frozen=True, slots=True)
class DetachedBinding:
    runtime_epoch: UUID
    source_sha256: str
    context_sources: tuple[SourceAttribution, ...] = ()

    def __post_init__(self) -> None:
        dialogue = self.context_sources
        if dialogue and dialogue[-1].owner == 'l2':
            prior = dialogue[-1]
            task_id = UUID(prior.source_id.removeprefix('model-generated:'))
            if (prior.source_id != f'model-generated:{task_id}'
                    or prior.uri is not None and not prior.uri.startswith('urn:akane:history:')):
                raise ValueError('Invalid prior finding identity.')
            dialogue = dialogue[:-1]
        if (len(dialogue) > 6 or len(set(dialogue)) != len(dialogue)
                or any(source.owner not in ('user', 'l1') or not source.source_id for source in dialogue)):
            raise ValueError('Invalid detached context provenance.')


@dataclass(frozen=True, slots=True)
class ReasoningMemory:
    memory_id: UUID
    record: ContextRecord
    framing: str | None
    stated_on: date | None = None
    event_date: date | None = None

    @classmethod
    def from_record(cls, memory):
        return cls(memory.memory_id, ContextRecord(memory.content, (memory.source.attribution,)),
                   memory.details.framing if memory.details else None, memory.source.turn_created_at.date(),
                   memory.details.event_date if memory.details else None)


@dataclass(frozen=True, slots=True)
class HistoricalAnalysis:
    task_id: UUID
    task: str
    finding: ContextRecord
    origin: SourceAttribution | None = None

    @property
    def source(self):
        return self.origin or self.finding.sources[0]

    @property
    def size(self):
        return len(self.task) + len(self.finding.text)

    def evidence(self, *, include_task=True):
        data = {'label': 'Earlier unverified model analysis. May be wrong or outdated. Current constraints take precedence.',
                'conclusion': self.finding.text}
        if include_task:
            data['earlier_request'] = self.task
        return data


def historical_dialogue(records):
    return {'label': 'Earlier conversations. Unverified quotes, possibly outdated. Current request takes precedence.',
            'messages': [dict(speaker='user' if r.sources[0].owner == 'user' else 'assistant', text=r.text)
                         for r in records]}


@dataclass(frozen=True, slots=True)
class ReasoningContext:
    """Optional evidence, ordered exactly as recorded by the worker."""

    recent: tuple[ContextRecord, ...] = ()
    memories: tuple[ReasoningMemory, ...] = ()
    analysis: HistoricalAnalysis | None = None
    history: tuple[ContextRecord, ...] = ()

    def __post_init__(self) -> None:
        records = (*self.recent, *(memory.record for memory in self.memories), *self.history)
        size = sum(len(record.text) for record in records)
        if self.analysis:
            size += self.analysis.size
            original = SourceAttribution('l2', f'model-generated:{self.analysis.task_id}')
            if (self.analysis.finding.sources[0] != original or self.analysis.source.owner != 'l2'
                    or self.analysis.source.source_id != original.source_id):
                raise ValueError('Historical analysis requires the original model source.')
        if (len(self.recent) + len(self.history) > 4 or len(self.memories) > 2 or size > 1000
                or any(not record.text.strip() or len(record.sources) != 1
                       or record.sources[0].owner not in ('user', 'l1') for record in records)
                or any(not (r.sources[0].uri or '').startswith('urn:akane:history:') for r in self.history)
                or any(memory.record.sources[0].owner != 'user' for memory in self.memories)
                or len(set(self.sources)) != len(records) + int(self.analysis is not None)):
            raise ValueError('Reasoning context exceeds its source or size allowance.')

    def evidence(self, task):
        """Compact input shared by worker fitting and source-bound delivery."""
        data = {}
        if self.recent:
            data['recent_dialogue'] = [dict(speaker='user' if record.sources[0].owner == 'user' else 'assistant',
                                            text=record.text) for record in self.recent]
        if self.memories:
            data['approved_memories'] = []
            for memory in self.memories:
                quote = dict(text=memory.record.text, framing=memory.framing)
                if memory.stated_on is not None:
                    quote['stated_on'] = memory.stated_on.isoformat()
                if memory.event_date is not None:
                    quote['event_date'] = memory.event_date.isoformat()
                data['approved_memories'].append(quote)
        if self.history:
            data['earlier_conversations'] = historical_dialogue(self.history)
        if self.analysis:
            data['historical_analysis'] = self.analysis.evidence(include_task=self.analysis.task != task)
        # Authority and attribution remain on the request and the finding.
        return data

    @property
    def sources(self) -> tuple[SourceAttribution, ...]:
        records = (*self.recent, *(memory.record for memory in self.memories), *self.history)
        sources = tuple(record.sources[0] for record in records)
        return (*sources, self.analysis.source) if self.analysis else sources


@dataclass(frozen=True, slots=True)
class TaskReference:
    task_id: UUID
    runtime_epoch: UUID


@dataclass(frozen=True, slots=True)
class DeliveryClaim:
    task: TaskReference
    pin_id: UUID
    profile_id: UUID
    conversation_id: UUID
    session_created_at: datetime
    target_turn_id: UUID
    expected_revision: int
    source_sha256: str
    finding_sha256: str


@dataclass(frozen=True, slots=True)
class DelegationRequest:
    """An explicit L1 task; L2 cannot create independent goals."""

    request_id: UUID
    conversation_id: UUID
    turn_id: UUID
    task: str
    snapshot: ContextSnapshot | None = None
    owner: Literal["l1"] = field(default="l1", init=False)
    source_context: tuple[ContextRecord, ...] = ()
    session_created_at: datetime | None = None
    source_turn_id: UUID | None = None
    delivery_turn_id: UUID | None = None
    detached: DetachedBinding | None = None
    reasoning_context: ReasoningContext = ReasoningContext()

    def __post_init__(self) -> None:
        if self.snapshot is not None:
            if self.snapshot.conversation_id != self.conversation_id:
                raise ValueError("Delegation snapshot belongs to another conversation.")
        if self.detached is not None:
            expected = ContextRecord(self.task, (SourceAttribution('user', f'{self.turn_id}:user'),))
            if (self.delivery_turn_id is not None or self.source_turn_id != self.turn_id
                    or self.request_id != self.turn_id or self.session_created_at is None
                    or self.snapshot is None or self.snapshot.profile_id is None
                    or self.snapshot != ContextSnapshot(self.conversation_id, self.snapshot.revision,
                                                        profile_id=self.snapshot.profile_id)
                    or not 1 <= len(self.source_context) <= 2 or self.source_context[0] != expected
                    or self.detached.source_sha256 != sha256(self.task.encode()).hexdigest()):
                raise ValueError('Detached work requires the exact authorized user source and a metadata-only anchor.')
            if self.supporting_source is not None and user_source_turn(self.supporting_source) == self.turn_id:
                raise ValueError('Supporting context must be from an earlier user turn.')
            if self.reasoning_context.sources and self.reasoning_context.sources != self.detached.context_sources:
                raise ValueError('Detached work must bind the exact supplemental source identities.')

    @property
    def supporting_source(self) -> ContextRecord | None:
        return self.source_context[1] if len(self.source_context) == 2 else None

    @property
    def automatic(self) -> bool:
        return self.delivery_turn_id is not None or self.detached is not None

    @property
    def evidence_sources(self) -> tuple[SourceAttribution, ...]:
        return (*(source for record in self.source_context for source in record.sources),
                *(self.detached.context_sources if self.detached else ()))


def required_finding_sources(request: DelegationRequest) -> tuple[SourceAttribution, ...]:
    return (SourceAttribution('l2', f'model-generated:{request.request_id}'),
            *(source for record in request.source_context for source in record.sources))


def user_source_turn(record: ContextRecord) -> UUID:
    if (not 0 < len(record.text) <= 1200 or not record.text.strip() or len(record.sources) != 1
            or record.sources[0].owner != 'user' or record.sources[0].uri is not None):
        raise ValueError('Supporting context must be one bounded user statement.')
    *identity, role = record.sources[0].source_id.split(':')
    if len(identity) not in (1, 3) or role != 'user':
        raise ValueError('Supporting context must identify its exact user turn.')
    identifiers = tuple(UUID(part) for part in identity)
    if [str(value) for value in identifiers] != identity:
        raise ValueError('Supporting context must use canonical source IDs.')
    return identifiers[-1]


@dataclass(frozen=True, slots=True)
class GenerationInfo:
    """Measured generation metadata, not evidence that model claims are true."""

    prompt_tokens: int
    sampled_tokens: int | None
    completion_tokens: int | None
    started_monotonic: float
    finished_monotonic: float
    first_token_monotonic: float | None = None
    last_checkpoint_monotonic: float | None = None
    generator_exit_monotonic: float | None = None
    finish_reason: str | None = None


@dataclass(frozen=True, slots=True)
class DelegationResult:
    """L2 work data, never an assistant message or an identity instruction."""

    request_id: UUID
    conversation_id: UUID
    turn_id: UUID
    status: Literal["completed", "cancelled", "failed"]
    findings: tuple[ContextRecord, ...] = ()
    error: str | None = None
    owner: Literal["l2"] = field(default="l2", init=False)
    generation: GenerationInfo | None = None
    cancellation_cause: CancellationCause | None = None

    def __post_init__(self) -> None:
        if self.status != "completed" and self.findings:
            raise ValueError("Cancelled or failed work cannot publish findings.")
        if (self.status == "failed") != (self.error is not None):
            raise ValueError("Only failed work must carry an error.")
        if self.status == "completed" and self.cancellation_cause is not None:
            raise ValueError("Completed work cannot have a cancellation cause.")

    @property
    def source(self) -> SourceAttribution:
        return SourceAttribution("l2", str(self.request_id))


@dataclass(frozen=True, slots=True)
class TaskStatus:
    state: str
    label: str
    cancellation_stage: Literal['while queued', 'after worker dispatch began'] | None = None
    origin_turn: UUID | None = None
    failure_cause: Literal['local worker unavailable', 'execution deadline elapsed', 'unknown'] | None = None
    repeats_request: bool = False


@dataclass(frozen=True, slots=True)
class MemoryOperation:
    """An observed editor outcome. It carries no memory text or approval authority."""

    action: Literal['save', 'correct']
    outcome: Literal['committed', 'approval_required', 'write_unconfirmed']


@dataclass(frozen=True, slots=True)
class ConversationContext:
    """Optional L3 history and L2 data; an empty value is fully valid."""

    snapshot: ContextSnapshot | None = None
    delegation_results: tuple[DelegationResult, ...] = ()
    attached_results: tuple["AttachedResult", ...] = ()
    l3_projection: "L3Projection | None" = None
    delegation_failure: ContextRecord | None = None
    task_statuses: tuple[TaskStatus, ...] = ()
    memory_operation: MemoryOperation | None = None
    task_support: ContextRecord | None = None


def matches_request(request: DelegationRequest, result: DelegationResult) -> bool:
    return (result.request_id, result.conversation_id, result.turn_id) == (
        request.request_id, request.conversation_id, request.turn_id,
    )


@dataclass(frozen=True, slots=True)
class AttachedResult:
    """An explicit one-turn delivery envelope, never a dialogue message."""

    job_id: UUID
    profile_id: UUID
    request: DelegationRequest
    result: DelegationResult
    created_at: datetime
    completed_at: datetime
    target_turn_id: UUID
    claim: DeliveryClaim | None = None

    def __post_init__(self) -> None:
        if (self.request.detached is None) != (self.claim is None):
            raise ValueError('A detached attachment requires its delivery claim.')
        if self.claim is not None and (
                self.claim.task != TaskReference(self.job_id, self.request.detached.runtime_epoch)
                or self.claim.profile_id != self.profile_id or self.claim.conversation_id != self.request.conversation_id
                or self.claim.session_created_at != self.request.session_created_at
                or self.claim.target_turn_id != self.target_turn_id
                or self.claim.source_sha256 != self.request.detached.source_sha256):
            raise ValueError('Attachment does not match its delivery claim.')
        if self.request.delivery_turn_id not in (None, self.target_turn_id):
            raise ValueError("Automatic findings are bound to one originating interaction.")
        if self.result.status != "completed" or not self.result.findings:
            raise ValueError("Only nonempty completed findings may be attached.")
        if not matches_request(self.request, self.result):
            raise ValueError("Attachment result does not match its delegated request.")
        if self.created_at.utcoffset() is None or self.completed_at.utcoffset() is None:
            raise ValueError("Attachment timestamps must include a timezone.")


@dataclass(frozen=True, slots=True)
class InteractionRequest:
    conversation_id: UUID
    turn_id: UUID
    text: str
    context: ConversationContext = field(default_factory=ConversationContext)
    control_mode: Literal["plain", "decision", "final"] = "plain"
    acknowledge_work: bool = False
    continuation: bool = False

    def __post_init__(self):
        if self.control_mode not in ("plain", "decision", "final"):
            raise ValueError("Unknown interaction control mode.")
        if self.continuation and (self.control_mode == 'decision' or len(self.context.attached_results) != 1
                                  or self.context.attached_results[0].claim is None):
            raise ValueError('A continuation requires one authorized completed finding.')
        if self.acknowledge_work and (self.control_mode != 'final' or self.context.attached_results
                                     or self.context.delegation_results or self.context.delegation_failure):
            raise ValueError('Acknowledgment requires a final-only pass without findings.')

    @property
    def source(self) -> SourceAttribution:
        return SourceAttribution("user", f"{self.turn_id}:user")
