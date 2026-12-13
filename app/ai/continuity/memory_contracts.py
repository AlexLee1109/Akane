"""Immutable L3 memory records and review contracts."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal
from uuid import UUID

from ..provenance import SourceAttribution


@dataclass(frozen=True, slots=True)
class MemorySource:
    session_id: UUID
    session_created_at: datetime
    turn_id: UUID
    turn_created_at: datetime
    start: int
    end: int
    attribution: SourceAttribution
    role: Literal["user"] = "user"


@dataclass(frozen=True, slots=True)
class MemoryDetails:
    kind: Literal["episode", "semantic"]
    framing: Literal["statement", "discussion", "imagined", "planned", "reported", "cancelled"] = "statement"
    event_date: date | None = None
    topics: tuple[str, ...] = ()
    relationship: Literal["correction", "change"] | None = None

    def __post_init__(self):
        if self.kind not in ("episode", "semantic") or self.framing not in (
            "statement", "discussion", "imagined", "planned", "reported", "cancelled",
        ):
            raise ValueError("Invalid memory kind or framing.")
        if self.event_date is not None and type(self.event_date) is not date:
            raise ValueError("Memory event date must be an explicit calendar date.")
        if (type(self.topics) is not tuple or len(self.topics) > 6
                or any(not isinstance(topic, str) or not topic.strip() or len(topic) > 40
                       or not topic.isprintable()
                       for topic in self.topics)):
            raise ValueError("Use up to six short search terms or topic phrases.")
        if self.relationship not in (None, "correction", "change"):
            raise ValueError("Invalid memory update relationship.")


@dataclass(frozen=True, slots=True)
class MemoryProposal:
    """Ephemeral proposal. Content is the exact selected user quote, not a paraphrase."""

    memory_id: UUID
    profile_id: UUID
    content: str
    source: MemorySource
    details: MemoryDetails | None = None


@dataclass(frozen=True, slots=True)
class MemoryDraft:
    memory_id: UUID
    created_at: datetime
    origin: Literal["editor", "maintenance"]
    source: MemorySource | None
    digest: str | None
    details: MemoryDetails | None


@dataclass(frozen=True, slots=True)
class MemoryApproval:
    """Caller's explicit human approval assertion, bound to profile, ID and action.

    This local API is not an authentication service or proof of human presence.
    The caller must obtain approval; no layer constructs approval automatically.
    """

    profile_id: UUID
    memory_id: UUID
    action: Literal["admit", "supersede", "delete"]
    approved_at: datetime
    approved: bool
    actor: Literal["user"] = "user"


@dataclass(frozen=True, slots=True)
class MemoryDeletion:
    reason: Literal["manual", "source_unavailable", "source_deletion"]
    deleted_at: datetime
    approval: MemoryApproval | None = None
    excluded_turn: str | None = None


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    memory_id: UUID
    profile_id: UUID
    content: str | None
    source: MemorySource | None
    created_at: datetime
    approval: MemoryApproval
    status: Literal["active", "superseded", "deleted"] = "active"
    supersedes: UUID | None = None
    superseded_by: UUID | None = None
    deletion: MemoryDeletion | None = None
    details: MemoryDetails | None = None


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    profile_id: UUID
    revision: int
    records: tuple[MemoryRecord, ...]


class MemoryNotFound(LookupError):
    """No requested memory is available in the selected profile/status view."""


class InvalidMemorySource(ValueError):
    """The selected evidence is not an exact durable user-authored source."""
