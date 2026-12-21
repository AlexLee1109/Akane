"""Approved verbatim memories and source-backed drafts in the profile archive."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import TYPE_CHECKING, Literal
from hashlib import sha256
import json
import os
import re
from uuid import UUID, uuid4, uuid5

from ..inference.cancellation import CancellationToken
from ..contracts import SourceAttribution
from . import retrieval
from .files import (
    ContinuityConflict, SessionNotFound, _date, _expected_revision, _identifier, _keys, _publish, _read,
    _stored_uuid, _timestamp, _unique_object,
)
from .retrieval import semantic_candidates

if TYPE_CHECKING:
    from .storage import JSONContinuityStore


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


MAX_MEMORY_CHARACTERS = 2048
MAX_PENDING_DRAFTS = 32
MAX_REJECTED_DRAFTS = 128
_FILE = "memories.json"
_FIELDS = {"memory_id", "content", "source", "created_at", "approval", "status",
           "supersedes", "superseded_by", "deletion"}
_SOURCE_FIELDS = {"session_id", "session_created_at", "turn_id", "turn_created_at",
                  "start", "end", "attribution", "role"}
_CREDENTIAL = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:api[ _-]?key|access[ _-]?token|secret[ _-]?key|password)\s*(?:[:=]|\bis\b)\s*['\"]?[^\s'\"]{4,}"
    r"|\bbearer\s+[a-z0-9._~+/=-]{12,}|\b(?:sk-|gh[pousr]_)[a-z0-9_-]{20,}",
    re.IGNORECASE,
)


def credential_bearing(text: str, details: MemoryDetails | None) -> bool:
    """Recognize credential syntax in evidence or proposed search labels."""
    return bool(_CREDENTIAL.search(text) or (details and any(_CREDENTIAL.search(topic) for topic in details.topics)))


def _content(value: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_MEMORY_CHARACTERS:
        raise ValueError("A memory requires 1–2048 characters of nonblank exact source text.")


def _source_shape(source: MemorySource, content: str) -> None:
    _identifier(source.session_id)
    _identifier(source.turn_id)
    _timestamp(source.session_created_at)
    _timestamp(source.turn_created_at)
    if (source.role != "user" or source.attribution.owner != "user"
            or not isinstance(source.attribution.source_id, str) or not source.attribution.source_id
            or (source.attribution.uri is not None and not isinstance(source.attribution.uri, str))
            or type(source.start) is not int or type(source.end) is not int
            or source.start < 0 or source.end - source.start != len(content)):
        raise InvalidMemorySource("Memory evidence must identify an exact user-authored span.")


def _authorization(approval: MemoryApproval, profile_id: UUID, memory_id: UUID, action: str) -> None:
    if (not isinstance(approval, MemoryApproval) or approval.approved is not True
            or approval.actor != "user" or approval.profile_id != profile_id
            or approval.memory_id != memory_id or approval.action != action):
        raise PermissionError("Explicit user approval must match this profile, memory ID and action.")
    _timestamp(approval.approved_at)


def _approval_json(approval: MemoryApproval) -> dict:
    return {"actor": approval.actor, "action": approval.action,
            "approved": approval.approved, "approved_at": _timestamp(approval.approved_at)}


def _parse_approval(data: dict, profile_id: UUID, memory_id: UUID, action: str) -> MemoryApproval:
    _keys(data, {"actor", "action", "approved", "approved_at"})
    approval = MemoryApproval(profile_id, memory_id, data["action"], _date(data["approved_at"]),
                              data["approved"], data["actor"])
    try:
        _authorization(approval, profile_id, memory_id, action)
    except PermissionError as error:
        raise ValueError("Stored memory approval metadata is invalid.") from error
    return approval


def memory_details(value) -> MemoryDetails | None:
    if value is None:
        return None
    if not isinstance(value, dict) or not {"kind"} <= value.keys() <= {
        "kind", "framing", "event_date", "topics", "relationship",
    }:
        raise ValueError("Invalid memory details.")
    topics = value.get("topics", [])
    event_date = value.get("event_date")
    if not isinstance(topics, list) or (event_date is not None and (
            not isinstance(event_date, str) or date.fromisoformat(event_date).isoformat() != event_date)):
        raise ValueError("Use a list of topics and an ISO calendar date.")
    return MemoryDetails(value["kind"], value.get("framing", "statement"),
                         date.fromisoformat(event_date) if event_date is not None else None,
                         tuple(topics), value.get("relationship"))


def details_json(details: MemoryDetails) -> dict:
    return {
        "kind": details.kind, "framing": details.framing,
        "event_date": details.event_date.isoformat() if details.event_date else None,
        "topics": list(details.topics), "relationship": details.relationship,
    }


def _source_json(source: MemorySource) -> dict:
    return {
        "session_id": str(source.session_id), "session_created_at": _timestamp(source.session_created_at),
        "turn_id": str(source.turn_id), "turn_created_at": _timestamp(source.turn_created_at),
        "start": source.start, "end": source.end, "role": source.role,
        "attribution": {"owner": source.attribution.owner, "source_id": source.attribution.source_id,
                        "uri": source.attribution.uri},
    }


def _parse_source(item) -> MemorySource:
    _keys(item, _SOURCE_FIELDS)
    _keys(item["attribution"], {"owner", "source_id", "uri"})
    return MemorySource(
        _stored_uuid(item["session_id"]), _date(item["session_created_at"]), _stored_uuid(item["turn_id"]),
        _date(item["turn_created_at"]), item["start"], item["end"],
        SourceAttribution(**item["attribution"]), item["role"],
    )


def _encode(record: MemoryRecord) -> dict:
    deletion = record.deletion
    return {
        "memory_id": str(record.memory_id), "content": record.content,
        "source": _source_json(record.source) if record.source else None,
        **({"details": details_json(record.details)} if record.details else {}),
        "created_at": _timestamp(record.created_at), "approval": _approval_json(record.approval),
        "status": record.status, "supersedes": str(record.supersedes) if record.supersedes else None,
        "superseded_by": str(record.superseded_by) if record.superseded_by else None,
        "deletion": {"reason": deletion.reason, "deleted_at": _timestamp(deletion.deleted_at),
                     **({"excluded_turn": deletion.excluded_turn} if deletion.excluded_turn else {}),
                     "approval": _approval_json(deletion.approval) if deletion.approval else None} if deletion else None,
    }


def _parse_record(data: dict, profile_id: UUID, *, extended: bool) -> MemoryRecord:
    details = None
    if extended and isinstance(data, dict) and "details" in data:
        _keys(data, _FIELDS | {"details"})
        details = memory_details(data["details"])
        if details is None:
            raise ValueError("Stored memory details must be an object.")
    else:
        _keys(data, _FIELDS)
    memory_id = _stored_uuid(data["memory_id"])
    previous = _stored_uuid(data["supersedes"]) if data["supersedes"] is not None else None
    following = _stored_uuid(data["superseded_by"]) if data["superseded_by"] is not None else None
    approval = _parse_approval(data["approval"], profile_id, memory_id, "supersede" if previous else "admit")
    if details and details.relationship and not previous:
        raise ValueError("A relationship requires a superseded memory.")
    source, deletion = None, None
    if data["status"] == "deleted":
        if data["content"] is not None or data["source"] is not None or details is not None:
            raise ValueError("Deleted memory must have its content and source erased.")
        item = data["deletion"]
        fields = {"reason", "deleted_at", "approval"}
        if isinstance(item, dict) and "excluded_turn" in item:
            fields.add("excluded_turn")
            if not isinstance(item["excluded_turn"], str) or not re.fullmatch("[0-9a-f]{64}", item["excluded_turn"]):
                raise ValueError("Invalid excluded turn digest.")
        _keys(item, fields)
        if item["reason"] not in ("manual", "source_deletion", "source_unavailable"):
            raise ValueError("Unknown memory deletion reason.")
        deletion = MemoryDeletion(item["reason"], _date(item["deleted_at"]),
                                  _parse_approval(item["approval"], profile_id, memory_id, "delete")
                                  if item["approval"] is not None else None, item.get("excluded_turn"))
        if (deletion.reason == "manual") != (deletion.approval is not None):
            raise ValueError("Only manual memory deletion requires its own approval metadata.")
    elif data["status"] in ("active", "superseded"):
        _content(data["content"])
        if data["deletion"] is not None:
            raise ValueError("Live memory cannot have deletion metadata.")
        source = _parse_source(data["source"])
        _source_shape(source, data["content"])
        if (data["status"] == "superseded") != (following is not None):
            raise ValueError("Active/superseded status must match the correction lineage.")
    else:
        raise ValueError("Unknown memory status.")
    return MemoryRecord(memory_id, profile_id, data["content"], source, _date(data["created_at"]),
                        approval, data["status"], previous, following, deletion, details)


def _draft_json(draft: MemoryDraft) -> dict:
    return {
        "id": str(draft.memory_id), "created_at": _timestamp(draft.created_at), "origin": draft.origin,
        "source": _source_json(draft.source) if draft.source else None, "digest": draft.digest,
        "details": details_json(draft.details) if draft.details else None,
    }


def _drafts(data: dict) -> tuple[MemoryDraft, ...]:
    rows = data.get("proposals", [])
    if not isinstance(rows, list) or len(rows) > MAX_PENDING_DRAFTS + MAX_REJECTED_DRAFTS:
        raise ValueError("Invalid memory proposal collection.")
    drafts = []
    for row in rows:
        _keys(row, {"id", "created_at", "origin", "source", "digest", "details"})
        source = _parse_source(row["source"]) if row["source"] is not None else None
        details = memory_details(row["details"])
        digest = row["digest"]
        if row["origin"] not in ("editor", "maintenance") or (details and details.relationship):
            raise ValueError("Invalid memory proposal origin or details.")
        if source:
            if (source.role != "user" or source.attribution.owner != "user"
                    or type(source.start) is not int or type(source.end) is not int
                    or not 0 < source.end - source.start <= MAX_MEMORY_CHARACTERS or source.start < 0
                    or not isinstance(digest, str) or len(digest) != 64
                    or any(ch not in "0123456789abcdef" for ch in digest)):
                raise ValueError("Invalid proposal source span.")
        elif digest is not None or details is not None:
            raise ValueError("Rejected memory proposals retain no source payload.")
        drafts.append(MemoryDraft(_stored_uuid(row["id"]), _date(row["created_at"]), row["origin"],
                                  source, digest, details))
    if (len({draft.memory_id for draft in drafts}) != len(drafts)
            or sum(draft.source is not None for draft in drafts) > MAX_PENDING_DRAFTS):
        raise ValueError("Duplicate or oversized pending memory proposal collection.")
    return tuple(drafts)


def _validate(data: dict, profile_id: UUID) -> tuple[MemoryRecord, ...]:
    fields = {"schema_version", "profile_id", "revision", "records"}
    extended = isinstance(data, dict) and data.get("schema_version") == 2
    _keys(data, fields | {"proposals"} if extended else fields)
    if (type(data["schema_version"]) is not int or data["schema_version"] not in (1, 2)
            or _stored_uuid(data["profile_id"]) != profile_id
            or type(data["revision"]) is not int or data["revision"] < 0
            or not isinstance(data["records"], list)):
        raise ValueError("Invalid memory schema, profile or revision.")
    records = tuple(_parse_record(item, profile_id, extended=extended) for item in data["records"])
    if extended and {draft.memory_id for draft in _drafts(data)} & {record.memory_id for record in records}:
        raise ValueError("A resolved proposal cannot also be an approved memory.")
    by_id = {record.memory_id: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate memory ID.")
    if data["revision"] < len(records):
        raise ValueError("Memory revision cannot precede its admitted records.")
    for record in records:
        for neighbor, field in ((record.supersedes, "superseded_by"), (record.superseded_by, "supersedes")):
            if neighbor is not None and (neighbor not in by_id or getattr(by_id[neighbor], field) != record.memory_id):
                raise ValueError("Broken memory correction lineage.")
    visited = set()
    for record in records:
        chain = set()
        current = record
        while current.memory_id not in visited:
            if current.memory_id in chain:
                raise ValueError("Cyclic memory correction lineage.")
            chain.add(current.memory_id)
            if current.superseded_by is None:
                break
            current = by_id[current.superseded_by]
        visited.update(chain)
    return records


def _load(store: JSONContinuityStore, *, read_only=False) -> tuple[dict, tuple[MemoryRecord, ...]]:
    # Under the profile lock, reuse only immutable approval records. Every
    # selection checks the private descriptor, exact bytes and live sources.
    if read_only:
        cached, store._approval_cache = store._approval_cache, None
        raw = _read(store._profile_dir, _FILE, raw=True)
        digest = sha256(raw).digest()
        if cached and cached[0] == digest:
            store._approval_cache = cached
            return json.loads(cached[1]), cached[2]
        del cached
        size = len(raw)
        data = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object)
        del raw
    else:
        data = _read(store._profile_dir, _FILE)
    records = _validate(data, store.profile_id)
    _filter_maintenance(data, records)
    if read_only:
        # Consumers use the header and proposals alongside decoded records.
        # Do not retain a second, mutable copy of the full JSON document.
        del data['records']
        if size <= 64 * 1024 * 1024 and len(records) <= 50_000:
            store._approval_cache = digest, json.dumps(data), records, {}
    return data, records


def _save(store: JSONContinuityStore, data: dict, records: tuple[MemoryRecord, ...],
          cancellation: CancellationToken | None = None) -> None:
    if "proposals" in data or any(record.details for record in records):
        data["schema_version"] = 2
        data.setdefault("proposals", [])
    data["records"] = [_encode(record) for record in records]
    data["revision"] += 1
    _validate(data, store.profile_id)
    _filter_maintenance(data, records)
    store._approval_cache = None
    _publish(store._profile_dir, _FILE, data, cancellation)
    store._semantic_recall.retain(records)


def turn_digest(session_id, created_at, turn_id):
    # Suppress future transcript recall without retaining the quote or its source record.
    return sha256(f'{session_id}:{_timestamp(created_at)}:{turn_id}'.encode()).hexdigest()


def _source_digest(source):
    return turn_digest(source.session_id, source.session_created_at, source.turn_id)


def inactive_turns(records, excluded=()):
    """Automatic derivatives cannot safely separate a withdrawn span from its turn."""
    blocked = set()
    for record in records:
        if record.deletion:
            if record.deletion.excluded_turn:
                blocked.add(record.deletion.excluded_turn)
        elif record.status == 'superseded' or record.memory_id in excluded:
            blocked.add(_source_digest(record.source))
    return blocked


def inactive_ids(session, entries, blocked):
    if not blocked:
        return set()
    return {e.turn_id for e in entries[::2]
            if turn_digest(session.conversation_id, session.created_at, e.turn_id) in blocked}


def _filter_maintenance(data, records):
    if not data.get("proposals"):
        return
    blocked = inactive_turns(records)
    if blocked:
        data["proposals"] = [row for row, draft in zip(data["proposals"], _drafts(data))
                             if draft.origin != "maintenance" or not draft.source
                             or _source_digest(draft.source) not in blocked]


def _redact(record: MemoryRecord, deletion: MemoryDeletion) -> MemoryRecord:
    deletion = replace(deletion, excluded_turn=_source_digest(record.source))
    return replace(record, status="deleted", content=None, source=None, details=None, deletion=deletion)


def _delete_source_memories(store: JSONContinuityStore, session_id: UUID,
                            cancellation: CancellationToken | None) -> None:
    """Called with the existing profile lock held, before unlinking a session.

    Redaction-first is deliberately conservative: a later failed unlink may leave
    the transcript present but memories deleted, never dangling active evidence.
    """
    try:
        data, records = _load(store)
    except FileNotFoundError:
        return  # Ordinary transcript use does not create a memory file.
    deletion = MemoryDeletion("source_deletion", store._clock())
    updated = tuple(_redact(record, deletion) if record.source is not None
                    and record.source.session_id == session_id else record for record in records)
    drafts = _drafts(data)
    kept = [draft for draft in drafts if not draft.source or draft.source.session_id != session_id]
    if len(kept) != len(drafts):
        data["proposals"] = [_draft_json(draft) for draft in kept]
    if updated != records or len(kept) != len(drafts):
        _save(store, data, updated, cancellation)


class JSONMemoryStore:
    """Borrow an open JSONContinuityStore; it retains ownership of its descriptors.

    Verbatim admission only. Caller obtains actual user approval and supplies the
    typed assertion; this class checks bindings, not human identity/authentication.
    """

    def __init__(self, continuity: JSONContinuityStore, *, validate: bool = True, initialize: bool = True) -> None:
        self._store = continuity
        if not initialize:  # Read-only revalidation under the caller's profile lock.
            return
        with continuity._locked():
            try:
                if validate:
                    _load(continuity)
                else:
                    os.stat(_FILE, dir_fd=continuity._profile_dir, follow_symlinks=False)
            except FileNotFoundError:
                _publish(continuity._profile_dir, _FILE, {
                    "schema_version": 1, "profile_id": str(continuity.profile_id), "revision": 0, "records": [],
                }, None)

    @property
    def profile_id(self) -> UUID:
        return self._store.profile_id

    def _user(self, source: MemorySource, archives):
        archive = archives.get(source.session_id)
        if archive is None:
            data, entries = self._store._load(source.session_id)
            archive = archives[source.session_id] = (
                self._store._session(data).created_at, {entry.turn_id: entry for entry in entries if entry.role == "user"},
            )
        created_at, users = archive
        user = users.get(source.turn_id)
        if (user is None or created_at != source.session_created_at or user.created_at != source.turn_created_at
                or user.source != source.attribution or user.outcome != "completed"):
            raise InvalidMemorySource("Memory span does not match its original durable user statement.")
        return user

    def _source(self, proposal: MemoryProposal | MemoryRecord, archives=None) -> None:
        _identifier(proposal.memory_id)
        if proposal.profile_id != self.profile_id:
            raise InvalidMemorySource("Memory proposal belongs to another profile.")
        _content(proposal.content)
        source = proposal.source
        _source_shape(source, proposal.content)
        if self._user(source, {} if archives is None else archives).text[source.start:source.end] != proposal.content:
            raise InvalidMemorySource("Memory span does not match its original durable user statement.")

    def _state(self, *, source_archive=None, archives=None, repair=True) -> tuple[dict, tuple[MemoryRecord, ...]]:
        data, records = _load(self._store, read_only=not repair)
        archives = {} if archives is None else archives
        if source_archive is not None:
            session_data, entries = source_archive
            session = self._store._session(session_data)
            archives[session.conversation_id] = (
                session.created_at, {entry.turn_id: entry for entry in entries if entry.role == "user"},
            )
        updated = []
        for record in records:
            if record.source is not None:
                try:
                    self._source(record, archives)
                except (SessionNotFound, InvalidMemorySource):
                    record = _redact(record, MemoryDeletion("source_unavailable", self._store._clock()))
                except (OSError, ValueError):
                    if repair:
                        raise
                    record = _redact(record, MemoryDeletion("source_unavailable", self._store._clock()))
            updated.append(record)
        result = tuple(updated)
        if result != records:
            self._store._approval_cache = None
        if repair and result != records:
            _save(self._store, data, result)
        else:
            self._store._semantic_recall.retain(result)
        return data, records if result == records else result

    def warm_semantic(self, cancellation: CancellationToken) -> bool:
        """Fill one bounded batch from this profile's current approved evidence."""
        cancellation.raise_if_cancelled()
        # Opening the system encoder can take longer than a batch. Keep it
        # outside the store lock so reads and writes can still proceed.
        encoder = retrieval._encoder()
        if encoder is None:
            return False
        with self._store._locked(cancellation):
            _, records = _load(self._store)
            candidates, archives = [], {}
            for record in semantic_candidates(records):
                cancellation.raise_if_cancelled()
                try:
                    self._source(record, archives)
                except (SessionNotFound, InvalidMemorySource):
                    continue
                candidates.append(record)
            return self._store._semantic_recall.warm(candidates, encoder, cancellation)

    @staticmethod
    def _compare(data: dict, expected_revision: int) -> None:
        if data["revision"] != expected_revision:
            raise ContinuityConflict("Memory revision changed; read a fresh memory snapshot.")

    def _proposal(self, session, user, quote, start, memory_id, details):
        _content(quote)
        if details is not None and not isinstance(details, MemoryDetails):
            raise ValueError("Invalid memory details.")
        if credential_bearing(user.text, details):
            raise InvalidMemorySource("Choose memory evidence that contains no credentials.")
        if start is None:
            start = user.text.find(quote)
            if start >= 0 and user.text.find(quote, start + 1) >= 0:
                raise InvalidMemorySource("Quote is ambiguous; supply an exact character start offset.")
        if type(start) is not int or start < 0 or user.text[start:start + len(quote)] != quote:
            raise InvalidMemorySource("Exact quote is absent or span offset is invalid.")
        source = MemorySource(session.conversation_id, session.created_at, user.turn_id, user.created_at,
                              start, start + len(quote), user.source)
        _source_shape(source, quote)
        if user.outcome != "completed":
            raise InvalidMemorySource("Use an original, durable user statement.")
        return MemoryProposal(memory_id, self.profile_id, quote, source, details)

    def propose(self, session_id: UUID, turn_id: UUID, quote: str, *, start: int | None = None,
                memory_id: UUID | None = None, details: MemoryDetails | None = None) -> MemoryProposal:
        _identifier(session_id)
        _identifier(turn_id)
        memory_id = uuid4() if memory_id is None else memory_id
        _identifier(memory_id)
        with self._store._locked_session(session_id) as (data, entries):
            user = next((entry for entry in entries if entry.turn_id == turn_id and entry.role == "user"), None)
            if user is None:
                raise InvalidMemorySource("Source user turn does not exist.")
            return self._proposal(self._store._session(data), user, quote, start, memory_id, details)

    def stage(self, session_id: UUID, candidates, *, origin="editor", expected_session=None,
              cancellation: CancellationToken | None = None) -> None:
        """Publish bounded review stubs. Text stays in the original transcript."""
        if origin not in ("editor", "maintenance"):
            raise ValueError("Invalid memory proposal origin.")
        with self._store._locked_session(session_id, cancellation) as archive:
            session = self._store._session(archive[0])
            if expected_session is not None and session.created_at != expected_session:
                raise ContinuityConflict("Memory proposal session was replaced.")
            users = {entry.turn_id: entry for entry in archive[1] if entry.role == "user"}
            data, records = self._state(source_archive=archive)
            drafts = list(_drafts(data))
            known = {draft.memory_id for draft in drafts} | {record.memory_id for record in records}
            recorded = {record.source for record in records if record.source is not None}
            pending = sum(draft.source is not None for draft in drafts)
            blocked = inactive_turns(records) if origin == "maintenance" else set()
            size = len(drafts)
            for turn_id, quote, details in candidates:
                user = users.get(turn_id)
                if user is None:
                    raise InvalidMemorySource("Source user turn does not exist.")
                candidate = self._proposal(session, user, quote, None, session_id, details)
                if candidate.details and candidate.details.relationship:
                    raise ValueError("A pending proposal requires a fresh memory.")
                source = candidate.source
                digest = sha256(quote.encode()).hexdigest()
                identifier = uuid5(session_id, f'{session.created_at.isoformat()}:{turn_id}:{source.start}:{digest}')
                if identifier in known or source in recorded or (blocked and _source_digest(source) in blocked):
                    continue
                if pending >= MAX_PENDING_DRAFTS:
                    if origin == "editor":
                        raise ValueError("Review pending memory proposals before adding more.")
                    break
                drafts.append(MemoryDraft(identifier, self._store._clock(), origin, source, digest, details))
                known.add(identifier)
                pending += 1
            if len(drafts) != size:
                data["proposals"] = [_draft_json(draft) for draft in drafts]
                _save(self._store, data, records, cancellation)

    def _from_draft(self, draft, archives=None):
        source = draft.source
        user = self._user(source, {} if archives is None else archives)
        if credential_bearing(user.text, draft.details):
            raise InvalidMemorySource("Memory evidence contains credentials.")
        quote = user.text[source.start:source.end]
        if sha256(quote.encode()).hexdigest() != draft.digest:
            raise InvalidMemorySource("The proposed source text changed.")
        _content(quote)
        _source_shape(source, quote)
        return MemoryProposal(draft.memory_id, self.profile_id, quote, source, draft.details)

    @staticmethod
    def pending_count(continuity: JSONContinuityStore) -> int:
        """Count queued drafts without reading their original transcripts."""
        with continuity._locked():
            try:
                data, _records = _load(continuity)
            except FileNotFoundError:
                return 0
            return sum(row['source'] is not None for row in data.get('proposals', ()))

    @staticmethod
    def _memory_evidence(item):
        source = item.source
        return {
            "details": details_json(item.details) if item.details else None,
            "source": {"session_id": str(source.session_id), "turn_id": str(source.turn_id),
                       "recorded_at": source.turn_created_at.isoformat()},
        }

    def editor_rows(self, *, proposals=False, include_evidence=False):
        if proposals:
            return [{"id": str(item.memory_id), "text": item.content, "origin": origin,
                     **self._memory_evidence(item)} for item, origin in self.list_proposals()]
        return [{"id": str(item.memory_id), "text": item.content, "status": item.status,
                 **(self._memory_evidence(item) if include_evidence else {})} for item in self.list_active().records]

    def list_proposals(self):
        with self._store._locked():
            data, records = _load(self._store)
            drafts = _drafts(data)
            visible, kept = [], []
            archives = {}
            for draft in drafts:
                if draft.source:
                    try:
                        proposal = self._from_draft(draft, archives)
                    except (SessionNotFound, InvalidMemorySource):
                        continue
                    visible.append((proposal, draft.origin))
                kept.append(draft)
            if len(kept) != len(drafts):
                data["proposals"] = [_draft_json(draft) for draft in kept]
                _save(self._store, data, records)
            return tuple(visible)

    def reject_proposal(self, memory_id: UUID):
        _identifier(memory_id)
        with self._store._locked():
            data, records = _load(self._store)
            drafts = _drafts(data)
            draft = next((draft for draft in drafts if draft.memory_id == memory_id), None)
            if draft is None:
                raise MemoryNotFound("Memory proposal is unavailable.")
            if draft.source is None:
                return
            pending = [item for item in drafts if item.source and item != draft]
            rejected = [item for item in drafts if item.source is None]
            rejected.append(replace(draft, source=None, digest=None, details=None))
            data["proposals"] = [_draft_json(item) for item in (*pending, *rejected[-MAX_REJECTED_DRAFTS:])]
            _save(self._store, data, records)

    def approve_proposal(self, memory_id: UUID, *, approval: MemoryApproval, expected_revision: int,
                         details: MemoryDetails | None = None):
        _expected_revision(expected_revision, required=True)
        _authorization(approval, self.profile_id, memory_id, "admit")
        if details is not None and (not isinstance(details, MemoryDetails) or details.relationship):
            raise ValueError("Review details must describe a new memory.")
        with self._store._locked():
            archives = {}
            data, records = self._state(archives=archives)
            existing = next((record for record in records if record.memory_id == memory_id), None)
            if existing is not None:
                if details is not None and existing.details != details:
                    raise ContinuityConflict("That proposal was already reviewed with different details.")
                return existing
            drafts = _drafts(data)
            draft = next((draft for draft in drafts if draft.memory_id == memory_id and draft.source), None)
            if draft is None:
                raise MemoryNotFound("Memory proposal is unavailable.")
            proposal = self._from_draft(replace(draft, details=details) if details is not None else draft, archives)
            data["proposals"] = [_draft_json(item) for item in drafts if item != draft]
            return self._commit(data, records, proposal, approval, expected_revision, None)

    def _admit(self, proposal: MemoryProposal, approval: MemoryApproval, expected_revision: int,
               previous: UUID | None) -> MemoryRecord:
        _expected_revision(expected_revision, required=True)
        _authorization(approval, self.profile_id, proposal.memory_id, "supersede" if previous else "admit")
        with self._store._locked():
            archives = {}
            self._source(proposal, archives)  # Recheck at approval under the profile lock.
            data, records = self._state(archives=archives)
            return self._commit(data, records, proposal, approval, expected_revision, previous)

    def _commit(self, data, records, proposal, approval, expected_revision, previous):
        by_id = {record.memory_id: record for record in records}
        existing = by_id.get(proposal.memory_id)
        if existing is not None:
            if (existing.content, existing.source, existing.approval, existing.supersedes, existing.details) == (
                proposal.content, proposal.source, approval, previous, proposal.details,
            ):
                return existing  # Exact retry, even after a subsequent correction.
            raise ContinuityConflict("Memory ID already exists with different content or approval.")
        self._compare(data, expected_revision)
        if proposal.details is not None and not isinstance(proposal.details, MemoryDetails):
            raise ValueError("Invalid memory details.")
        if previous is not None:
            old = by_id.get(previous)
            if old is None or old.status != "active":
                raise MemoryNotFound("Only an active memory can be superseded.")
            if (old.source.session_id, old.source.turn_id) == (proposal.source.session_id, proposal.source.turn_id):
                raise InvalidMemorySource("Correction requires a different explicit source user turn.")
            records = tuple(replace(record, status="superseded", superseded_by=proposal.memory_id)
                            if record.memory_id == previous else record for record in records)
        record = MemoryRecord(proposal.memory_id, self.profile_id, proposal.content, proposal.source,
                              self._store._clock(), approval, supersedes=previous, details=proposal.details)
        if "proposals" in data:
            data["proposals"] = [_draft_json(draft) for draft in _drafts(data)
                                 if draft.source != proposal.source]
        _save(self._store, data, (*records, record))
        return record

    def approve(self, proposal: MemoryProposal, *, approval: MemoryApproval, expected_revision: int) -> MemoryRecord:
        return self._admit(proposal, approval, expected_revision, None)

    def supersede(self, memory_id: UUID, proposal: MemoryProposal, *,
                  approval: MemoryApproval, expected_revision: int) -> MemoryRecord:
        _identifier(memory_id)
        return self._admit(proposal, approval, expected_revision, memory_id)

    def delete(self, memory_id: UUID, *, approval: MemoryApproval, expected_revision: int) -> int:
        _identifier(memory_id)
        _expected_revision(expected_revision, required=True)
        _authorization(approval, self.profile_id, memory_id, "delete")
        with self._store._locked():
            data, records = self._state()
            record = next((record for record in records if record.memory_id == memory_id), None)
            if record is None:
                raise MemoryNotFound("Memory is not available for this profile.")
            if record.status == "deleted":
                if record.deletion.approval == approval:
                    return data["revision"]
                raise ContinuityConflict("Memory is already deleted; original payload cannot be restored.")
            self._compare(data, expected_revision)
            deletion = MemoryDeletion("manual", self._store._clock(), approval)
            _save(self._store, data, tuple(_redact(item, deletion) if item.memory_id == memory_id else item
                                          for item in records))
            return data["revision"]

    def list_active(self, *, repair: bool = True) -> MemorySnapshot:
        with self._store._locked():
            data, records = self._state(repair=repair)
            return MemorySnapshot(self.profile_id, data["revision"], tuple(r for r in records if r.status == "active"))

    def get(self, memory_id: UUID, *, include_inactive: bool = False) -> MemoryRecord:
        _identifier(memory_id)
        with self._store._locked():
            _data, records = self._state()
            for record in records:
                if record.memory_id == memory_id and (record.status == "active" or include_inactive):
                    return record
            raise MemoryNotFound("Memory is not available in this profile/status view.")

    def history(self, memory_id: UUID) -> tuple[MemoryRecord, ...]:
        _identifier(memory_id)
        with self._store._locked():
            _data, records = self._state()
            by_id = {record.memory_id: record for record in records}
            if memory_id not in by_id:
                raise MemoryNotFound("Memory is not available for this profile.")
            record = by_id[memory_id]
            while record.supersedes is not None:
                record = by_id[record.supersedes]
            result = [record]
            while record.superseded_by is not None:
                record = by_id[record.superseded_by]
                result.append(record)
            return tuple(result)
