"""Private, human-readable session files with locked atomic replacement."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from itertools import islice
import os
from operator import attrgetter
from pathlib import Path
from typing import Protocol
import time
from uuid import UUID, uuid4, uuid5

from ..contracts import (
    ContextSnapshot, ConversationSession, DeliveryClaim, HistoryEntry, Profile, SourceAttribution,
)
from ..inference.cancellation import CancellationToken
from .files import (
    LOCAL_PROFILE_ID, _lease, closing_fd, purge_closed_memory, _active_root, _fence, _identity, _save_journal, _within,
    ContinuityConflict, SessionNotFound, _date, _directory, _expected_revision, _identifier, _keys, _publish,
    _read, _unique_object, _regular, _root, _stored_uuid, _sync_directory, _timestamp,
)
from .retrieval import SemanticRecall
from .compaction import _delete_session_summary
from .findings import check_delivery, delete_session_findings, delivery_uri
from .memory import _delete_source_memories


def reset_profile(directory, lease, path):
    """Rebuild only after the old owners drain, with the original server lease held."""
    purge_closed_memory(directory, lease)
    with closing_fd(_lease(path / '.lock')):
        if set(os.listdir(directory)) != {'.server.lock', '.lock'}:
            raise ValueError('Memory changed during reset.')
        os.close(_directory(directory, 'sessions'))
        _create_profile(directory, LOCAL_PROFILE_ID)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _create_profile(directory, profile_id, clock=_now):
    _publish(directory, "profile.json", {
        "schema_version": 1, "profile_id": str(profile_id),
        "created_at": _timestamp(clock()),
    }, None)


class ContinuityStore(Protocol):
    @property
    def profile_id(self) -> UUID:
        ...

    def create_session(self, conversation_id: UUID | None = None) -> ConversationSession:
        ...

    def get_session(self, conversation_id: UUID) -> ConversationSession:
        ...

    def snapshot(
        self, conversation_id: UUID, *, max_recent_turns: int,
        cancellation: CancellationToken,
    ) -> ContextSnapshot | None:
        """Return a bounded immutable view, or None when no information exists.

        Recent history contains whole turns, excluding summary coverage. Raises
        on cancellation or storage failure; callers may run L1 with empty context.
        """
        ...

    def append_turn(
        self, conversation_id: UUID, user: HistoryEntry, reply: HistoryEntry, *,
        expected_revision: int | None = None, cancellation: CancellationToken | None = None,
    ) -> int:
        """Atomically persist a user/reply pair and return the new revision.

        Require matching turn IDs and user/assistant roles. Preserve reply
        outcome and partial text. Exact retries return their original commit
        revision without a write; conflicting reuse of a turn ID is rejected.
        Check an optional expected revision against the latest locked state.
        Generation cancellation does not cancel diagnostic transcript commits.
        An optional storage token cancels before publication; cancellation after
        publication raises too, but the accepted state may already be durable.
        Retry by turn ID to resolve that uncertainty. Never infer memory from output.
        """
        ...


class JSONContinuityStore:
    """One profile per handle. All cooperating readers/writers lock that profile.

    POSIX local filesystems only. Locks are advisory; edit files only while Akane
    is stopped. Open directory descriptors and O_NOFOLLOW reject symlink paths.
    """

    def _setup(self, profile_id, clock):
        _identifier(profile_id)
        self._profile_id = profile_id
        self._clock = clock
        self._approval_cache = None
        self._sibling_cache = {}
        self._semantic_recall = SemanticRecall()
        # Compare analytical requests in question form only in the derived vector.
        self._analysis_recall = SemanticRecall(attrgetter('source'), lambda r:
                                              r.task[:-1] + '?' if r.task.endswith('.') else r.task)
        self._exchange_recall = SemanticRecall(lambda pair: pair[0].source, lambda pair: pair[0].text)
        self._descriptors: list[int] = []

    @classmethod
    @contextmanager
    def _offline_view(cls, directory):
        """Borrow an already exclusively locked profile. Never initialize or repair it."""
        with cls.__new__(cls) as view:
            view._setup(LOCAL_PROFILE_ID, _now)
            view._popup_id = uuid5(LOCAL_PROFILE_ID, 'session:popup')
            view._profile_dir = directory
            view._sessions_dir = os.open('sessions', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                         dir_fd=directory)
            view._descriptors.append(view._sessions_dir)
            yield view

    def __init__(
        self, data_dir: Path, profile_id: UUID, *, clock: Callable[[], datetime] = _now,
        single_profile: bool = False, project: Path | None = None,
    ) -> None:
        self._setup(profile_id, clock)
        try:
            project = project or Path(__file__).resolve().parents[3]
            path = data_dir.absolute()
            defaults = (project / 'app/memory', project / 'data')
            fresh = False
            if path in defaults:
                if profile_id != LOCAL_PROFILE_ID:
                    raise ValueError('Default storage belongs to the local profile.')
                fresh = not os.path.lexists(path)
                lease = _fence(project, exclusive=fresh)
                self._descriptors.append(lease)
                if path != _active_root(project) or fresh != (not os.path.lexists(path)):
                    raise ValueError('Inactive or changed storage root.')
                single_profile = True
                if fresh:
                    path.mkdir(mode=0o700)
                    parent = os.open(project, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        _sync_directory(parent)
                    finally:
                        os.close(parent)
            elif any(_within(path, base) for base in (*defaults, project / '.akane-storage',
                                                        project / 'akane_next/data')):
                raise ValueError('Reserved storage path.')
            root = _root(data_dir)
            self._descriptors.append(root)
            names = os.listdir(root)
            flat = single_profile or 'profile.json' in names
            self._popup_id = uuid5(profile_id, 'session:popup') if flat else None
            if flat:
                if 'profiles' in names:
                    raise ContinuityConflict('Single-profile storage conflicts with a nested profile directory.')
                self._profile_dir = root
            else:
                profiles = _directory(root, "profiles")
                self._descriptors.append(profiles)
                self._profile_dir = _directory(profiles, str(profile_id))
                self._descriptors.append(self._profile_dir)
            self._sessions_dir = _directory(self._profile_dir, "sessions")
            self._descriptors.append(self._sessions_dir)
            with self._locked():
                try:
                    self._read_profile()
                except FileNotFoundError:
                    if path in defaults and not fresh:
                        raise ValueError('Missing local profile.')
                    _create_profile(self._profile_dir, profile_id, clock)
            if fresh:
                _save_journal(project, phase='committed', active='data', identity=_identity(path))
                fcntl.flock(lease, fcntl.LOCK_SH)
        except BaseException:
            self.close()
            raise

    @property
    def profile_id(self) -> UUID:
        return self._profile_id

    @contextmanager
    def _locked(self, cancellation: CancellationToken | None = None) -> Iterator[None]:
        if cancellation is not None:
            cancellation.raise_if_cancelled()
        descriptor = os.open(
            ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600, dir_fd=self._profile_dir,
        )
        try:
            _regular(descriptor)
            while True:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if cancellation is not None:
                        cancellation.raise_if_cancelled()
                    time.sleep(0.01)
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            yield
        finally:
            os.close(descriptor)

    @contextmanager
    def _locked_session(self, conversation_id: UUID, cancellation: CancellationToken | None = None):
        """Read once and retain the profile lock through validation and any publication."""
        with self._locked(cancellation):
            yield self._load(conversation_id)

    def _read_profile(self) -> Profile:
        data = _read(self._profile_dir, "profile.json")
        _keys(data, {"schema_version", "profile_id", "created_at"})
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("Unsupported profile schema version.")
        if _stored_uuid(data["profile_id"]) != self.profile_id:
            raise ValueError("Profile metadata does not match its directory.")
        return Profile(self.profile_id, _date(data["created_at"]))

    @property
    def profile(self) -> Profile:
        with self._locked():
            return self._read_profile()

    def _decode_entry(self, item: dict, conversation_id: UUID) -> HistoryEntry:
        _keys(item, {"turn_id", "role", "content", "timestamp", "source", "outcome"})
        _keys(item["source"], {"owner", "source_id", "uri"})
        if not isinstance(item["content"], str) or not isinstance(item["source"]["source_id"], str):
            raise ValueError("Content and source IDs must be strings.")
        if item["source"]["uri"] is not None and not isinstance(item["source"]["uri"], str):
            raise ValueError("Source URI must be a string or null.")
        return HistoryEntry(
            _stored_uuid(item["turn_id"]), item["role"], item["content"], item["outcome"],
            _date(item["timestamp"]), self.profile_id, conversation_id,
            SourceAttribution(**item["source"]),
        )

    def _validate(self, data: dict, conversation_id: UUID) -> tuple[HistoryEntry, ...]:
        fields = {"schema_version", "profile_id", "conversation_id", "created_at", "updated_at", "revision", "turns"}
        _keys(data, fields | ({'continuations'} if isinstance(data, dict) and 'continuations' in data else set()))
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("Unsupported conversation schema version.")
        if _stored_uuid(data["profile_id"]) != self.profile_id or _stored_uuid(data["conversation_id"]) != conversation_id:
            raise ValueError("Conversation identity does not match its path.")
        _date(data["created_at"])
        _date(data["updated_at"])
        if type(data["revision"]) is not int or data["revision"] < 0:
            raise ValueError("Invalid conversation revision.")
        if not isinstance(data["turns"], list) or len(data["turns"]) != 2 * data["revision"]:
            raise ValueError("Revision must match the number of complete exchanges.")
        entries = []
        seen = set()
        for index, item in enumerate(data["turns"]):
            entry = self._decode_entry(item, conversation_id)
            if index % 2 == 0:
                if entry.role != "user" or entry.turn_id in seen:
                    raise ValueError("Invalid or duplicate user exchange.")
                seen.add(entry.turn_id)
            elif entry.role != "assistant" or entry.turn_id != entries[-1].turn_id:
                raise ValueError("Exchanges require matching user/assistant records.")
            entries.append(entry)
        continuations = data.get('continuations', {})
        if not isinstance(continuations, dict):
            raise ValueError('Invalid analytical continuations.')
        for task, item in continuations.items():
            _keys(item, {'revision', 'reply'})
            entry = self._decode_entry(item['reply'], conversation_id)
            revision = item['revision']
            if (type(revision) is not int or not 1 <= revision <= data['revision'] or entry.turn_id in seen
                    or entry.role != 'assistant' or entry.outcome != 'completed' or not entry.text.strip()
                    or entry.source.owner != 'l1' or entry.source.uri != f'urn:akane:task:{_stored_uuid(task)}'):
                raise ValueError('Invalid analytical continuation provenance.')
            seen.add(entry.turn_id)
        return tuple(entries)

    def _session_stem(self, conversation_id: UUID) -> str:
        identifier = _identifier(conversation_id)
        return 'popup' if conversation_id == self._popup_id else identifier

    def _load(self, conversation_id: UUID, *, sibling=False) -> tuple[dict, tuple[HistoryEntry, ...]]:
        name = self._session_stem(conversation_id) + ".json"
        try:
            if sibling:
                # The original descriptor checks and full byte read are mandatory
                # on hits too. Share only immutable entries, never mutable JSON.
                cached = self._sibling_cache.pop(conversation_id, None)
                raw = _read(self._sessions_dir, name, raw=True)
                digest = sha256(raw).digest()
                if cached and cached[0] == digest:
                    self._sibling_cache[conversation_id] = cached
                    return json.loads(raw), cached[1]
                data = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object)
                entries = self._validate(data, conversation_id)
                if (128 <= len(entries) <= 4096 and len(raw) <= 2 * 1024 * 1024
                        and len(self._sibling_cache) < 32):
                    self._sibling_cache[conversation_id] = digest, entries
                return data, entries
            data = _read(self._sessions_dir, name)
        except FileNotFoundError as error:
            raise SessionNotFound("Session is not available for this profile.") from error
        return data, self._validate(data, conversation_id)

    def _session(self, data: dict) -> ConversationSession:
        return ConversationSession(
            UUID(data["conversation_id"]), self.profile_id, _date(data["created_at"]), data["revision"],
        )

    def create_session(self, conversation_id: UUID | None = None) -> ConversationSession:
        conversation_id = uuid4() if conversation_id is None else conversation_id
        with self._locked():
            try:
                self._load(conversation_id)
            except SessionNotFound:
                return self._session(self._new_session(conversation_id))
            raise ContinuityConflict("Session ID already exists.")

    def _new_session(self, conversation_id):
        name = self._session_stem(conversation_id) + ".json"
        timestamp = _timestamp(self._clock())
        data = {"schema_version": 1, "profile_id": str(self.profile_id),
                "conversation_id": str(conversation_id), "created_at": timestamp,
                "updated_at": timestamp, "revision": 0, "turns": []}
        self._validate(data, conversation_id)
        _publish(self._sessions_dir, name, data, None)
        return data

    def get_session(self, conversation_id: UUID) -> ConversationSession:
        with self._locked_session(conversation_id) as (data, _):
            return self._session(data)

    def hold_reset(self, stack, project, path, server_lock):
        stack.enter_context(closing_fd(_fence(project, exclusive=False)))
        directory = stack.enter_context(closing_fd(os.dup(self._profile_dir)))
        lease = stack.enter_context(closing_fd(os.dup(server_lock)))
        opened = os.fstat(directory)
        if _identity(path) != [opened.st_dev, opened.st_ino]:
            raise ValueError('Memory reset refused: directory identity changed.')
        if {'data', 'profiles'}.intersection(os.listdir(directory)):
            raise ValueError('Legacy or multi-profile storage cannot be reset here.')
        return directory, lease

    def open_session(self, identifier, *, with_entries=False):
        """Select or create the named conversation in one profile transaction."""
        with self._locked():
            try:
                data, entries = self._load(identifier)
            except SessionNotFound:
                data, entries = self._new_session(identifier), ()
            session = self._session(data)
            return (session, self._conversation_entries(data, entries)) if with_entries else session

    def _session_id(self, name):
        stem = name[:-5]
        identifier = self._popup_id if stem == 'popup' and self._popup_id else _stored_uuid(stem)
        if self._session_stem(identifier) != stem:
            raise ContinuityConflict('Conflicting filenames for the same session.')
        return identifier

    def _other_sessions(self, current, cancellation):
        """Choose up to 32 siblings deterministically within a bounded directory scan."""
        candidates = []
        with os.scandir(self._sessions_dir) as files:
            for item in islice(files, 128):
                if cancellation:
                    cancellation.raise_if_cancelled()
                if not item.name.endswith('.json'):
                    continue
                try:
                    identifier = self._session_id(item.name)
                    if identifier != current and item.is_file(follow_symlinks=False):
                        if item.stat(follow_symlinks=False).st_size <= 2 * 1024 * 1024:
                            candidates.append(identifier)
                except (SessionNotFound, ContinuityConflict, OSError, ValueError, TypeError, RecursionError):
                    continue
        selected = sorted(candidates)[:32]
        for identifier in self._sibling_cache.keys() - set(selected):
            del self._sibling_cache[identifier]
        for identifier in selected:
            if cancellation:
                cancellation.raise_if_cancelled()
            try:
                yield self._load(identifier, sibling=True)
            except (SessionNotFound, ContinuityConflict, OSError, ValueError, TypeError, RecursionError):
                continue

    def list_sessions(self) -> tuple[ConversationSession, ...]:
        with self._locked():
            sessions = []
            for name in os.listdir(self._sessions_dir):
                if not name.endswith('.json'):
                    continue
                identifier = self._session_id(name)
                sessions.append(self._session(self._load(identifier)[0]))
            return tuple(sorted(sessions, key=lambda item: (item.created_at, str(item.conversation_id))))

    def _record(self, entry: HistoryEntry, conversation_id: UUID, timestamp: datetime) -> dict:
        _identifier(entry.turn_id)
        if entry.profile_id not in (None, self.profile_id) or entry.conversation_id not in (None, conversation_id):
            raise ValueError("Entry belongs to another profile or session.")
        entry = replace(entry, profile_id=self.profile_id, conversation_id=conversation_id)
        source = entry.source
        return {"turn_id": str(entry.turn_id), "role": entry.role, "content": entry.text,
                "timestamp": _timestamp(entry.created_at if entry.created_at is not None else timestamp),
                "source": {"owner": source.owner, "source_id": source.source_id, "uri": source.uri},
                "outcome": entry.outcome}

    def append_turn(
        self, conversation_id: UUID, user: HistoryEntry, reply: HistoryEntry, *,
        expected_revision: int | None = None, cancellation: CancellationToken | None = None,
        expected_created_at: datetime | None = None, delivery: DeliveryClaim | None = None,
    ) -> int:
        _identifier(conversation_id)
        _expected_revision(expected_revision)
        if user.role != "user" or reply.role != "assistant" or user.turn_id != reply.turn_id:
            raise ValueError("A turn requires matching user/assistant entries.")
        if cancellation is not None and cancellation.turn_id != user.turn_id:
            raise ValueError("Storage cancellation token belongs to another turn.")
        # Validate the incoming pair before taking the lock; timestamps are
        # finalized against the accepted record on an idempotent retry.
        records = [self._record(entry, conversation_id, self._clock()) for entry in (user, reply)]
        with self._locked_session(conversation_id, cancellation) as (data, entries):
            if expected_created_at is not None and data['created_at'] != _timestamp(expected_created_at):
                raise ContinuityConflict('Session was deleted and replaced.')
            if any(item['reply']['turn_id'] == str(user.turn_id) for item in data.get('continuations', {}).values()):
                raise ContinuityConflict('Turn ID is already used by an analytical continuation.')
            for index in range(0, len(entries), 2):
                if entries[index].turn_id == user.turn_id:
                    retry = [self._record(entry, conversation_id, entries[index + offset].created_at)
                             for offset, entry in enumerate((user, reply))]
                    if retry != data["turns"][index:index + 2]:
                        raise ContinuityConflict("Turn ID was already committed with different content or metadata.")
                    if cancellation is not None:
                        cancellation.raise_if_cancelled()
                    return index // 2 + 1
            if expected_revision is not None and expected_revision != data["revision"]:
                raise ContinuityConflict("Session revision changed; read a fresh snapshot.")
            if delivery is not None:
                if reply.turn_id != delivery.target_turn_id or reply.source.uri != delivery_uri(delivery.task.task_id):
                    raise ContinuityConflict('Analytical reply does not match its target.')
                check_delivery(self, data, entries, delivery)
            # The locked read validated history. The incoming pair and duplicate-ID check
            # above establish the new tail; validate only its serialized records here.
            for record in records:
                self._decode_entry(record, conversation_id)
            del entries
            data["turns"].extend(records)
            data["revision"] += 1
            data["updated_at"] = _timestamp(self._clock())
            _publish(self._sessions_dir, self._session_stem(conversation_id) + ".json", data, cancellation)
            return data["revision"]

    def committed_pair(self, conversation_id, created_at, revision, *, delivery=None):
        """Read the exact pair at a committed revision in the expected session."""
        with self._locked_session(conversation_id) as (data, entries):
            if data['created_at'] != _timestamp(created_at):
                raise ContinuityConflict('Session was deleted and replaced.')
            if delivery is not None:
                check_delivery(self, data, entries, delivery)
            first = 2 * (revision - 1)
            return entries[first:first + 2] if 0 < revision <= data['revision'] else ()

    def confirm_turn(self, conversation_id, created_at, revision, user, reply):
        """Resolve an ambiguous append without writing another exchange."""
        with self._locked_session(conversation_id) as (data, entries):
            if data['created_at'] != _timestamp(created_at) or not 0 < revision <= data['revision']:
                return False
            first = 2 * (revision - 1)
            exact = [self._record(entry, conversation_id, entries[first + index].created_at)
                     for index, entry in enumerate((user, reply))]
            if data['turns'][first:first + 2] != exact:
                return False
            _sync_directory(self._sessions_dir)
            return True

    def transcript(self, conversation_id: UUID) -> tuple[HistoryEntry, ...]:
        with self._locked_session(conversation_id) as (_, entries):
            return entries

    def _conversation_entries(self, data, entries, *, after=0):
        """Display assistant continuations at their original exchange boundary."""
        additions = {}
        if records := data.get('continuations'):
            conversation = _stored_uuid(data['conversation_id'])
            for value in records.values():
                if value['revision'] > after:
                    additions.setdefault(value['revision'], []).append(self._decode_entry(value['reply'], conversation))
        return tuple(entry for revision in range(after + 1, data['revision'] + 1)
                     for entry in (*entries[2 * (revision - 1):2 * revision], *additions.get(revision, ())))

    def commit_continuation(self, claim: DeliveryClaim, reply: HistoryEntry, cancellation: CancellationToken):
        task = str(claim.task.task_id)
        with self._locked_session(claim.conversation_id, cancellation) as (data, entries):
            if cancellation.turn_id != claim.target_turn_id or reply.turn_id != claim.target_turn_id:
                raise ContinuityConflict('Analytical continuation does not match its target.')
            check_delivery(self, data, entries, claim)
            records = data.setdefault('continuations', {})
            records[task] = {'revision': data['revision'], 'reply': self._record(reply, claim.conversation_id, self._clock())}
            data['updated_at'] = _timestamp(self._clock())
            self._validate(data, claim.conversation_id)
            _publish(self._sessions_dir, self._session_stem(claim.conversation_id) + '.json', data, cancellation)

    def continuation_committed(self, claim: DeliveryClaim):
        with self._locked_session(claim.conversation_id) as (data, _):
            saved = data.get('continuations', {}).get(str(claim.task.task_id))
            return (claim.profile_id == self.profile_id and claim.session_created_at == _date(data['created_at'])
                    and saved is not None and saved['reply']['turn_id'] == str(claim.target_turn_id))

    def snapshot(
        self, conversation_id: UUID, *, max_recent_turns: int, cancellation: CancellationToken,
    ) -> ContextSnapshot:
        if type(max_recent_turns) is not int or max_recent_turns < 1:
            raise ValueError("Recent context must allow at least one turn.")
        with self._locked_session(conversation_id, cancellation) as (data, entries):
            selected = tuple(entry for entry in self._conversation_entries(
                data, entries, after=max(0, data['revision'] - max_recent_turns))
                if entry.role == 'user' or entry.outcome == 'completed')
            cancellation.raise_if_cancelled()
            return ContextSnapshot(conversation_id, data["revision"], recent=tuple(selected), profile_id=self.profile_id)

    def delete_session(
        self, conversation_id: UUID, *, expected_revision: int | None = None,
        cancellation: CancellationToken | None = None,
    ) -> None:
        _expected_revision(expected_revision)
        with self._locked_session(conversation_id, cancellation) as (data, _entries):
            if expected_revision is not None and expected_revision != data["revision"]:
                raise ContinuityConflict("Session revision changed; deletion was not applied.")
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            # Dependent memory is redacted first, under this same profile lock.
            # A failed unlink may conservatively leave history without memory,
            # but cannot leave deleted history backing an active memory record.
            _delete_source_memories(self, conversation_id, cancellation)
            _delete_session_summary(self, conversation_id)
            delete_session_findings(self, conversation_id, data['created_at'])
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            os.unlink(self._session_stem(conversation_id) + ".json", dir_fd=self._sessions_dir)
            _sync_directory(self._sessions_dir)
            if cancellation is not None:
                cancellation.raise_if_cancelled()

    def close(self) -> None:
        self._approval_cache = None
        self._sibling_cache.clear()
        self._semantic_recall.clear()
        self._analysis_recall.clear()
        self._exchange_recall.clear()
        while self._descriptors:
            os.close(self._descriptors.pop())

    def __enter__(self) -> "JSONContinuityStore":
        return self

    def __exit__(self, *_exception) -> None:
        self.close()
