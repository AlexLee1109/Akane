"""Private durable findings for accepted detached tasks.

The scheduler still owns availability and the runtime epoch. Findings are
archived separately from the transcript and disappear when their session is deleted.
"""

from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import os
from uuid import UUID

from ..contracts import ContextRecord, ContextSnapshot, DelegationRequest, DelegationResult, DetachedBinding, user_source_turn
from ..provenance import SourceAttribution
from .json_store import _date, _directory, _identifier, _keys, _publish, _read, _regular, _sync_directory, _timestamp
from .memory import _load as _load_memories
from .store import ContinuityConflict


@contextmanager
def _finding_directory(store, *, create=False):
    descriptor = (_directory(store._profile_dir, 'findings') if create else os.open(
        'findings', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=store._profile_dir))
    try:
        if os.fstat(descriptor).st_mode & 0o077:
            raise ValueError('Finding directory must be private (0700).')
        yield descriptor
    finally:
        os.close(descriptor)


def delivery_uri(task_id):
    return f'urn:akane:task:{_identifier(task_id)}'


def earlier_task_source(entries, turn_id, *, through_revision=None):
    stop = len(entries) if through_revision is None else 2 * through_revision
    for index in range(0, stop, 2):
        entry = entries[index]
        if entry.turn_id == turn_id:
            record = ContextRecord(entry.text, (entry.source,))
            if user_source_turn(record) == turn_id:
                return record
    raise ContinuityConflict('The attached message must be an earlier user turn in this conversation.')


def checked_task_pair(store, request, pair):
    if (request.snapshot.profile_id != store.profile_id or len(pair) != 2
            or pair[0].turn_id != request.turn_id or pair[0].text != request.task
            or (pair[0].source,) != request.source_context[0].sources
            or sha256(pair[0].text.encode()).hexdigest() != request.detached.source_sha256
            or pair[1].outcome != 'completed' or not pair[1].text.strip()):
        raise ContinuityConflict('The exact acknowledged source exchange is unavailable.')
    return pair


def checked_task_origin(store, data, entries, request):
    revision = request.snapshot.revision + 1
    if data['created_at'] != _timestamp(request.session_created_at):
        raise ContinuityConflict('The exact acknowledged source exchange is unavailable.')
    pair = checked_task_pair(store, request, entries[2 * (revision - 1):2 * revision])
    support = request.supporting_source
    if support is not None and earlier_task_source(
            entries, user_source_turn(support), through_revision=revision - 1) != support:
        raise ContinuityConflict('The authorized supporting message changed.')
    if request.reasoning_context.recent:
        earlier = {entry.source: entry.text for entry in entries[:2 * (revision - 1)]
                   if entry.outcome == 'completed'}
        if any(earlier.get(record.sources[0]) != record.text for record in request.reasoning_context.recent):
            raise ContinuityConflict('Recent reasoning context changed or belongs to another turn.')
    return pair


def check_reasoning_context(store, memories, request, cancellation):
    """Recheck the origin and approvals acquired before a queued or cold load."""
    with store._locked(cancellation):
        data, entries = store._load(request.conversation_id)
        checked_task_origin(store, data, entries, request)
        if request.reasoning_context.memories:
            _, records = _load_memories(store)
            active = {record.memory_id: record for record in records if record.status == 'active'}
            archives = {}
            for evidence in request.reasoning_context.memories:
                record = active.get(evidence.memory_id)
                if (record is None or record.content != evidence.record.text
                        or (record.source.attribution,) != evidence.record.sources
                        or (record.details.framing if record.details else None) != evidence.framing):
                    raise ContinuityConflict('Approved reasoning context changed before execution.')
                memories._record_source(record, archives)
        cancellation.raise_if_cancelled()


def archive_finding(store, request, finding, cancellation):
    """Publish a validated result against the same durable source revision."""
    session_id = _identifier(request.conversation_id)
    task_id = _identifier(request.request_id)
    created_at = _timestamp(request.session_created_at)
    revision = request.snapshot.revision + 1
    receipt = {'runtime_epoch': _identifier(request.detached.runtime_epoch), 'origin_turn_id': _identifier(request.turn_id),
               'source_revision': revision, 'source_sha256': request.detached.source_sha256, 'finding': asdict(finding)}
    if request.supporting_source is not None:
        support = request.supporting_source
        receipt['support'] = {'turn_id': str(user_source_turn(support)),
                              'sha256': sha256(support.text.encode()).hexdigest()}
    if request.detached.context_sources:
        receipt['context_sources'] = [asdict(source) for source in request.detached.context_sources]
    # JSON arrays must have the same representation on initial write and retry.
    receipt['finding']['sources'] = list(receipt['finding']['sources'])
    scope = {'schema_version': 1, 'conversation_id': session_id, 'session_created_at': created_at}
    with store._locked(cancellation):
        session, entries = store._load(request.conversation_id)
        checked_task_origin(store, session, entries, request)
        with _finding_directory(store, create=True) as directory:
            filename = session_id + '.json'
            try:
                archive = _read(directory, filename)
            except FileNotFoundError:
                archive = {**scope, 'findings': {}}
            _keys(archive, set(scope) | {'findings'})
            if any(archive[key] != value for key, value in scope.items()) or not isinstance(archive['findings'], dict):
                raise ContinuityConflict('Finding archive belongs to another session.')
            previous = archive['findings'].get(task_id)
            if previous is not None:
                if {key: value for key, value in previous.items() if key != 'completed_at'} != receipt:
                    raise ContinuityConflict('Task already has a different archived finding.')
                return
            receipt['completed_at'] = _timestamp(store._clock())
            archive['findings'][task_id] = receipt
            # The caller holds the scheduler condition. Once this check passes,
            # complete the local write even if a lease deadline expires during fsync.
            cancellation.raise_if_cancelled()
            _publish(directory, filename, archive, None)


def recover_findings(store, session, runtime_epoch):
    """Rebind a prior runtime's unconsumed, restart-capable receipts."""
    with store._locked():
        data, entries = store._load(session.conversation_id)
        created_at = _timestamp(session.created_at)
        if data['created_at'] != created_at:
            return ()
        try:
            with _finding_directory(store) as directory:
                archive = _read(directory, f'{session.conversation_id}.json')
        except FileNotFoundError:
            return ()
        _keys(archive, {'schema_version', 'conversation_id', 'session_created_at', 'findings'})
        if (type(archive['schema_version']) is not int or archive['schema_version'] != 1
                or archive['conversation_id'] != str(session.conversation_id)
                or archive['session_created_at'] != created_at or not isinstance(archive['findings'], dict)):
            raise ContinuityConflict('Finding archive belongs to another session.')
        delivered = {entry.source.uri for entry in entries
                     if entry.role == 'assistant' and entry.outcome == 'completed' and entry.source.uri}
        # Phase 7B9 records have no durable delivery marker. They remain archived
        # but cannot safely be offered again after a restart.
        recovered = []
        for identifier, record in archive['findings'].items():
            task_id = UUID(identifier)
            if (not isinstance(record, dict) or 'completed_at' not in record
                    or delivery_uri(task_id) in delivered or record['runtime_epoch'] == str(runtime_epoch)):
                continue
            fields = {'runtime_epoch', 'origin_turn_id', 'source_revision', 'source_sha256', 'finding', 'completed_at'}
            _keys(record, fields | ({'support', 'context_sources'} & record.keys()))
            revision = record['source_revision']
            original_epoch = UUID(record['runtime_epoch'])
            if (type(revision) is not int or not 0 < revision <= data['revision']
                    or str(original_epoch) != record['runtime_epoch']
                    or str(task_id) != identifier or record['origin_turn_id'] != identifier):
                raise ContinuityConflict('Archived task origin is invalid.')
            source = entries[2 * (revision - 1)]
            sources = (ContextRecord(source.text, (source.source,)),)
            if 'support' in record:
                support = record['support']
                _keys(support, {'turn_id', 'sha256'})
                earlier = earlier_task_source(entries, UUID(support['turn_id']), through_revision=revision - 1)
                if sha256(earlier.text.encode()).hexdigest() != support['sha256']:
                    raise ContinuityConflict('The exact archived supporting message is unavailable.')
                sources += (earlier,)
            finding = record['finding']
            _keys(finding, {'text', 'sources'})
            request = DelegationRequest(task_id, session.conversation_id, task_id, source.text,
                ContextSnapshot(session.conversation_id, revision - 1, profile_id=store.profile_id),
                source_turn_id=task_id, source_context=sources,
                session_created_at=session.created_at, detached=DetachedBinding(runtime_epoch, record['source_sha256'],
                    tuple(SourceAttribution(**item) for item in record.get('context_sources', ()))))
            payload = DelegationResult(task_id, session.conversation_id, task_id, 'completed',
                (ContextRecord(finding['text'], tuple(SourceAttribution(**item) for item in finding['sources'])),))
            recovered.append((request, payload, _date(record['completed_at'])))
        return tuple(sorted(recovered, key=lambda row: row[2], reverse=True))


def delete_session_findings(store, session_id):
    """Remove a session's findings while the caller holds the profile lock."""
    try:
        with _finding_directory(store) as directory:
            filename = _identifier(session_id) + '.json'
            descriptor = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                _regular(descriptor)
            finally:
                os.close(descriptor)
            os.unlink(filename, dir_fd=directory)
            _sync_directory(directory)
    except FileNotFoundError:
        return
