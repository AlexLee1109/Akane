"""Private durable findings for accepted detached tasks.

The scheduler still owns availability and the runtime epoch. Findings are
archived separately from the transcript and disappear when their session is deleted.
Mismatched historical archives are preserved under an orphaned filename and
never recovered into a different session.
"""

from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
import os
from uuid import UUID, uuid4

from ..contracts import (ContextRecord, ContextSnapshot, DelegationRequest, DelegationResult, DetachedBinding,
                         required_finding_sources, user_source_turn)
from ..provenance import SourceAttribution
from .json_store import (_date, _directory, _identifier, _keys, _publish, _read, _regular, _stored_uuid,
                         _sync_directory, _timestamp)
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
    for entry in entries[:stop]:
        if entry.role == 'user' and entry.turn_id == turn_id:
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
        context = request.reasoning_context
        if context.memories:
            try:
                _, records = _load_memories(store)
            except (OSError, TypeError, ValueError):
                # The task origin and required support are already verified.
                # An unreadable optional store cannot authorize any injection.
                return replace(context, memories=())
            by_id = {record.memory_id: record for record in records}
            archives = {}
            active = []
            for evidence in context.memories:
                record = by_id.get(evidence.memory_id)
                if (record is None or record.content != evidence.record.text
                        or (record.source.attribution,) != evidence.record.sources
                        or (record.details.framing if record.details else None) != evidence.framing
                        or evidence.stated_on not in (None, record.source.turn_created_at.date())
                        or evidence.event_date not in (None, record.details.event_date if record.details else None)):
                    raise ContinuityConflict('Approved reasoning context changed before execution.')
                if record.status == 'superseded':
                    continue
                memories._record_source(record, archives)
                active.append(evidence)
            context = replace(context, memories=tuple(active))
        cancellation.raise_if_cancelled()
        return context


def _archive_matches_scope(archive, scope):
    """Reject foreign incarnations before inspecting or trusting any finding."""
    _keys(archive, set(scope) | {'findings'})
    if (archive['conversation_id'] != scope['conversation_id']
            or archive['session_created_at'] != scope['session_created_at']):
        return False
    if (type(archive['schema_version']) is not int or archive['schema_version'] != scope['schema_version']
            or not isinstance(archive['findings'], dict)):
        raise ContinuityConflict('Invalid finding archive for the current session.')
    return True


def _preserve_archive(directory, filename):
    descriptor = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        _regular(descriptor)
    finally:
        os.close(descriptor)
    orphan = f'{filename.removesuffix(".json")}.orphaned-{uuid4()}.json'
    os.rename(filename, orphan, src_dir_fd=directory, dst_dir_fd=directory)
    _sync_directory(directory)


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
    used = finding.sources[len(required_finding_sources(request)):]
    if used:
        receipt['context_sources'] = [asdict(source) for source in used]
    # JSON arrays must have the same representation on initial write and retry.
    receipt['finding']['sources'] = list(receipt['finding']['sources'])
    scope = {'schema_version': 1, 'conversation_id': session_id, 'session_created_at': created_at}
    with store._locked(cancellation):
        session, entries = store._load(request.conversation_id)
        checked_task_origin(store, session, entries, request)
        with _finding_directory(store, create=True) as directory:
            filename = store._session_stem(request.conversation_id) + '.json'
            try:
                archive = _read(directory, filename)
                matches = _archive_matches_scope(archive, scope)
            except FileNotFoundError:
                archive = {**scope, 'findings': {}}
                matches = True
            except (ContinuityConflict, ValueError):
                matches = False
            if not matches:
                cancellation.raise_if_cancelled()
                _preserve_archive(directory, filename)
                print('[Akane:warning] Preserved an invalid finding archive; creating a current-session archive.',
                      flush=True)
                archive = {**scope, 'findings': {}}
            previous = archive['findings'].get(task_id)
            if previous is not None:
                if (not isinstance(previous, dict)
                        or {key: value for key, value in previous.items() if key != 'completed_at'} != receipt):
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
    if store.profile_id != session.profile_id:
        raise ContinuityConflict('Finding recovery belongs to another profile.')
    with store._locked():
        data, entries = store._load(session.conversation_id)
        created_at = _timestamp(session.created_at)
        if data['created_at'] != created_at:
            return ()
        scope = {'schema_version': 1, 'conversation_id': str(session.conversation_id),
                 'session_created_at': created_at}
        try:
            with _finding_directory(store) as directory:
                archive = _read(directory, store._session_stem(session.conversation_id) + '.json')
            if not _archive_matches_scope(archive, scope):
                raise ContinuityConflict('Finding archive belongs to another session.')
        except FileNotFoundError:
            return ()
        except (OSError, ValueError, ContinuityConflict):
            print('[Akane:warning] Ignoring an invalid finding archive; data preserved.', flush=True)
            return ()
        delivered = {entry.source.uri for entry in entries
                     if entry.role == 'assistant' and entry.outcome == 'completed' and entry.source.uri}
        delivered.update(f'urn:akane:task:{task}' for task in data.get('continuations', ()))
        # Phase 7B9 records have no durable delivery marker. They remain archived
        # but cannot safely be offered again after a restart.
        recovered = []
        for identifier, record in archive['findings'].items():
            try:
                row = _recover_finding(store, session, runtime_epoch, data, entries, delivered, identifier, record)
            except (ContinuityConflict, TypeError, ValueError):
                print('[Akane:warning] Ignoring an invalid archived finding; data preserved.', flush=True)
                continue
            if row is not None:
                recovered.append(row)
        return tuple(sorted(recovered, key=lambda row: row[2], reverse=True))


def _recover_finding(store, session, runtime_epoch, data, entries, delivered, identifier, record):
    task_id = _stored_uuid(identifier)
    if not isinstance(record, dict):
        raise ValueError('Invalid finding receipt.')
    if 'completed_at' not in record or delivery_uri(task_id) in delivered:
        return None
    fields = {'runtime_epoch', 'origin_turn_id', 'source_revision', 'source_sha256', 'finding', 'completed_at'}
    _keys(record, fields | ({'support', 'context_sources'} & record.keys()))
    if _stored_uuid(record['runtime_epoch']) == runtime_epoch:
        return None
    revision = record['source_revision']
    if (type(revision) is not int or not 0 < revision <= data['revision'] or record['origin_turn_id'] != identifier):
        raise ContinuityConflict('Archived task origin is invalid.')
    source = entries[2 * (revision - 1)]
    sources = (ContextRecord(source.text, (source.source,)),)
    if 'support' in record:
        support = record['support']
        _keys(support, {'turn_id', 'sha256'})
        earlier = earlier_task_source(entries, _stored_uuid(support['turn_id']), through_revision=revision - 1)
        if sha256(earlier.text.encode()).hexdigest() != support['sha256']:
            raise ContinuityConflict('The exact archived supporting message is unavailable.')
        sources += (earlier,)
    finding = record['finding']
    _keys(finding, {'text', 'sources'})
    if not isinstance(finding['text'], str) or not finding['text'].strip():
        raise ValueError('Invalid archived finding text.')
    request = DelegationRequest(task_id, session.conversation_id, task_id, source.text,
        ContextSnapshot(session.conversation_id, revision - 1, profile_id=store.profile_id),
        source_turn_id=task_id, source_context=sources,
        session_created_at=session.created_at, detached=DetachedBinding(runtime_epoch, record['source_sha256'],
            tuple(_finding_source(item) for item in record.get('context_sources', ()))))
    checked_task_origin(store, data, entries, request)
    attributed = tuple(_finding_source(item) for item in finding['sources'])
    if attributed != (*required_finding_sources(request), *request.detached.context_sources):
        raise ValueError('Invalid archived finding provenance.')
    payload = DelegationResult(task_id, session.conversation_id, task_id, 'completed',
        (ContextRecord(finding['text'], attributed),))
    return request, payload, _date(record['completed_at'])


def _finding_source(item):
    _keys(item, {'owner', 'source_id', 'uri'})
    if not isinstance(item['source_id'], str) or (item['uri'] is not None and not isinstance(item['uri'], str)):
        raise ValueError('Invalid archived finding source.')
    return SourceAttribution(**item)


def delete_session_findings(store, session_id, created_at):
    """Remove a session's findings while the caller holds the profile lock."""
    try:
        with _finding_directory(store) as directory:
            identifier = _identifier(session_id)
            filename = store._session_stem(session_id) + '.json'
            scope = {'schema_version': 1, 'conversation_id': identifier, 'session_created_at': created_at}
            try:
                matches = _archive_matches_scope(_read(directory, filename), scope)
            except (ContinuityConflict, ValueError):
                matches = False
            if matches:
                os.unlink(filename, dir_fd=directory)
                _sync_directory(directory)
            else:
                _preserve_archive(directory, filename)
    except FileNotFoundError:
        return
