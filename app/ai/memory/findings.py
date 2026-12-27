"""Private durable findings for accepted detached tasks.

The scheduler still owns availability and the runtime epoch. Findings are
archived separately from the transcript and disappear when their session is deleted.
Mismatched historical archives are preserved under an orphaned filename and
never recovered into a different session.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import islice
import json
import os
from uuid import uuid4

from ..reasoning.findings import validate_finding_text
from ..contracts import (
    ContextRecord, ContextSnapshot, DelegationRequest, DelegationResult, DetachedBinding, HistoricalAnalysis,
    ReasoningContext, ReasoningMemory, required_finding_sources, user_source_turn, SourceAttribution,
)
from ..reasoning.tasks import PRODUCTION_AUTODELEGATION_LIMITS
from .files import (
    ContinuityConflict, SessionNotFound, _archive_directory, _date, _identifier, _keys, _publish, _read,
    _regular, _stored_uuid, _sync_directory, _timestamp,
)
from .memory import (JSONMemoryStore, _drafts, _load as _load_memories, credential_bearing, inactive_ids,
                     inactive_turns, turn_digest)
from .retrieval import MAX_INDEXED_RECORDS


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


def committed_origin(store, request, *, delivery=None):
    if delivery or (request.supporting_source is None and not request.reasoning_context.recent):
        pair = store.committed_pair(request.conversation_id, request.session_created_at,
                                    request.snapshot.revision + 1, delivery=delivery)
        return checked_task_pair(store, request, pair)
    with store._locked_session(request.conversation_id) as (data, entries):
        return checked_task_origin(store, data, entries, request)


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
    if (data['created_at'] != _timestamp(request.session_created_at)
            or data['conversation_id'] != str(request.conversation_id) or data['profile_id'] != str(store.profile_id)):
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
    with store._locked_session(request.conversation_id, cancellation) as (data, entries):
        checked_task_origin(store, data, entries, request)
        context = request.reasoning_context
        archives = {}
        if context.analysis or context.history or context.memories or context.recent:
            try:
                if context.analysis or context.history:
                    memory_data, records = memories._state(source_archive=(data, entries), archives=archives, repair=False)
                else:
                    memory_data, records = _load_memories(store)
            except (OSError, TypeError, ValueError):
                # The task origin and required support are already verified.
                return replace(context, recent=(), memories=(), analysis=None, history=())
        if context.recent:
            inactive = inactive_ids(store._session(data), entries, inactive_turns(records))
            blocked = {entry.source for entry in entries if entry.turn_id in inactive}
            context = replace(context, recent=tuple(r for r in context.recent if r.sources[0] not in blocked))
        if context.analysis or context.history:
            history = historical_evidence(store, data, entries, memory_data, records, (), cancellation)
            if context.analysis not in history.findings:
                context = replace(context, analysis=None)
            permitted = {ContextRecord(e.text, (e.source,)) for pair in history.pairs for e in pair}
            if context.analysis and context.analysis.source in history.replies:
                permitted.add(history.replies[context.analysis.source])
            if not permitted.issuperset(context.history):
                context = replace(context, history=())
        if context.memories:
            by_id = {record.memory_id: record for record in records}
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
                memories._source(record, archives)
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
        # A transcript source alone cannot distinguish an approved span from
        # dialogue after the editor redacts its content and attribution.
        receipt['memory_ids'] = [str(m.memory_id) for m in request.reasoning_context.memories
                                 if m.record.sources[0] in used]
    # JSON arrays must have the same representation on initial write and retry.
    receipt['finding']['sources'] = list(receipt['finding']['sources'])
    scope = {'schema_version': 1, 'conversation_id': session_id, 'session_created_at': created_at}
    with store._locked_session(request.conversation_id, cancellation) as (session, entries):
        checked_task_origin(store, session, entries, request)
        _check_pending_sources(store, session, entries, receipt, used, cancellation)
        receipt['evidence_sha256'] = _receipt_digest(receipt, store._session(session), entries)
        with _archive_directory(store, 'findings', create=True) as directory:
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


def _receipts(store, session):
    scope = {'schema_version': 1, 'conversation_id': str(session.conversation_id),
             'session_created_at': _timestamp(session.created_at)}
    with _archive_directory(store, 'findings') as directory:
        archive = _read(directory, store._session_stem(session.conversation_id) + '.json')
    if not _archive_matches_scope(archive, scope):
        raise ContinuityConflict('Finding archive belongs to another session.')
    return archive


def withdraw_finding(store, request):
    """Persist explicit scheduler invalidation without erasing the original result."""
    if request.snapshot.profile_id != store.profile_id:
        raise ContinuityConflict('Cannot withdraw another profile’s finding.')
    with store._locked():
        try:
            data, _ = store._load(request.conversation_id)
        except SessionNotFound:
            return
        session = store._session(data)
        if session.created_at != request.session_created_at:
            return
        archive = _receipts(store, session)
        record = archive['findings'].get(str(request.request_id))
        if not isinstance(record, dict) or record.get('source_sha256') != request.detached.source_sha256:
            raise ContinuityConflict('Finding origin changed.')
        record['invalidated'] = True
        with _archive_directory(store, 'findings') as directory:
            _publish(directory, store._session_stem(request.conversation_id) + '.json', archive, None)


def _delivered(data, entries):
    delivered = {entry.source.uri for entry in entries
                 if entry.role == 'assistant' and entry.outcome == 'completed' and entry.source.uri}
    delivered.update(f'urn:akane:task:{task}' for task in data.get('continuations', ()))
    return delivered


def recover_findings(store, session, runtime_epoch):
    """Rebind a prior runtime's unconsumed, restart-capable receipts."""
    if store.profile_id != session.profile_id:
        raise ContinuityConflict('Finding recovery belongs to another profile.')
    with store._locked_session(session.conversation_id) as (data, entries):
        if data['created_at'] != _timestamp(session.created_at):
            return ()
        try:
            archive = _receipts(store, session)
        except FileNotFoundError:
            return ()
        except (OSError, ValueError, ContinuityConflict, RecursionError):
            print('[Akane:warning] Ignoring an invalid finding archive; data preserved.', flush=True)
            return ()
        delivered = _delivered(data, entries)
        # Phase 7B9 records have no durable delivery marker. They remain archived
        # but cannot safely be offered again after a restart.
        recovered = []
        for identifier, record in archive['findings'].items():
            try:
                if delivery_uri(_stored_uuid(identifier)) in delivered:
                    continue
                row = _read_finding(store, session, data, entries, identifier, record, runtime_epoch)
                if row:
                    request, payload, completed = row
                    context = _check_pending_sources(store, data, entries, record,
                                                     request.detached.context_sources, restore=True,
                                                     current_receipts=archive['findings'])
                    if context:
                        row = replace(request, reasoning_context=context), payload, completed
            except (ContinuityConflict, OSError, TypeError, ValueError, RecursionError):
                print('[Akane:warning] Ignoring an invalid archived finding; data preserved.', flush=True)
                continue
            if row is not None:
                recovered.append(row)
        return tuple(sorted(recovered, key=lambda row: row[2], reverse=True))


def _read_finding(store, session, data, entries, identifier, record, runtime_epoch=None, *, inspect_legacy=False):
    task_id = _stored_uuid(identifier)
    if not isinstance(record, dict):
        raise ValueError('Invalid finding receipt.')
    if 'invalidated' in record or ('completed_at' not in record and not inspect_legacy):
        return None
    fields = {'runtime_epoch', 'origin_turn_id', 'source_revision', 'source_sha256', 'finding'}
    if 'completed_at' in record:
        fields.add('completed_at')
    _keys(record, fields | ({'support', 'context_sources', 'memory_ids', 'evidence_sha256'} & record.keys()))
    epoch = _stored_uuid(record['runtime_epoch'])
    if epoch == runtime_epoch:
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
    validate_finding_text(finding['text'], PRODUCTION_AUTODELEGATION_LIMITS.result_characters)
    if (not isinstance(finding['sources'], list) or not isinstance(record.get('context_sources', []), list)
            or not isinstance(record.get('memory_ids', []), list) or len(record.get('memory_ids', [])) > 2
            or (record.get('memory_ids') and not record.get('context_sources'))
            or len(finding['sources']) != 1 + len(sources) + len(record.get('context_sources', []))):
        raise ValueError('Invalid archived finding sources.')
    request = DelegationRequest(task_id, session.conversation_id, task_id, source.text,
        ContextSnapshot(session.conversation_id, revision - 1, profile_id=store.profile_id),
        source_turn_id=task_id, source_context=sources,
        session_created_at=session.created_at, detached=DetachedBinding(runtime_epoch or epoch, record['source_sha256'],
            tuple(_finding_source(item) for item in record.get('context_sources', ()))))
    checked_task_origin(store, data, entries, request)
    scoped = any(s.uri and s.uri.startswith('urn:akane:history:') for s in request.detached.context_sources)
    if (scoped or 'evidence_sha256' in record) and record.get('evidence_sha256') != _receipt_digest(record, session, entries):
        raise ContinuityConflict('Archived evidence changed.')
    attributed = tuple(_finding_source(item) for item in finding['sources'])
    if attributed != (*required_finding_sources(request), *request.detached.context_sources):
        raise ValueError('Invalid archived finding provenance.')
    if 'completed_at' not in record:
        return None  # Offline inspection cannot make an undated receipt deliverable.
    payload = DelegationResult(task_id, session.conversation_id, task_id, 'completed',
        (ContextRecord(finding['text'], attributed),))
    return request, payload, _date(record['completed_at'])


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def bound_source(session, source, payload):
    # Keep the original owner and source ID. Only the host sees this incarnation/content binding.
    digest = _digest([_timestamp(session.created_at), payload])
    return replace(source, uri=f'urn:akane:history:{session.profile_id}:{session.conversation_id}:{digest}')


def _receipt_digest(receipt, session, entries):
    inputs = []
    if receipt.get('context_sources'):
        local = {entry.source: entry.text for entry in entries if entry.outcome == 'completed'}
        inputs = [local.get(_finding_source(item)) for item in receipt['context_sources']]
    fields = {k: v for k, v in receipt.items() if k not in ('completed_at', 'evidence_sha256')}
    return _digest([str(session.profile_id), str(session.conversation_id), _timestamp(session.created_at), fields, inputs])


@dataclass
class HistoricalEvidence:
    findings: tuple[HistoricalAnalysis, ...]
    pairs: list
    replies: dict
    support: dict
    archives: list
    followups: set[SourceAttribution]


def _approvals(receipt, used, active, deleted):
    if 'memory_ids' not in receipt and used:
        # A legacy turn reference cannot distinguish dialogue from a redacted approval.
        return None if deleted else set(active.values())
    required = {active.get(_stored_uuid(value)) for value in receipt.get('memory_ids', ())}
    return required if required.issubset(used) else None


def _check_pending_sources(store, data, entries, receipt, used, cancellation=None, *, restore=False, current_receipts=None):
    """Recheck the fitted subset while holding the same lock as the receipt or transcript."""
    if not used:
        return
    memories = JSONMemoryStore(store, initialize=False)
    memory_data, records = memories._state(source_archive=(data, entries), repair=False)
    active = {m.memory_id: m.source.attribution for m in records if m.status == 'active'}
    approvals = _approvals(receipt, used, active, any(m.deletion for m in records))
    if approvals is None or any(m.source and m.status != 'active' and m.source.attribution in used for m in records):
        raise ContinuityConflict('An approved finding source is no longer available.')
    inactive = inactive_ids(store._session(data), entries, inactive_turns(records))
    local = {e.source for e in entries[:2 * (receipt['source_revision'] - 1)]
             if e.outcome == 'completed' and e.turn_id not in inactive
             and not (e.source.uri or '').startswith('urn:akane:history:')}
    required = set(used) - approvals - local
    analyses, earlier = {}, {}
    if required:
        history = historical_evidence(store, data, entries, memory_data, records, (), cancellation,
                                      current_receipts=current_receipts)
        analyses = {item.source: item for item in history.findings}
        earlier = {e.source: e.text for pair in history.pairs for e in pair}
        earlier.update((r.sources[0], r.text) for r in history.replies.values())
        if not required <= analyses.keys() | earlier.keys():
            raise ContinuityConflict('Historical evidence is no longer available.')
    # Only modern receipts bind the fitted subset and distinguish approvals from dialogue.
    if restore and 'evidence_sha256' in receipt and 'memory_ids' in receipt:
        quotes = {m.source.attribution: m for m in records if str(m.memory_id) in receipt['memory_ids']}
        dialogue = {e.source: e.text for e in entries if e.source in local and e.source in used}
        return ReasoningContext(
            tuple(ContextRecord(dialogue[s], (s,)) for s in used if s in dialogue and s not in quotes),
            tuple(ReasoningMemory.from_record(quotes[s]) for s in used if s in quotes),
            next((analyses[s] for s in used if s in analyses), None),
            tuple(ContextRecord(earlier[s], (s,)) for s in used if s in earlier))


def check_delivery(store, data, entries, claim):
    """Require a still-pending, valid archive at claim time and at the atomic write."""
    session = store._session(data)
    task = claim.task.task_id
    if (session.profile_id != claim.profile_id or session.conversation_id != claim.conversation_id
            or session.created_at != claim.session_created_at or session.revision != claim.expected_revision
            or delivery_uri(task) in _delivered(data, entries)):
        raise ContinuityConflict('Analytical delivery no longer owns this exchange.')
    try:
        receipts = _receipts(store, session)['findings']
        receipt = receipts.get(str(task))
        row = _read_finding(store, session, data, entries, str(task), receipt)
        if (not row or receipt['source_sha256'] != claim.source_sha256
                or sha256(row[1].findings[0].text.encode()).hexdigest() != claim.finding_sha256):
            raise ContinuityConflict('The claimed finding changed or was withdrawn.')
        _check_pending_sources(store, data, entries, receipt, row[0].detached.context_sources,
                               current_receipts=receipts)
    except (FileNotFoundError, TypeError, ValueError, RecursionError) as error:
        raise ContinuityConflict('The claimed finding is unavailable.') from error


def historical_evidence(store, data, entries, memory_data, records, excluded, cancellation, siblings=None, *,
                        current_receipts=None):
    """One locked, read-only window. Never recover jobs while looking up evidence."""
    current = store._session(data)
    if siblings is None:
        siblings = store._other_sessions(current.conversation_id, cancellation)
    archives = [(data, entries), *siblings]
    active = {m.memory_id: m.source.attribution for m in records
              if m.status == 'active' and m.memory_id not in excluded}
    blocked = {m.source.attribution for m in records if m.source and m.memory_id not in active}
    pending = {d.source.attribution for d in _drafts(memory_data) if d.source}
    deleted = {m.deletion.excluded_turn for m in records if m.deletion}
    inactive = inactive_turns(records, set(excluded))
    origins, exchanges, support = [], [], {}
    for document, turns in archives:
        session = store._session(document)
        delivered = _delivered(document, turns)
        if delivered:
            try:
                receipts = (current_receipts if document is data and current_receipts is not None
                            else _receipts(store, session)['findings'])
            except (OSError, ValueError, ContinuityConflict, RecursionError):
                receipts = {}
            withheld = inactive_ids(session, turns, inactive)
            local = {e.source: i // 2 for i, e in enumerate(turns)
                     if e.outcome == 'completed' and e.turn_id not in withheld}
            support.update((e.source, e.text) for e in turns[::2]
                           if e.turn_id not in withheld and e.source == replace(e, attribution=None).source)
            users = (turns[i] for i in range(len(turns)-2, -1, -2)
                     if turns[i].turn_id not in withheld and delivery_uri(turns[i].turn_id) in delivered)
            for user in islice(users, MAX_INDEXED_RECORDS):
                origins.append((user.created_at, session, document, turns, receipts.get(str(user.turn_id)), user, local))
            origins.sort(key=lambda item: item[0])
            del origins[:-MAX_INDEXED_RECORDS]
        if len(archives) == 1:
            continue
        boundaries = {row['revision'] for row in document.get('continuations', {}).values()}
        for i in range(max(0, len(turns) - 2 * MAX_INDEXED_RECORDS), len(turns), 2):
            user, reply = turns[i:i+2]
            # Short user sources are detached acknowledgments, including jobs without receipts.
            if (reply.outcome != 'completed' or user.source in blocked or user.source in pending
                    or turn_digest(session.conversation_id, session.created_at, user.turn_id) in deleted
                    or any(e.source != replace(e, attribution=None).source or not e.text.strip()
                           or len(e.text) > 1000 or credential_bearing(e.text, None) for e in (user, reply))):
                continue
            exchanges.append((user.created_at, session, document, i, (user, reply), i // 2 in boundaries))

    permitted, pairs, replies = set(), [], {}
    followups = set()
    approved_sources = set(active.values())
    for _, session, document, i, pair, follows_delivery in sorted(exchanges, key=lambda x: x[0])[-MAX_INDEXED_RECORDS:]:
        payload = document['turns'][i:i+2]
        bound = tuple(replace(e, attribution=bound_source(session, e.source, payload)) for e in pair)
        permitted.update(e.source for e in bound)
        if session.conversation_id != current.conversation_id and pair[0].source not in approved_sources:
            pairs.append(bound)
            if follows_delivery:
                followups.add(bound[0].source)

    candidates = {}
    for _, session, document, turns, receipt, user, local in origins:
        if cancellation:
            cancellation.raise_if_cancelled()
        try:
            key = str(user.turn_id)
            row = _read_finding(store, session, document, turns, key, receipt)
            if row is None:
                continue
            request, payload, _ = row
            # An explicit attachment authorized the original task. Automatic
            # reuse of its conclusion still depends on that turn's eligibility.
            if request.supporting_source and turn_digest(
                    session.conversation_id, session.created_at, user_source_turn(request.supporting_source)) in inactive:
                continue
            finding = payload.findings[0]
            used = request.detached.context_sources
            approvals = _approvals(receipt, used, active, deleted)
            if approvals is None or blocked.intersection(finding.sources) or any(s in pending for s in used):
                continue
            if credential_bearing(request.task, None) or credential_bearing(finding.text, None):
                continue
            cid = session.conversation_id
            dependencies = set()
            for source in used:
                if source in approvals or (not source.uri and local.get(source, session.revision) < request.snapshot.revision):
                    continue
                # Old unqualified L2 IDs may resolve only inside their own session.
                dependencies.add((cid, source) if source.owner == 'l2' and not source.uri else source)
            raw = finding.sources[0]
            scoped = bound_source(session, raw, receipt)
            analysis = HistoricalAnalysis(user.turn_id, request.task, finding,
                                          scoped if cid != current.conversation_id else None)
            public = document.get('continuations', {}).get(key)
            response = None
            if public and public['revision'] >= receipt['source_revision']:
                reply = store._decode_entry(public['reply'], cid)
                if (reply.source.source_id == replace(reply, attribution=None).source.source_id
                        and len(reply.text) <= 1000 and not credential_bearing(reply.text, None)):
                    response = ContextRecord(reply.text, (bound_source(session, reply.source, public),))
            candidates[scoped] = (analysis, dependencies, (cid, raw), response)
        except (ContinuityConflict, KeyError, TypeError, ValueError, RecursionError):
            continue

    # Sessions may interleave. Only release descendants of already verified roots.
    waiting = dict(candidates)
    while waiting:
        ready = [key for key, (_, dependencies, _, _) in waiting.items() if dependencies <= permitted]
        if not ready:
            break
        for key in ready:
            analysis, _, local_key, response = waiting.pop(key)
            permitted.update((key, local_key))
            if response:
                permitted.update(response.sources)
                if analysis.origin:
                    replies[analysis.source] = response
    findings = tuple(row[0] for key, row in candidates.items() if key not in waiting)
    return HistoricalEvidence(findings, pairs, replies, support, archives, followups)


def _finding_source(item):
    _keys(item, {'owner', 'source_id', 'uri'})
    if not isinstance(item['source_id'], str) or (item['uri'] is not None and not isinstance(item['uri'], str)):
        raise ValueError('Invalid archived finding source.')
    return SourceAttribution(**item)


def delete_session_findings(store, session_id, created_at):
    """Remove a session's findings while the caller holds the profile lock."""
    try:
        with _archive_directory(store, 'findings') as directory:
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
