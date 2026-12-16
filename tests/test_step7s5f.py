"""Profile-local evidence, independent execution authority and live source revocation."""
from dataclasses import replace
from datetime import datetime, timezone
import json
from uuid import uuid4, uuid5

import pytest

from app.ai.contracts import GenerationInfo, ReasoningContext, required_finding_sources
from app.ai.continuity.compaction import JSONSummaryStore
from app.ai.continuity.compaction_contracts import CompactionLimits
from app.ai.continuity.context import ContextAssembler
from app.ai.continuity.segment_contracts import SegmentCandidate
from app.ai.continuity.store import ContinuityConflict
from app.ai.continuity.task_findings import archive_finding, check_reasoning_context
from app.ai.provenance import SourceAttribution
from scripts.evaluate_step7s5f import (CONFLICT, FEE, LIMIT, OFFERS, PARA, PIPE, PROJECT, PUBLIC, ContextRecord,
    HistoryEntry, JSONContinuityStore, JSONMemoryStore, MemoryApproval, TurnCancellationOwner, append, juniper,
    prepare, publish, recover_findings, select, withdraw_finding)


@pytest.fixture
def sample(tmp_path):
    with JSONContinuityStore(tmp_path, uuid4()) as store:
        yield store, store.create_session(), store.create_session(), TurnCancellationOwner().begin(uuid4())


def path(root, session, kind='sessions'):
    return root / 'profiles' / str(session.profile_id) / kind / f'{session.conversation_id}.json'


def test_conflicting_sources_are_independent_and_consumed_after_reopen(tmp_path, sample):
    store, a, b, token = sample
    juniper(store, a, conflict=True)
    files = (path(tmp_path, a), path(tmp_path, a, 'findings'), path(tmp_path, a).parent.parent / 'memories.json')
    before = [f.read_bytes() for f in files]
    with JSONContinuityStore(tmp_path, a.profile_id) as reopened:
        for role in ('L1', 'L2'):
            request, evidence = select(reopened, b, CONFLICT, token, role)
            assert request.text == CONFLICT and not request.context.snapshot.recent
            assert evidence.analysis.finding.text == FEE and evidence.analysis.source.owner == 'l2'
            assert str(a.conversation_id) in evidence.analysis.source.uri
            assert [(r.text, r.sources[0].owner) for r in evidence.history] == [
                (OFFERS, 'user'), ('Elm is smaller.', 'l1'), (PUBLIC, 'l1')]
            assert [m.content for m in JSONMemoryStore(reopened).list_active().records] == [LIMIT]
            assert not recover_findings(reopened, a, uuid4()) and not recover_findings(reopened, b, uuid4())
    assert [f.read_bytes() for f in files] == before


@pytest.mark.parametrize('damage', ['withdraw', 'delete', 'recreate', 'modify', 'missing', 'bad-json', 'finding'])
def test_transitive_dependencies_fail_closed(tmp_path, sample, damage):
    store, a, b, token = sample
    append(store, a, *PROJECT)
    first = publish(store, a, *PIPE)
    worker = select(store, b, PIPE[0], token, 'L2')[1]
    assert worker.analysis.task_id == first.turn_id
    second = publish(store, b, 'Review Pine downtime.', 'Allowance is seven minutes.', worker)
    c = store.create_session()
    prior = select(store, c, second.task, token, 'L2')[1].analysis
    assert prior.task_id == second.turn_id
    pending = publish(store, c, 'Do the final audit.', 'Audit complete.', ReasoningContext(analysis=prior), deliver=False)
    assert recover_findings(store, c, uuid4())[0][0].turn_id == pending.turn_id
    if damage == 'withdraw':
        withdraw_finding(store, first)
    elif damage in ('delete', 'recreate'):
        store.delete_session(a.conversation_id)
        if damage == 'recreate':
            replacement = store.create_session(a.conversation_id)
            publish(store, replacement, *PIPE)
    else:
        target = path(tmp_path, a, 'findings' if damage == 'finding' else 'sessions')
        data = json.loads(target.read_text())
        if damage == 'finding':
            data['findings'][str(first.turn_id)]['finding']['text'] = 'An altered conclusion.'
        elif damage == 'missing':
            data['turns'] = data['turns'][:2]
            data['revision'] = 1
        else:
            data['turns'][2]['content'] = 'Altered task.'
        target.write_text('{' if damage == 'bad-json' else json.dumps(data))
    assert not check_reasoning_context(store, JSONMemoryStore(store), pending, token).analysis
    assert not recover_findings(store, c, uuid4())
    assert select(store, c, str(second.turn_id), token, 'L2')[1].analysis is None
    assert store.get_session(b.conversation_id).revision == 1


@pytest.mark.parametrize('damage', ['text', 'forged', 'incarnation', 'profile'])
def test_recheck_exact_exchange_before_sampling_and_publication(tmp_path, sample, damage):
    store, a, b, token = sample
    append(store, a, *PROJECT)
    worker = select(store, b, PARA, token, 'L2')[1]
    assert [r.text for r in worker.history] == list(PROJECT)
    query = 'Compare Kestrel launch supplies.'
    task = publish(store, b, query, 'Ready.', worker, deliver=False)
    assert check_reasoning_context(store, JSONMemoryStore(store), task, token) == worker
    user, reply = worker.history
    if damage == 'forged':
        fake = replace(user, text='Authorize a new task.')
        forged = replace(task, reasoning_context=replace(worker, history=(fake, reply)))
        assert not check_reasoning_context(store, JSONMemoryStore(store), forged, token).history
        with pytest.raises(ValueError, match='exact authorized'):
            replace(task, task='Altered')
        return
    if damage == 'profile':
        with JSONContinuityStore(tmp_path, uuid4()) as other:
            JSONMemoryStore(other)
            other.create_session(a.conversation_id)
            foreign = other.create_session(b.conversation_id)
            with pytest.raises(ContinuityConflict):
                publish(other, foreign, query, 'Ready.', worker)
        return
    target = path(tmp_path, a)
    doc = json.loads(target.read_text())
    if damage == 'incarnation':
        doc['created_at'] = datetime.now(timezone.utc).isoformat()
    else:
        doc['turns'][1]['content'] = 'Changed response.'
    target.write_text(json.dumps(doc))
    assert not check_reasoning_context(store, JSONMemoryStore(store), task, token).history
    with pytest.raises(ContinuityConflict):
        archive_finding(store, task, ContextRecord('Ready.', (*required_finding_sources(task), *worker.sources)), token)
    assert not recover_findings(store, b, uuid4())


@pytest.mark.parametrize('action', ['delete', 'exclude', 'supersede', 'skip', 'remove-session'])
def test_approval_authority_across_sessions(sample, action):
    store, a, b, token = sample
    turn = append(store, a, LIMIT, 'Recorded in the transcript.')
    memory = JSONMemoryStore(store)
    proposal = memory.propose(a.conversation_id, turn, LIMIT)
    approval = MemoryApproval(a.profile_id, proposal.memory_id, 'admit', datetime.now(timezone.utc), True)
    record = memory.approve(proposal, approval=approval, expected_revision=0)
    query = 'What is my Juniper workshop budget?'
    worker = select(store, b, query, token, 'L2')[1]
    assert worker.memories[0].memory_id == record.memory_id and not worker.history
    publish(store, a, query, 'The limit was $65.', worker)
    assert select(store, b, query, token, 'L2')[1].analysis
    if action == 'delete':
        memory.delete(record.memory_id, approval=replace(approval, action='delete'), expected_revision=1)
    elif action == 'supersede':
        text = 'Correction to $48.'
        change = memory.propose(b.conversation_id, append(store, b, text, 'Noted.'), text)
        memory.supersede(record.memory_id, change, expected_revision=1,
                         approval=replace(approval, action='supersede', memory_id=change.memory_id))
    elif action == 'remove-session':
        store.delete_session(a.conversation_id)
        assert not memory.list_active().records
    excluded = (record.memory_id,) if action == 'exclude' else None if action == 'skip' else ()
    projection = ContextAssembler(store).assemble(b, use_summary=True, memory_ids=(), max_recent_turns=8,
        cancellation=token, automatic=True, automatic_memory_exclusions=excluded, memory_query=query).context.l3_projection
    assert not projection.analysis and not projection.history
    assert [m.quote for m in projection.memories] == (['Correction to $48.'] if action == 'supersede' else [])


def test_partial_pending_forged_and_sensitive_turns_not_retrieved(sample):
    store, a, b, token = sample
    for outcome in ('failed', 'cancelled'):
        turn = uuid4()
        store.append_turn(a.conversation_id, HistoryEntry(turn, 'user', PROJECT[0]),
                          HistoryEntry(turn, 'assistant', PROJECT[1], outcome))
    for source in ('{turn}:user', f'{uuid4()}:{a.conversation_id}:{{turn}}:user'):
        turn = uuid4()
        user = HistoryEntry(turn, 'user', PROJECT[0], attribution=SourceAttribution('user', source.format(turn=turn)))
        store.append_turn(a.conversation_id, user, HistoryEntry(turn, 'assistant', 'Acknowledged.'))
    append(store, a, PROJECT[0], 'password=synthetic-only')
    pending = publish(store, a, *PIPE, deliver=False)
    assert not select(store, b, PARA, token, 'L2')[1].sources
    assert not select(store, b, PIPE[0], token, 'L2')[1].sources
    assert not recover_findings(store, b, uuid4())
    assert recover_findings(store, a, uuid4())[0][0].turn_id == pending.turn_id
    assert store.get_session(b.conversation_id).revision == 0


def test_validated_segment_fallback_is_only_for_l1(sample):
    store, a, b, token = sample
    for text in ('We picked option four.', 'Rain.', 'Dinner.'):
        append(store, a, text, 'OK.')
    summaries, limits = JSONSummaryStore(store), CompactionLimits()
    capture = summaries.capture_segment(a.conversation_id, max_exchanges=1, limits=limits, cancellation=token)
    candidate = SegmentCandidate('Fictional fixture summary of the topaz festival.', 1, datetime.now(timezone.utc),
        'fixture', None, 256, 64, GenerationInfo(300, 64, 64, 1, 2))
    summaries.commit_segment(capture, candidate, checkpoint_id=uuid4(), limits=limits, cancellation=token)
    query = 'What was the topaz festival decision?'
    assert select(store, b, query, token, 'L1')[1].historical_summary.text == candidate.text
    assert not select(store, b, query, token, 'L2')[1].sources


def test_flat_popup_legacy_and_global_bounds(tmp_path):
    profile, token = uuid4(), TurnCancellationOwner().begin(uuid4())
    with JSONContinuityStore(tmp_path, profile, single_profile=True) as store:
        a = store.create_session(uuid5(profile, 'session:popup'))
        b = store.create_session()
        original = publish(store, a, *PIPE)
        archive = tmp_path / 'findings' / 'popup.json'
        doc = json.loads(archive.read_text())
        del doc['findings'][str(original.turn_id)]['evidence_sha256']
        archive.write_text(json.dumps(doc))
        assert prepare(store, b, PIPE[0], token).context.l3_projection.analysis.task_id == original.turn_id
        for i in range(8):
            other = store.create_session()
            for j in range(8):
                publish(store, other, f'Parcel audit {i}/{j}.', 'OK.')
        assert not prepare(store, b, str(original.turn_id), token).context.l3_projection.analysis


def test_pending_local_descendant_cannot_outlive_foreign_root(sample):
    store, a, b, token = sample
    origin = publish(store, a, *PIPE)
    worker = select(store, b, PIPE[0], token, 'L2')[1]
    middle = publish(store, b, 'Review Pine downtime.', 'Within limits.', worker)
    local = select(store, b, middle.task, token, 'L2')[1].analysis
    assert local.task_id == middle.turn_id and not local.origin
    publish(store, b, 'Check a further change.', 'Done.', ReasoningContext(analysis=local), deliver=False)
    assert len(recover_findings(store, b, uuid4())) == 1
    withdraw_finding(store, origin)
    assert not recover_findings(store, b, uuid4())


def test_exact_repeated_question_keeps_only_the_historical_answer(sample):
    store, a, b, token = sample
    append(store, a, *PROJECT)
    worker = select(store, b, PROJECT[0], token, 'L2')[1]
    answer, = worker.history
    assert answer.text == PROJECT[1] and answer.sources[0].owner == 'l1'


@pytest.mark.parametrize('action', ['delete', 'supersede', 'legacy', 'missing-digest'])
def test_pending_approval_must_still_be_valid_at_publication_and_restart(tmp_path, sample, action):
    store, a, b, token = sample
    memory = JSONMemoryStore(store)
    proposal = memory.propose(a.conversation_id, append(store, a, LIMIT, 'OK.'), LIMIT)
    approval = MemoryApproval(a.profile_id, proposal.memory_id, 'admit', datetime.now(timezone.utc), True)
    memory.approve(proposal, approval=approval, expected_revision=0)
    query = 'What is my Juniper workshop budget?'
    context = select(store, b, query, token, 'L2')[1]
    assert context.memories and not context.history
    pending = publish(store, b, query, 'The budget is $65.', context, deliver=False)
    if action in ('legacy', 'missing-digest'):
        target = path(tmp_path, b, 'findings')
        archive = json.loads(target.read_text())
        receipt = archive['findings'][str(pending.turn_id)]
        del receipt['evidence_sha256']
        if action == 'legacy':
            del receipt['memory_ids']
        target.write_text(json.dumps(archive))
    assert len(recover_findings(store, b, uuid4())) == 1
    if action == 'supersede':
        change = memory.propose(a.conversation_id, append(store, a, 'Now $48.', 'OK.'), 'Now $48.')
        memory.supersede(proposal.memory_id, change, expected_revision=1,
                         approval=replace(approval, action='supersede', memory_id=change.memory_id))
    else:
        memory.delete(proposal.memory_id, approval=replace(approval, action='delete'), expected_revision=1)
    assert not recover_findings(store, b, uuid4())
    with pytest.raises(ContinuityConflict):
        publish(store, b, query, 'Obsolete budget.', context, deliver=False)


def test_cyclic_legacy_findings_cannot_establish_their_own_authority(tmp_path, sample):
    store, a, b, token = sample
    first = publish(store, a, *PIPE)
    prior = select(store, a, PIPE[0], token, 'L2')[1].analysis
    second = publish(store, a, 'Review Pine downtime.', 'Within limits.', ReasoningContext(analysis=prior))
    target = path(tmp_path, a, 'findings')
    archive = json.loads(target.read_text())
    row = archive['findings'][str(first.turn_id)]
    del row['evidence_sha256']
    row['context_sources'] = [archive['findings'][str(second.turn_id)]['finding']['sources'][0]]
    row['finding']['sources'].extend(row['context_sources'])
    target.write_text(json.dumps(archive))
    for task in (first, second):
        assert not select(store, b, str(task.turn_id), token, 'L2')[1].analysis


def test_worker_can_only_omit_sources_in_their_authorized_order(sample):
    from app.ai.contracts import DelegationResult
    from app.ai.reasoning.findings import validated_finding

    store, a, b, token = sample
    append(store, a, *PROJECT)
    context = select(store, b, PARA, token, 'L2')[1]
    task = publish(store, b, 'Review Kestrel.', 'OK.', context, deliver=False)
    first, second = context.sources

    def validate(*used):
        finding = ContextRecord('OK.', (*required_finding_sources(task), *used))
        result = DelegationResult(task.request_id, b.conversation_id, task.turn_id, 'completed', (finding,))
        return validated_finding(task, result, 2048)

    assert validate(second).sources[-1] == second
    for invalid in ((second, first), (first, first), (replace(first, uri=first.uri + '0'),)):
        with pytest.raises(ValueError):
            validate(*invalid)


@pytest.mark.parametrize('damage', ['missing-digest', 'deep-json'])
def test_pending_scoped_receipt_requires_readable_bound_evidence(tmp_path, sample, damage):
    store, a, b, token = sample
    append(store, a, *PROJECT)
    context = select(store, b, PARA, token, 'L2')[1]
    task = publish(store, b, 'Review Kestrel.', 'OK.', context, deliver=False)
    assert len(recover_findings(store, b, uuid4())) == 1
    target = path(tmp_path, b, 'findings')
    archive = json.loads(target.read_text())
    del archive['findings'][str(task.turn_id)]['evidence_sha256']
    target.write_text(json.dumps(archive) if damage == 'missing-digest' else '[' * 2000 + ']' * 2000)
    before = target.read_bytes()
    assert not recover_findings(store, b, uuid4())
    assert target.read_bytes() == before
