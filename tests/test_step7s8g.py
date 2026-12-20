"""Memory selection and lifecycle through the production store on synthetic profiles."""
from datetime import datetime, timezone
import os
from unittest.mock import patch
from uuid import uuid4

import pytest

from app.ai.memory.findings import check_reasoning_context
from app.ai.memory import memory, retrieval
from scripts import evaluate_step7s5b as b, evaluate_step7s5f as f


def select(store, session, query, token, pins=(), excluded=()):
    return b.ContextAssembler(store).assemble(
        session, use_summary=True, memory_ids=pins, max_recent_turns=8, cancellation=token,
        automatic=True, segment_mode=True, automatic_memory_exclusions=excluded, memory_query=query)


def test_specific_named_subject_and_explicit_pin(tmp_path):
    token = b.TurnCancellationOwner().begin(uuid4())
    quotes = ('The Corvus field station roof is zinc.', 'The Corvus train station roof is slate.',
              'The Corvus field station was built in June.', 'The Corvus field station roof is zinc.')
    query = 'What covers the Corvus field station roof?'
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        target = b.seed(store, b.Case('station', query, quotes=quotes), token)
        result = select(store, target, query, token)
        assert [r.content for r in result.memories] == [quotes[0]]
        assert result.context.l3_projection.memories[0].supporting_refs == ('m1/2',)
        records = b.JSONMemoryStore(store).list_active().records
        pin = next(r.memory_id for r in records if r.content == quotes[1])
        assert [r.content for r in select(store, target, query, token, (pin,)).memories] == list(quotes[:2])


def test_complementary_and_conflicting_matches_remain_visible(tmp_path):
    token = b.TurnCancellationOwner().begin(uuid4())
    quotes = ('Rei Lee reserved the hall.', 'Rei Lee reserved the garden.', 'Ren Lee reserved the gallery.')
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        target = b.seed(store, b.Case('names', '', quotes=quotes), token)
        for query, expected in [('What did Rei Lee reserve?', quotes[:2]),
                                ('Compare what Rei Lee and Ren Lee reserved.', quotes)]:
            assert {r.content for r in select(store, target, query, token).memories} == set(expected)


def test_unique_possessive_recall_and_named_topic_change(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, '_encoder', lambda: None)
    token = b.TurnCancellationOwner().begin(uuid4())
    text = 'I prefer moss green for my sketchbook covers.'
    query = 'What color did I say I like for my sketchbooks?'
    roof = 'The Marigold observatory roof is copper.'
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        source, target = store.create_session(), store.create_session()
        book = approve(store, source, f.append(store, source, text, 'OK.'), text)
        approve(store, source, f.append(store, source, roof, 'OK.'), roof)
        assert [r.content for r in select(store, target, query, token).memories] == [text]
        assert not select(store, target, query, token, excluded=(book.memory_id,)).memories
        assert not select(store, target, 'How can I safely recycle my sketchbooks?', token).memories
        assert not select(store, target, 'What color did I say I like for her sketchbooks?', token).memories
        new = 'I prefer navy for my sketchbook covers now.'
        approve(store, source, f.append(store, source, new, 'OK.'), new, book)
        assert [r.content for r in select(store, target, query, token).memories] == [new]
        other = 'What covers the Marigold observatory roof?'
        assert [r.content for r in select(store, target, other, token).memories] == [roof]


def test_possessive_fallback_abstains_on_ambiguous_subject(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, '_encoder', lambda: None)
    token = b.TurnCancellationOwner().begin(uuid4())
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        query = 'What color did I say I like for my binoculars?'
        quotes = ('My binoculars need repairs.', 'I lost my binoculars on Friday.')
        target = b.seed(store, b.Case('ambiguous', query, quotes=quotes), token)
        assert not select(store, target, query, token).memories


def approval(store, item, action):
    return b.MemoryApproval(store.profile_id, item.memory_id, action, datetime.now(timezone.utc), True)


def approve(store, session, turn, text, previous=None):
    memories = b.JSONMemoryStore(store)
    item = memories.propose(session.conversation_id, turn, text)
    options = dict(approval=approval(store, item, 'supersede' if previous else 'admit'),
                   expected_revision=memories.list_active().revision)
    if previous:
        return memories.supersede(previous.memory_id, item, **options)
    return memories.approve(item, **options)


def deactivate(store, session, record, action):
    if action == 'delete':
        memories = b.JSONMemoryStore(store)
        memories.delete(record.memory_id, approval=approval(store, record, action),
                        expected_revision=memories.list_active().revision)
    else:
        new = 'Orchid uses teal now.'
        approve(store, session, f.append(store, session, new, 'Understood.'), new, record)


@pytest.mark.parametrize('action', ['delete', 'supersede'])
def test_maintenance_cannot_resuggest_withdrawn_turn(tmp_path, action):
    profile = uuid4()
    with b.JSONContinuityStore(tmp_path, profile) as store:
        session = store.create_session()
        cid = session.conversation_id
        turn = f.append(store, session, 'Orchid uses sienna. I paint daily.', 'OK.')
        old = approve(store, session, turn, 'Orchid uses sienna.')
        memories = b.JSONMemoryStore(store)
        memories.stage(cid, [(turn, 'uses sienna', None)], origin='maintenance')
        assert memories.pending_count(store) == 1
        deactivate(store, session, old, action)
    with b.JSONContinuityStore(tmp_path, profile) as store:
        memories = b.JSONMemoryStore(store)
        assert memories.pending_count(store) == 0
        memories.stage(cid, [(turn, 'sienna', None)], origin='maintenance')
        assert memories.list_proposals() == ()
        memories.stage(cid, [(turn, 'I paint daily.', None)], origin='editor')
        assert [(p.content, origin) for p, origin in memories.list_proposals()] == [('I paint daily.', 'editor')]


def compact(store, session, text, token):
    summaries, limits = b.JSONSummaryStore(store), b.CompactionLimits()
    capture = summaries.capture_segment(session.conversation_id, max_exchanges=1, limits=limits, cancellation=token)
    candidate = b.SegmentCandidate(text, 1, datetime.now(timezone.utc), 'fixture', None, 256, 64,
                                   b.GenerationInfo(300, 64, 64, 1, 2))
    summaries.commit_segment(capture, candidate, checkpoint_id=uuid4(), limits=limits, cancellation=token)


@pytest.mark.parametrize('action', ['delete', 'supersede', 'exclude'])
def test_inactive_mixed_span_no_longer_feeds_compaction_or_worker(tmp_path, action):
    profile, token = uuid4(), b.TurnCancellationOwner().begin(uuid4())
    query = 'What color does Orchid use?'
    with b.JSONContinuityStore(tmp_path, profile) as store:
        session = store.create_session()
        turn = f.append(store, session, 'Orchid uses sienna. I paint daily.', 'OK.')
        old = approve(store, session, turn, 'Orchid uses sienna.')
        f.append(store, session, 'Larch uses lilac.', 'Clear.')
        for note in ('Lunch break.', 'Snow.', 'Home.'):
            f.append(store, session, note, 'OK.')
        for text in ('The Orchid color was sienna.', 'Larch uses lilac.'):
            compact(store, session, text, token)
        assert len(select(store, session, query, token).context.l3_projection.segments) == 2
        if action != 'exclude':
            deactivate(store, session, old, action)
    with b.JSONContinuityStore(tmp_path, profile) as store:
        session = store.get_session(session.conversation_id)
        excluded = (old.memory_id,) if action == 'exclude' else ()
        result = select(store, session, query, token, excluded=excluded)
        assert [s.text for s in result.context.l3_projection.segments] == ['Larch uses lilac.']
        assert not any(pair[0].turn_id == turn for pair in result.historical_exchanges)
        expected = ['Orchid uses teal now.'] if action == 'supersede' else []
        assert [r.content for r in result.memories] == expected
        if not excluded:
            _, worker = f.select(store, session, query, token, 'L2')
            assert all('sienna' not in r.text for r in worker.recent)
            sibling = store.create_session()
            assert [r.content for r in select(store, sibling, query, token).memories] == expected
        else:
            assert len(select(store, session, query, token).context.l3_projection.segments) == 2


@pytest.mark.parametrize('delivered', [False, True])
def test_withdrawn_local_dialogue_cannot_reenter_through_finding(tmp_path, delivered):
    profile, token = uuid4(), b.TurnCancellationOwner().begin(uuid4())
    query = 'Compare Orchid kiln costs.'
    text = 'Orchid kiln costs seven dollars.'
    with b.JSONContinuityStore(tmp_path, profile) as store:
        source, target = store.create_session(), store.create_session()
        turn = f.append(store, source, text, 'Thanks.')
        _, context = f.select(store, source, query, token, 'L2')
        assert context.recent[0].text == text
        job = f.publish(store, source, query, 'Allow seven dollars.', context, deliver=delivered)
        assert check_reasoning_context(store, b.JSONMemoryStore(store), job, token).recent == context.recent
        if delivered:
            assert select(store, target, query, token).context.l3_projection.analysis
        else:
            assert f.recover_findings(store, source, uuid4())
        deactivate(store, source, approve(store, source, turn, text), 'delete')
    with b.JSONContinuityStore(tmp_path, profile) as store:
        assert not check_reasoning_context(store, b.JSONMemoryStore(store), job, token).recent
        assert not f.recover_findings(store, source, uuid4())
        assert select(store, target, query, token).context.l3_projection.analysis is None
        assert all(r.text != text for r in f.select(store, source, query, token, 'L2')[1].recent)


def test_historical_finding_loses_its_withdrawn_explicit_attachment(tmp_path):
    token = b.TurnCancellationOwner().begin(uuid4())
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        source, target = store.create_session(), store.create_session()
        text = 'The Atlas kiln costs nine dollars.'
        turn = f.append(store, source, text, 'Understood.')
        record = approve(store, source, turn, text)
        support = b.ContextRecord(text, (record.source.attribution,))
        job = f.publish(store, source, 'Check the kiln cost.', 'Allow nine dollars.', support=support)
        def recalled():
            return select(store, target, str(job.request_id), token).context.l3_projection.analysis
        assert recalled().task_id == job.request_id
        deactivate(store, source, record, 'delete')
        assert not recalled()
        assert store.transcript(source.conversation_id)[0].text == text


def test_reuse_is_content_bound_and_checks_live_sources(tmp_path):
    profile, token = uuid4(), b.TurnCancellationOwner().begin(uuid4())
    text, query = 'Vela cover is blue.', 'What color is the Vela cover?'
    with b.JSONContinuityStore(tmp_path, profile) as store:
        target = b.seed(store, b.Case('blue', query, quotes=(text,)), token)
        def read():
            return select(store, target, query, token).memories
        with patch.object(store, '_load', wraps=store._load) as load, \
             patch.object(memory, '_validate', wraps=memory._validate) as validate:
            first, = read()
            assert read() == (first,)
            assert load.call_count == 4  # current and one sibling, once per selection
            assert validate.call_count == 1
        root = tmp_path / 'profiles' / str(profile)
        approvals = root / 'memories.json'
        source = root / 'sessions' / f'{first.source.session_id}.json'
        for path in (approvals, source):
            info, original = path.stat(), path.read_bytes()
            path.write_bytes(original.replace(b'blue', b'pink'))
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
            assert read() == ()
            path.write_bytes(original)
            assert read() == (first,)
            path.chmod(0o644)
            assert read() == ()
            path.chmod(0o600)
            assert read() == (first,)
        approvals.write_bytes(b'{"revision":1,' + approvals.read_bytes()[1:])
        assert read() == ()
