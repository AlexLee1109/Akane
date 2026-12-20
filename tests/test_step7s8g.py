"""Memory selection and lifecycle through the production store on synthetic profiles."""
from datetime import datetime, timezone
from uuid import uuid4

import pytest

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
