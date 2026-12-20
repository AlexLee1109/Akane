"""Memory selection and lifecycle through the production store on synthetic profiles."""
from uuid import uuid4

from scripts import evaluate_step7s5b as b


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
