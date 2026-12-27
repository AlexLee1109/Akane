"""An ambiguous repeated user request cannot identify two different results."""
from uuid import uuid4

import pytest

from scripts.evaluate_step7s5f import JSONContinuityStore, TurnCancellationOwner, append, publish, select, withdraw_finding


@pytest.mark.parametrize("role", ["L1", "L2"])
def test_same_followup_is_local_only_between_deliveries(tmp_path, role):
    profile = uuid4()
    token = TurnCancellationOwner().begin(uuid4())
    query = 'What was the conclusion?'
    other = 'Which crane shipment arrived first?'
    with JSONContinuityStore(tmp_path, profile) as store:
        old, new, empty = (store.create_session() for _ in range(3))
        first = publish(store, old, 'Check crane shipment times.', 'Shipment A arrived first.')
        turn = append(store, old, query, 'Shipment A.')
        different = store.create_session()
        publish(store, different, 'Check crane shipment times.', 'Shipment A arrived first.')
        append(store, different, other, 'A arrived first.')
        second = publish(store, new, 'Count pine trees.', 'Eleven trees.')
    with JSONContinuityStore(tmp_path, profile) as store:
        def read(s, text):
            return select(store, store.get_session(s.conversation_id), text, token, role)[1]
        assert not read(new, query).history
        assert read(new, other).analysis.task == first.task
        assert read(empty, query).history[-1].text == 'Shipment A.'
        assert read(new, str(turn)).history[-1].text == 'Shipment A.'
        withdraw_finding(store, second)
        assert read(new, query).history[-1].text == 'Shipment A.'


def test_ordinary_repeated_question_after_delivery_still_has_its_source(tmp_path):
    with JSONContinuityStore(tmp_path, uuid4()) as store:
        old, new = store.create_session(), store.create_session()
        query = 'Who suggested the ice sculpture?'
        append(store, old, query, 'You suggested it.')
        publish(store, new, 'Count pine trees.', 'Eleven trees.')
        _, evidence = select(store, store.get_session(new.conversation_id), query,
                             TurnCancellationOwner().begin(uuid4()), 'L1')
        assert evidence.history[-1].text == 'You suggested it.'
