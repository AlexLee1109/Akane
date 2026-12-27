from uuid import uuid4

import pytest

from scripts.evaluate_step7s5f import JSONContinuityStore, TurnCancellationOwner, publish, select


@pytest.mark.parametrize("role", ["L1", "L2"])
def test_generic_task_overlap_does_not_import_unrelated_receipts(tmp_path, role, monkeypatch):
    with JSONContinuityStore(tmp_path, uuid4()) as store:
        old, new = store.create_session(), store.create_session()
        phrase = "Please analyze this in the background. "
        task = phrase + 'Compare the apple harvest and pear harvest.'
        first = publish(store, old, task, 'Pears yielded more.')
        token = TurnCancellationOwner().begin(uuid4())
        def read(text):
            return select(store, new, text, token, role)[1]
        original = read(task).analysis
        assert original.task_id == first.turn_id
        monkeypatch.setattr(store._analysis_recall, 'match', lambda query, candidates, cancellation:
                            candidates[0] if candidates else None)
        response = read(phrase + 'Calculate departure times for the morning coaches.')
        assert not response.analysis and not response.history
        assert read(phrase + 'Check the apple harvest again.').analysis == original
        assert read(str(first.turn_id)).analysis == original
        assert read('Which yielded more pears?').analysis == original


@pytest.mark.parametrize(('task', 'question'), [
    ('Compare two mural background colors.', 'What was the background color?'),
    ('Please work this out in the background. Price the kayak rental.',
     'Please work this out in the background. What about a longer kayak trip?'),
])
def test_shared_subjects_keep_relevant_history(tmp_path, task, question):
    with JSONContinuityStore(tmp_path, uuid4()) as store:
        first = publish(store, store.create_session(), task, 'Option A wins.')
        _, evidence = select(store, store.create_session(), question,
                             TurnCancellationOwner().begin(uuid4()), 'L1')
        assert evidence.analysis.task_id == first.turn_id
