"""Replay the same synthetic assistant-only delivery in a linked source archive."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID

from app.ai.background.l2_memory import check_model_holders
from app.ai.conversation.model import ChatMessage
from scripts import evaluate_step7s5b as b, evaluate_step7s5d as d

check_model_holders(b.SETTINGS.next_l1_model_path, name='Gemma L1')
profile, sid = UUID(int=10), UUID(int=11)
def visible(store):
    return store.snapshot(sid, max_recent_turns=8, cancellation=b.TurnCancellationOwner().begin(UUID(int=17))).recent

with TemporaryDirectory() as tmp:
    path = Path(tmp).resolve()
    with b.JSONContinuityStore(path, profile, clock=lambda: datetime(2026, 12, 15, tzinfo=timezone.utc)) as store:
        with patch.object(d, 'uuid4', side_effect=[UUID(int=i) for i in range(12, 16)]):
            job = d.publish(store, store.create_session(sid), 'One', 'With care.', public='With care.')
        before = visible(store)
    with b.JSONContinuityStore(path, profile) as store, b.vocabulary('L1') as model:
        history = visible(store)
        assert history == before and not d.recover_findings(store, store.get_session(sid), UUID(int=16))
        assert [e.text for e in history] == ['One', 'Accepted.', 'With care.']
        print('revision', store.get_session(sid).revision)
        for e in history:
            print(e.turn_id, e.role, repr(e.text), e.source.uri)
        rows = (ChatMessage('system','Fixture'), *(ChatMessage(e.role,e.text) for e in history), ChatMessage('user','Two'))
        prompt = model.prepare(rows, max_tokens=384)
        print(repr(prompt.text), len(prompt.tokens), list(prompt.tokens), prompt.stops)
        assert visible(store) == before
