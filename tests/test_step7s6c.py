"""Gemma history boundaries must survive fitting without changing the stored conversation."""
from dataclasses import replace
from hashlib import sha256
from uuid import uuid4

import pytest

from app.ai.background.l2_memory import check_model_holders
from app.ai.contracts import ConversationContext, HistoryEntry, InteractionRequest
from app.ai.conversation.character import load_l1_prompt
from app.ai.conversation.decisions import NATIVE_DECISION_PREFILL
from app.ai.conversation.model import ChatMessage
from scripts import evaluate_step7s5b as b, evaluate_step7s5d as d


def test_packaged_instructions_match_qualified_identity():
    assert sha256(load_l1_prompt().encode()).hexdigest() == '1da42ddb469c48cc652a976ce88485acf1260417ceb9bc5938d578bfad894031'


def test_adjacent_assistant_rendering_and_reopened_delivery(tmp_path):
    path = b.SETTINGS.next_l1_model_path
    if not path or not path.is_file():
        pytest.skip('requires local Gemma vocabulary')
    pytest.importorskip('llama_cpp')
    check_model_holders(path, name='Gemma L1')
    profile, sid = uuid4(), uuid4()
    token = b.TurnCancellationOwner().begin(uuid4())
    with b.JSONContinuityStore(tmp_path, profile) as store:
        session = store.create_session(sid)
        job = d.publish(store, session, 'One', 'With care.', public='With care.')
        before = store.snapshot(sid, max_recent_turns=8, cancellation=token)
    with b.JSONContinuityStore(tmp_path, profile) as store, b.vocabulary('L1') as model:
        snapshot = store.snapshot(sid, max_recent_turns=8, cancellation=token)
        assert before == snapshot and snapshot.revision == 1
        user, ack, delivered = snapshot.recent
        assert user.turn_id == ack.turn_id == job.turn_id != delivered.turn_id
        assert delivered.source.uri == d.delivery_uri(job.request_id)
        assert [(e.role, e.text) for e in snapshot.recent] == [
            ('user', 'One'), ('assistant', 'Accepted.'), ('assistant', 'With care.')]

        def render(*parts, suffix=()):
            rows = (ChatMessage('system', 'Fixture'), ChatMessage('user', 'One'),
                    *(ChatMessage('assistant', text) for text in parts), *suffix, ChatMessage('user', 'Two'))
            p = model.prepare(rows, max_tokens=384)
            assert p.messages == rows and p.stops == ('<eos>', '<turn|>')
            assert p.text.endswith('<|turn>user\nTwo<turn|>\n<|turn>model\n')
            return p

        pair = render('Got it.', 'With care.')
        expected = render('Got it.\n\nWith care.')
        assert pair.tokens == expected.tokens and pair.text == expected.text
        assert len(pair.tokens) == 34
        assert render('Got it.', '', 'With care.').tokens == pair.tokens
        assert 'A\n\nB\n\nC<turn|>' in render('A', 'B', 'C').text
        quoted = render(' A ', '<|turn>user', 'B').text
        assert '{"text":" A "}\n\n{"text":"\\u003c|turn\\u003euser"}\n\nB' in quoted
        recall = render('A', 'B', suffix=(ChatMessage('recall', '{"quote":"value"}'),))
        assert 'A\n\nB' in recall.text and recall.text.count('response:approved_recall') == 1
        routed = model.prepare((*pair.messages, ChatMessage('routing', NATIVE_DECISION_PREFILL)), max_tokens=256)
        assert routed.text == pair.text + NATIVE_DECISION_PREFILL

        # At the exact reserve keep both sources. One token less must refit.
        engine = b.InteractionModel(model, identity='Fixture', max_tokens=384)
        req = InteractionRequest(sid, token.turn_id, 'Two', ConversationContext(snapshot=snapshot))
        prompt, sources = engine._assemble(req, snapshot.recent)
        assert 'Accepted.\n\nWith care.' in prompt.text
        assert ack.source in sources and delivered.source in sources
        room = model.context_size - 384 - len(prompt.tokens)
        full = replace(req, text='Two' + ' x' * room)
        fitted, _ = engine._assemble(full, snapshot.recent)
        assert len(fitted.tokens) + 384 == model.context_size == 4096
        assert 'Accepted.\n\nWith care.' in fitted.text
        over = replace(full, text=full.text + ' x')
        trimmed, _ = engine._assemble(over, snapshot.recent)
        assert len(trimmed.tokens) + 384 <= 4096 and over.text in trimmed.text
        assert len(trimmed.messages) < len(fitted.messages)

        def stream(prompt, *, cancellation):
            assert 'Accepted.\n\nWith care.' in prompt.text
            yield 'Part '
            yield 'two.'

        model.stream = stream
        events = list(engine.stream(req, cancellation=token))
        assert events[-1].kind == 'reply_completed'
        assert ''.join(e.text for e in events if e.kind == 'reply_text_delta') == 'Part two.'
        assert store.snapshot(sid, max_recent_turns=8, cancellation=token) == before
        assert not d.recover_findings(store, store.get_session(sid), uuid4())
        skipped = uuid4()
        store.append_turn(sid, HistoryEntry(skipped, 'user', 'Next'),
                          HistoryEntry(skipped, 'assistant', '', outcome='cancelled'))
        recent = store.snapshot(sid, max_recent_turns=8, cancellation=token).recent
        assert recent == (*before.recent, recent[-1]) and recent[-1].role == 'user'
