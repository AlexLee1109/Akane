"""Synthetic native binding contract for the temporary decision tail."""
from dataclasses import replace
import pytest
import test_native
from app.ai.inference.templates import EXCHANGE_PREFILL, NATIVE_DECISION_PREFILL
from app.ai.inference.model import ChatMessage, PreparedPrompt
from app.ai.conversation.dialogue import InteractionModel
from app.ai.contracts import ContextSnapshot, HistoryEntry, ConversationContext, InteractionRequest
from app.ai.memory.context import L3Projection
from datetime import datetime, timezone
from uuid import uuid4

@pytest.mark.parametrize('fault', ['none','tail','positions','ids','context','init','line','stop','trim','reserved','cancel','delegate'])
def test_cut(fault):
    case = test_native.NativeAdapterTests()
    case.setUp()
    try:
        native = case.native
        native._exchange_verified = True
        case.prompt = replace(case.prompt, tokens=(1,2,82,10,20,30), max_tokens=9,
                              messages=case.prompt.messages + (ChatMessage('routing', EXCHANGE_PREFILL),),
                              text='model\n'+EXCHANGE_PREFILL)
        samples = {'delegate':[81,83], 'line':[80,85], 'stop':[81,85]}
        b, prompt = case.token_route(samples.get(fault, [80,82]))
        from unittest.mock import Mock
        speech = Mock()
        b._init_sampler = Mock(return_value=speech)
        b.input_ids = [1,2,82,10,20,31 if fault=='ids' else 30,80]
        if fault=='init':
            b._init_sampler.side_effect = ValueError('no sampler')
        native._prefix_context = b._ctx = b
        if fault=='context':
            native._prefix_context = Mock()
        b.n_tokens = 7
        seen = []
        pos = [0,5 if fault=='positions' else 6]
        native._prefix_positions = lambda: tuple(pos)
        if fault=='tail':
            b.tokenize = lambda *a, **kw: [10,20,31]
        def trim(seq, start, end):
            assert (seq,start,end)==(0,2,-1)
            seen.append('trim')
            pos[1] = 1
            return fault!='trim'
        b.kv_cache_seq_rm = trim
        def evaluate(tokens):
            assert b.n_tokens == 1 + len(seen)
            seen.extend(tokens)
            b.n_tokens += 1
            if fault=='cancel':
                case.owner.cancel(case.token.turn_id)
        b.eval = evaluate
        b.sample = iter([84 if fault=='reserved' else 85,83]).__next__
        stream = native.stream_spoken(prompt,cancellation=case.token)
        if fault == 'none':
            assert list(stream)==['D:']
            assert seen==['trim',82,85] and native.last_metrics.sampled_tokens==4
        elif fault == 'delegate':
            assert list(stream)==[test_native.DelegateDecision(None,('u0',))]
            assert not seen
        else:
            with pytest.raises(test_native.GenerationCancelled if fault=='cancel' else ValueError):
                next(stream)
            assert not native._live_prompt_scope
        if fault in ('none','reserved','cancel','tail','ids','positions','context','trim'):
            speech.close.assert_called_once()
        if fault in ('delegate','line','stop'):
            b._init_sampler.assert_not_called()
        assert b.released and not b.injected
    finally:
        case.doCleanups()


class FakeGemma:
    architecture = 'gemma4'
    context_size = 8192
    spoken_token_grammar = 'verified'
    supports_exchange = True

    def prepare(self, messages, *, max_tokens):
        text = '\n'.join(m.content for m in messages)
        return PreparedPrompt(messages, text, tuple(text.encode()), max_tokens)


def test_scope_and_source_integrity():
    profile, session, turn = uuid4(), uuid4(), uuid4()
    projection = L3Projection(profile, session, datetime.now(timezone.utc), 1, None, (), (), (), (), (),
                              automatic=True)
    context = ConversationContext(ContextSnapshot(session, 1, profile_id=profile), l3_projection=projection)
    request = InteractionRequest(session, uuid4(), EXCHANGE_PREFILL, context, control_mode='decision')
    history = (HistoryEntry(turn, 'user', 'Hi'), HistoryEntry(turn, 'assistant', 'Hi.'))
    engine = InteractionModel(FakeGemma(), decision_protocol='spoken')
    old = ChatMessage('routing', NATIVE_DECISION_PREFILL)
    assert engine._assemble(request, ())[0].messages[-1] == ChatMessage('routing', EXCHANGE_PREFILL)
    evidence = {}
    prompt, _ = engine._assemble(request, history, evidence=evidence)
    assert prompt.messages[-1] == ChatMessage('routing', EXCHANGE_PREFILL)
    assert prompt.messages[0].content == engine._exchange + evidence['runtime_instruction']
    assert [m.content for m in prompt.messages if m.role == 'user'] == ['Hi', EXCHANGE_PREFILL]
    assert '## Virtual design' in prompt.messages[0].content
    overridden = InteractionModel(FakeGemma(), identity='Custom', decision_protocol='spoken')
    assert overridden._assemble(request, history)[0].messages[-1] == old
    model = FakeGemma()
    model.supports_exchange = False
    legacy = InteractionModel(model, decision_protocol='spoken')
    assert legacy._assemble(request, history)[0].messages[-1] == old
    assert engine._assemble(replace(request, control_mode='plain'), history)[0].messages[-1].role != 'routing'
    ack = replace(request, control_mode='final', acknowledge_work=True)
    assert engine._assemble(ack, history)[0].messages[0].content == engine._identity
    interrupted = replace(projection, incomplete_turns=((turn, 'failed'),))
    req = replace(request, context=replace(context, l3_projection=interrupted))
    assert engine._assemble(req, history[:1])[0].messages[-1] == old
