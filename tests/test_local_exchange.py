"""Production-facing exchange contract tests, independent of the local test overlay."""
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.ai.contracts import ContextSnapshot, ConversationContext, InteractionRequest
from app.ai.conversation.dialogue import InteractionModel
from app.ai.inference.model import ChatMessage, NativeModel, PreparedPrompt
from app.ai.inference.templates import EXCHANGE_PREFILL, NATIVE_DECISION_PREFILL, format_gemma
from app.ai.memory.context import L3Projection


class Renderer:
    architecture = 'gemma4'
    context_size = 8192  # Mock charges one position per UTF-8 byte.
    spoken_token_grammar = 'test'
    supports_exchange = True

    def prepare(self, messages, *, max_tokens):
        text = '\n'.join(message.content for message in messages)
        return PreparedPrompt(messages, text, tuple(text.encode()), max_tokens)


def test_exchange_eligibility_depends_only_on_trusted_context():
    profile, session = uuid4(), uuid4()
    projection = L3Projection(profile, session, datetime.now(timezone.utc), 1, None, (), (), (), (), (),
                              automatic=True)
    context = ConversationContext(ContextSnapshot(session, 1, profile_id=profile), l3_projection=projection)
    request = InteractionRequest(session, uuid4(), NATIVE_DECISION_PREFILL, context, control_mode='decision')
    engine = InteractionModel(Renderer(), decision_protocol='spoken')
    evidence = {}
    prompt, _ = engine._assemble(request, (), evidence=evidence)
    assert prompt.messages[-1] == ChatMessage('routing', EXCHANGE_PREFILL)
    assert [m.content for m in prompt.messages if m.role == 'user'] == [request.text]
    assert prompt.messages[0].content == engine._exchange + evidence['runtime_instruction']
    assert EXCHANGE_PREFILL not in prompt.messages[0].content
    assert '## Virtual design' in prompt.messages[0].content
    fallback = ChatMessage('routing', NATIVE_DECISION_PREFILL)
    custom = InteractionModel(Renderer(), identity='Custom', decision_protocol='spoken')
    assert custom._assemble(request, ())[0].messages[-1] == fallback
    unsupported = Renderer()
    unsupported.supports_exchange = False
    legacy = InteractionModel(unsupported, decision_protocol='spoken')
    assert legacy._assemble(request, ())[0].messages[-1] == fallback
    assert engine._assemble(replace(request, control_mode='plain'), ())[0].messages[-1].role != 'routing'
    ack = replace(request, control_mode='final', acknowledge_work=True)
    assert engine._assemble(ack, ())[0].messages[0].content == engine._identity
    interrupted = replace(projection, incomplete_turns=((uuid4(), 'failed'),))
    req = replace(request, context=replace(context, l3_projection=interrupted))
    assert engine._assemble(req, ())[0].messages[-1] == fallback


def test_routing_marker_cannot_be_extended_by_data():
    with pytest.raises(ValueError, match='routing prefill'):
        format_gemma(None, messages=[{'role':'routing','content':EXCHANGE_PREFILL+'D'}], enable_thinking=False)


def test_kv_tail_rejects_foreign_decision_before_mutation():
    model = NativeModel.__new__(NativeModel)
    binding = model._llm = Mock()
    model._prefix_context = binding._ctx
    model._spoken_ids = (80, 82, 81)
    binding.tokenize.return_value = [10, 20]
    binding.n_tokens = 5
    binding.input_ids = [1, 82, 10, 20, 81]
    model._prefix_positions = lambda: (0, 4)
    with pytest.raises(ValueError, match='decision boundary'):
        next(model._exchange_tokens([1, 82, 10, 20], 82, Mock(), Mock()))
    binding._ctx.kv_cache_seq_rm.assert_not_called()
    binding.sample.assert_not_called()


def test_one_generator_with_independent_speech_rng_and_only_previous_speaker_primed():
    from unittest.mock import call
    from app.ai.inference.model import _L1_SPOKEN_SAMPLING

    model = NativeModel.__new__(NativeModel)
    model.seed = 947
    model._exchange_verified = True
    model._spoken_ids = (80, 82, 81)
    model._spoken_stops = {83}
    model._spoken_private_token = lambda token: False
    model._prefix_positions = Mock()
    model._raw_grammar_factory = Mock()
    model._observe_native_input = Mock()
    model._release_spoken_constraint = Mock(return_value=True)
    model._stopping_criteria = list
    binding = model._llm = Mock()
    model._prefix_context = binding._ctx
    binding.last_n_tokens_size = 64
    binding.tokenize.return_value = list(range(30))
    route = binding._sampler
    public = binding._init_sampler.return_value
    binding.generate.return_value = (token for token in (80, 82))
    model._exchange_tokens = Mock(return_value=iter([83]))
    messages = (ChatMessage('assistant', 'Old'), ChatMessage('user', 'First'),
                ChatMessage('assistant', 'Recent'), ChatMessage('user', 'Current'),
                ChatMessage('routing', EXCHANGE_PREFILL))
    prompt = PreparedPrompt(messages, 'model\n'+EXCHANGE_PREFILL, (1,2), 256)
    try:
        assert list(model._sample_spoken(prompt, Mock(), Mock(), Mock())) == []
        binding.set_seed.assert_called_once_with(947)
        binding.generate.assert_called_once()
        assert binding.generate.call_args.kwargs['temp'] == 0
        route.close.assert_called_once()
        binding._init_sampler.assert_called_once_with(**_L1_SPOKEN_SAMPLING)
        binding.tokenize.assert_called_once_with(b'Recent', add_bos=False, special=False)
        assert public.accept.call_args_list == [call(i) for i in range(12)]
    finally:
        model._release_sampler()
    public.close.assert_called_once()
