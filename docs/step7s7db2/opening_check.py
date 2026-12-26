"""Verify the public sampling boundary independently of the binding."""
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from app.ai.contracts import InteractionRequest
from app.ai.conversation.dialogue import InteractionModel
from app.ai.inference.cancellation import CancellationToken
from app.ai.inference.model import ChatMessage, PreparedPrompt, _condition_public_temperature


def test_only_standalone_native_turns_are_eligible():
    class Model:
        architecture = 'gemma4'
        spoken_token_grammar = 'verified'
        last_metrics = SimpleNamespace(finish_reason='stop', started_monotonic=None)

        def stream_spoken(self, prompt, *, cancellation):
            yield 'Hi'

    for prefix in [(), ('recall',), ('reference',), ('state',), ('user', 'assistant')]:
        interaction = InteractionModel(Model(), identity='Fixture', decision_protocol='spoken')
        messages = tuple(ChatMessage(role, 'x') for role in ('system', *prefix, 'user', 'tool', 'routing'))
        with patch.object(InteractionModel, '_assemble', return_value=(PreparedPrompt(messages, '', (), 256), ())):
            key = uuid4()
            for first in (True, False):
                req = InteractionRequest(key, uuid4(), 'Hi', control_mode='decision')
                events = list(interaction.stream(req, cancellation=CancellationToken(req.turn_id, Event())))
                assert events[-1].kind == 'reply_completed'
                assert interaction.last_prompt.unanchored_reply == (first and not prefix)


def test_distribution_and_penalty_objects_survive_temperature_change():
    rng = object()
    history = object()
    identities = {history: b'penalties', rng: b'dist', 'fixed': b'temp', 'new': b'temp-ext'}
    chain = [history, 'fixed', rng]
    freed = []
    api = SimpleNamespace(llama_sampler_chain_n=len, llama_sampler_chain_get=list.__getitem__,
                          llama_sampler_chain_remove=list.pop, llama_sampler_chain_add=list.append,
                          llama_sampler_name=identities.get, llama_sampler_free=freed.append,
                          llama_sampler_init_temp_ext=lambda *args: 'new')
    assert _condition_public_temperature(api, chain)
    assert chain == [history, 'new', rng]
    assert not _condition_public_temperature(api, chain)
    assert freed == ['fixed']
    chain[1] = 'fixed'
    api.llama_sampler_chain_remove = lambda seq, index: seq.pop() if index == 2 else None
    assert not _condition_public_temperature(api, chain)
    assert chain == [history, 'fixed', rng]
    assert freed == ['fixed', 'new']
