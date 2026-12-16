"""Finding validation and the actual native token mask on synthetic input."""

import ctypes
import json
from math import isfinite

import pytest

from app.ai.reasoning.findings import AUTOMATIC_FINDING_SCHEMA, _finding_text
from app.ai.background.l2_memory import check_model_holders
from app.core import config
from app.core.config import SETTINGS


def test_finding_requires_one_complete_strict_json_string():
    text = 'Two minutes\nCheck "arrival" at 4:58. 茜'
    assert _finding_text(json.dumps({'text': text}), len(text)) == text
    for raw in ('{"text":"..."}', '{"text":" … "}', '{"text":"raw\nline"}', '{"text":"raw\tcontrol"}', '{"text":"unfinished"',
                '{"text":"x","text":"y"}', '{"text":"x","task":"new"}',
                r'{"text":"\u003cthink\u003e"}', '{"text":"</think>"}'):
        with pytest.raises(ValueError):
            _finding_text(raw, 100)


@pytest.mark.skipif(not SETTINGS.next_l2_model_path or not SETTINGS.next_l2_model_path.is_file(),
                    reason='requires local Qwen vocabulary')
def test_finding_grammar_masks_control_tokens_inside_json_string():
    api = pytest.importorskip('llama_cpp')
    from scripts.evaluate_step7s5b import vocabulary

    for role, path in SETTINGS.model_files():
        check_model_holders(path, name=role)
    grammar = api.LlamaGrammar.from_json_schema(AUTOMATIC_FINDING_SCHEMA, verbose=False)
    with vocabulary('L2') as model:
        binding = model._llm
        sampler = api.llama_sampler_init_grammar(binding._model.vocab, grammar._grammar.encode(), b'root')
        assert sampler

        def allowed(text):
            for token in binding.tokenize(text, add_bos=False, special=False):
                data = (api.llama_token_data * 1)()
                data[0].id = token
                candidates = api.llama_token_data_array(data, 1, -1, False)
                api.llama_sampler_apply(sampler, ctypes.byref(candidates))
                if not isfinite(data[0].logit):
                    return False
                api.llama_sampler_accept(sampler, token)
            return True

        try:
            assert allowed(b'{"text":"A')
            for control in (b'\n', b'\r', b'\t', b'\x01'):
                assert not allowed(control)
            assert allowed(rb'\n\t\"\\\u2605')
            assert allowed('茜"}'.encode())
        finally:
            api.llama_sampler_free(sampler)


@pytest.mark.parametrize('size, seconds', [(2048, 120), (4096, 90)])
def test_explicit_sequential_reserves_and_execution_ceiling(monkeypatch, size, seconds):
    monkeypatch.setattr(config, '_local_secrets', None)
    monkeypatch.setattr(config.os, 'environ', {'AKANE_NEXT_L2_CONCURRENT': 'false'})
    prefs = {'NEXT_L2_CONTEXT_SIZE': size}
    settings = config.load_settings(prefs)
    assert settings.deliberate_l2 == (size == 2048)
    assert settings.l2_execution_seconds == (120 if size == 2048 else 75)
    monkeypatch.setenv('AKANE_NEXT_L2_EXECUTION_SECONDS', str(seconds - 1))
    assert config.load_settings(prefs).l2_execution_seconds == seconds - 1
    for invalid in (seconds + 1, 0, 'inf', 'nan'):
        monkeypatch.setenv('AKANE_NEXT_L2_EXECUTION_SECONDS', str(invalid))
        with pytest.raises(ValueError, match='EXECUTION_SECONDS'):
            config.load_settings(prefs)


def test_inventory_length_stop_cannot_publish_even_a_closed_string():
    """Replay the recorded stop independently of how much JSON survived."""
    from pathlib import Path
    from time import monotonic
    from uuid import uuid4

    from app.ai.reasoning.tasks import TaskState
    from app.ai.reasoning.tasks import BackgroundLimits
    from app.ai.reasoning.reasoning import NativeBackgroundExecutor
    from app.ai.reasoning.scheduler import InferenceScheduler
    from app.ai.conversation.model import PreparedPrompt
    from app.ai.conversation.native import GenerationMetrics
    from app.ai.contracts import ContextRecord, DelegationRequest, SourceAttribution

    class Limited:
        context_size = 2048

        def prepare(self, messages, *, max_tokens, reasoning_tokens, reasoning_seconds):
            assert (max_tokens, reasoning_tokens, reasoning_seconds) == (256, 1024, 72)
            return PreparedPrompt(messages, messages[-1].content, (1,)*335, max_tokens,
                                  reasoning_tokens=reasoning_tokens)

        def stream(self, prompt, *, cancellation):
            self.last_metrics = GenerationMetrics(335, 256, sampled_tokens=256, finish_reason='length',
                                                  started_monotonic=monotonic())
            yield '{"text":"Plan A costs $35 at seven kits."}'

    fixture = Path(__file__).parents[1] / 'scripts/step7s5c_cases.json'
    profile, turn = uuid4(), uuid4()
    task = json.loads(fixture.read_text())['dev']['inventory']['task']
    source = ContextRecord(task, (SourceAttribution('user', f'{turn}:user'),))
    request = DelegationRequest(turn, uuid4(), turn, task, source_context=(source,), delivery_turn_id=turn)
    scheduler = InferenceScheduler()
    worker = NativeBackgroundExecutor(profile, Limited(), scheduler, deliberate=True, bounded_reasoning=True,
        automatic_limits=BackgroundLimits(max_output_tokens=256, max_seconds=120))
    try:
        job = scheduler.submit_background(profile, request, worker)
        result = scheduler.wait_result(profile, job.job_id, timeout=3)
        assert result.status == TaskState.FAILED and 'token limit' in result.error
        assert result.payload is None or not result.payload.findings
    finally:
        scheduler.shutdown()
