"""Native boundaries without allocating weights."""

from importlib.util import find_spec
from threading import Lock
from unittest.mock import Mock, patch

import pytest

from app.ai.inference.model import NativeModel


@pytest.mark.skipif(not find_spec("llama_cpp"), reason="Native binding constants required")
@pytest.mark.parametrize("context", [4096, 2048])
def test_native_arguments_and_invalid_metadata_rollback(tmp_path, context):
    from llama_cpp import llama_cpp as api

    path = tmp_path / "fixture.gguf"
    path.touch()
    binding = Mock(metadata={"tokenizer.chat_template": "test", "general.architecture": "unknown"})
    with (patch("llama_cpp.Llama", return_value=binding) as load,
          patch("app.ai.inference.model.platform.system", return_value="Darwin"),
          patch("app.ai.inference.model._metal_device", return_value="MTL"),
          patch.object(api, "llama_print_system_info", return_value=b"MTL"),
          patch.object(api, "llama_supports_gpu_offload", return_value=True),
          pytest.raises(RuntimeError, match="Unsupported GGUF architecture")):
        NativeModel(path, context_size=context)
    load.assert_called_once_with(
        model_path=str(path.resolve()), n_ctx=context, n_gpu_layers=-1, flash_attn=True,
        offload_kqv=True, op_offload=True, type_k=api.GGML_TYPE_Q8_0, type_v=api.GGML_TYPE_Q8_0,
        n_batch=512, n_ubatch=256, n_threads=6, n_threads_batch=6, use_mmap=True, verbose=False,
    )
    binding.close.assert_called_once_with()


def test_forgetting_needs_the_slot_and_releases_only_dialogue_state():
    owner = NativeModel.__new__(NativeModel)
    owner._slot = Lock()
    owner._llm = Mock()
    sampler = owner._llm._sampler
    owner._live_prompt_scope = owner.last_metrics = object()
    with owner._slot, pytest.raises(RuntimeError, match="Stop generation"):
        owner.clear_conversation_context()
    sampler.close.assert_not_called()
    owner._llm.reset.assert_not_called()
    owner.clear_conversation_context()
    sampler.close.assert_called_once_with()
    owner._llm.reset.assert_called_once_with()
    owner._llm.close.assert_not_called()
    assert owner._llm._sampler is owner._live_prompt_scope is owner.last_metrics is None
    assert not owner._slot.locked()


@pytest.mark.parametrize(("role", "family", "size"), [("L1", "gemma4", 4096), ("L2", "qwen35", 2048)])
def test_handoff_rejects_wrong_context_and_closes_once(tmp_path, role, family, size):
    from app.ai.inference.resources import load_model

    path = tmp_path / "fixture.gguf"
    model = Mock(architecture=family, context_size=size + 1)
    factory = Mock(return_value=model)
    checkpoint = Mock()

    def guard(construct, token, abort, *, model_path):
        assert model_path == path
        return construct(checkpoint)

    with pytest.raises(ValueError, match="context positions"):
        load_model(factory, path, size, role, guard=guard, cancellation=Mock(), on_abort=Mock(), exact_context=True)
    factory.assert_called_once_with(path, context_size=size, load_cancelled=checkpoint)
    model.close.assert_called_once_with()


@pytest.mark.parametrize("failure", ["deadline", "partial"])
def test_sampler_cleanup_when_construction_or_first_decode_stops(failure):
    from threading import Event
    from uuid import uuid4

    from app.ai.inference.cancellation import CancellationToken, GenerationCancelled
    from app.ai.inference.model import PreparedPrompt

    now = [0]
    token = CancellationToken(uuid4(), Event(), _deadline=1, _clock=lambda: now[0])
    owner = NativeModel.__new__(NativeModel)
    owner._slot = Lock()
    owner._llm = Mock(_sampler=None)
    owner.seed, owner.context_size, owner._stopping_criteria = 320, 4096, list
    sampler = Mock()

    def start(**kwargs):
        owner._llm._sampler = sampler
        if failure == "partial":
            raise ValueError("partial sampler")
        now[0] = 1
        return (chunk for chunk in [{"choices": [{"text": "unpublished", "finish_reason": None}]}])

    owner._llm.create_completion = start
    with pytest.raises(GenerationCancelled if failure == "deadline" else ValueError) as caught:
        list(owner.stream(PreparedPrompt((), "test", (1,), 8), cancellation=token))
    if failure == "deadline":
        assert caught.value.cause.origin == "token_deadline"
    else:
        assert str(caught.value) == "partial sampler"
    sampler.close.assert_called_once_with()
    assert owner._llm._sampler is None and not owner._slot.locked()
