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
