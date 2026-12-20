"""7S8F production profile and activation contracts. No native model required."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app import config
from app.ai.inference import model


def test_embedding_precedence_and_validation(monkeypatch):
    monkeypatch.setenv("NEXT_L1_EMBEDDING", "on")
    monkeypatch.setenv("AKANE_NEXT_L1_EMBEDDING", "AUTO")
    assert config._raw("NEXT_L1_EMBEDDING").casefold() == "auto"
    with pytest.raises(ValueError, match="NEXT_L1_EMBEDDING"):
        replace(config.SETTINGS, next_l1_embedding="yes").validate()


def test_unknown_profile_retains_stock(tmp_path):
    path = tmp_path / "unknown.gguf"
    path.touch()
    assert model.gemma_profile(path, 4096, "auto").embedding == "auto"
    pytest.importorskip("llama_cpp")
    assert model.gemma_profile(path, 4096, "on").embedding == "auto"
    assert not model._supported_binding(SimpleNamespace(__version__="0.3.39"))
    assert not model.NativeModel.supports_independent_overlap


@pytest.mark.parametrize("mode, expected", [("auto", 1), ("on", 2)])
def test_named_lazy_field_before_load_preserves_callbacks(mode, expected):
    calls = []
    api = SimpleNamespace(LLAMA_LAZY_MODE_ON=2, llama_progress_callback=lambda fn: fn,
                          ggml_abort_callback=lambda fn=None: fn, llama_set_abort_callback=lambda *args: None)

    class Binding:
        def __init__(self):
            self.model_params = SimpleNamespace(lazy_mode=1)
            calls.append((self.model_params.lazy_mode, self.model_params.progress_callback(0, None)))
            self._model = object()
            self.context_params = SimpleNamespace()
            assert not self.context_params.abort_callback(None)
            self._ctx = SimpleNamespace(ctx=object())

    def cancelled():
        return False

    cancelled.checkpoint = calls.append
    model._load_with_checkpoints(Binding, api, cancelled, profile=model.NativeProfile(mode, mode))
    assert calls == ["model_params", (expected, True), "_model", "_ctx"]

@pytest.mark.parametrize("invalid", ["logits_all", "draft", "embeddings", "sequences", "outputs"])
def test_one_row_incompatible_shapes(invalid):
    ctx = SimpleNamespace(n_seq_max=1, n_outputs_max=1, embeddings=False)
    llm = SimpleNamespace(context_params=ctx, _logits_all=False, draft_model=None)
    model._require_text_batch(llm)
    if invalid == "logits_all":
        llm._logits_all = True
    elif invalid == "draft":
        llm.draft_model = object()
    elif invalid == "embeddings":
        ctx.embeddings = True
    elif invalid == "sequences":
        ctx.n_seq_max = 2
    else:
        ctx.n_outputs_max = 0
    with pytest.raises(ValueError, match="last-logits"):
        model._require_text_batch(llm)


@pytest.mark.parametrize("option", ["logits_all", "embedding", "draft_model"])
def test_one_row_rejects_before_native_dispatch(option):
    with pytest.raises(ValueError, match="Incompatible"):
        model._load_with_checkpoints(None, None, None,
                                     profile=model.NativeProfile("auto", outputs="last"), **{option: True})


def test_row_limit_is_independent(monkeypatch):
    with pytest.raises(ValueError, match="NEXT_L1_OUTPUTS"):
        replace(config.SETTINGS, next_l1_outputs="none").validate()
    assert not model._last_row_supported(SimpleNamespace())
    monkeypatch.setenv("AKANE_NEXT_L1_OUTPUTS", "stock")
    assert config._settings(*config.runtime_preference_view({}), {}).next_l1_outputs == "stock"
