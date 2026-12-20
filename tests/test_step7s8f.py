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
