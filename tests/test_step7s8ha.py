"""Experimental GPU policy boundaries without a binding or real model weights."""
from dataclasses import replace
import os
from unittest.mock import patch

import pytest

from app import config, session
from app.ai.inference.model import GenerationMetrics, NativeProfile
from scripts.gguf_fixture import metadata_only_gguf


KEY = 'NEXT_L2_CONCURRENT'


def test_restart_only_and_override_precedence(tmp_path, monkeypatch):
    with patch.dict(os.environ, clear=True):
        monkeypatch.setattr(config, '_local_secrets', None)
        monkeypatch.setattr(config, 'PROJECT_ROOT', tmp_path)
        active = config.load_settings({})
        active.next_l1_model_path.parent.mkdir()
        active.next_l1_model_path.write_bytes(metadata_only_gguf('gemma4'))
        active.next_l2_model_path.write_bytes(metadata_only_gguf('qwen35'))
        prefs = tmp_path / 'prefs'
        assert not active.next_l2_concurrent
        for value in (True, False):
            view = config.runtime_preferences(prefs, active, {KEY: value})
            assert view['restart_required'] and view['configured']['concurrent'] is value
            assert view['effective']['concurrent'] is not value
            active = config.load_settings(config.read_runtime_preferences(prefs))
            assert active.next_l2_concurrent is value and active.deliberate_l2
            assert not config.runtime_preferences(prefs, active)['restart_required']
        os.environ[KEY] = 'true'
        assert config.runtime_preferences(prefs, active)['configured']['concurrent']
        os.environ['AKANE_' + KEY] = 'false'
        view = config.runtime_preferences(prefs, active)
        assert KEY in view['overrides'] and not view['configured']['concurrent']
        with pytest.raises(ValueError, match='override'):
            config.runtime_preferences(prefs, active, {KEY: True})
        assert config.read_runtime_preferences(prefs) == {KEY: False}


def test_backend_must_match_even_when_authorized(monkeypatch):
    with patch.dict(os.environ, clear=True):
        monkeypatch.setattr(config, '_local_secrets', None)
        settings = config.load_settings({KEY: True})
    g = NativeProfile('on', 'on', 'qualified', (), 'last', 'last')
    q = NativeProfile('auto', 'auto', 'qualified', (), 'last', 'last')
    monkeypatch.setattr(session.resources, 'calibrated_host', lambda: True)
    assert not session._pair_blocker(settings, g, q)
    assert session._pair_blocker(replace(settings, next_l2_context_size=4096), g, q)
    assert session._pair_blocker(replace(settings, next_l2_thinking=False), g, q)
    assert session._pair_blocker(settings, replace(g, outputs='stock'), q)
    assert 'unsupported_binding' in session._pair_blocker(settings, g, replace(q, reason='unsupported_binding'))
    monkeypatch.setattr(session.resources, 'calibrated_host', lambda: False)
    assert session._pair_blocker(settings, g, q)


def test_only_open_intersecting_sampling_intervals_count():
    q = GenerationMetrics(50, 256, sampled_tokens=3, started_monotonic=1, first_token_seconds=1,
                          last_checkpoint_monotonic=5)
    g = replace(q, started_monotonic=3, last_checkpoint_monotonic=6)
    assert session._sampling_together(g, q)
    for inactive in (None, replace(q, generator_exit_monotonic=6), replace(q, first_token_seconds=None),
                     replace(q, last_checkpoint_monotonic=4), replace(q, sampled_tokens=1)):
        assert not session._sampling_together(g, inactive)
