"""Application boundary checks on disposable roots only."""

import os
from types import SimpleNamespace

import pytest

from app import config


@pytest.mark.parametrize('layer', ['default', 'saved', 'local', 'bare', 'prefixed', 'empty'])
def test_explicit_and_absent_settings(monkeypatch, layer):
    name = 'NEXT_AUTO_DELEGATION'
    rank = ['default', 'saved', 'local', 'bare', 'prefixed', 'empty'].index(layer)
    env = {}
    if rank >= 3:
        env[name] = 'false'
    if rank >= 4:
        env['AKANE_' + name] = 'true' if rank == 4 else ''
    monkeypatch.setattr(os, 'environ', env)
    monkeypatch.setattr(config, '_local_secrets', SimpleNamespace(NEXT_AUTO_DELEGATION=True) if rank >= 2 else None)
    saved = {name: False} if rank else {}
    settings = config.load_settings(saved)
    assert settings.next_auto_delegation == (rank in (0, 2, 4))
    assert settings.deliberate_l2 == settings.next_auto_delegation
    assert (name in config.runtime_preference_view(saved)[1]) == (rank >= 2)


def test_private_path_collision_and_offline_return(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.delenv('AKANE_NEXT_DATA_DIR', raising=False)
    old = root / 'app/runtime'
    config.write_runtime_preferences(old, {'NEXT_L2_CONCURRENT': False})
    assert config.next_preferences_directory(root) == old
    new = root / 'runtime'
    old.rename(new)
    assert config.read_runtime_preferences(config.next_preferences_directory(root)) == {'NEXT_L2_CONCURRENT': False}
    old.mkdir()
    with pytest.raises(ValueError, match='Conflicting'):
        config.next_preferences_directory(root)
    old.rmdir()
    new.rename(old)
    assert config.next_preferences_directory(root) == old
    for directory in (root / 'secrets', root / 'runtime'):
        with pytest.raises(ValueError):
            config.validate_storage_path(root, directory)


def test_local_settings_collision_before_execution(tmp_path):
    root = tmp_path.resolve()
    legacy = root / 'app/secrets/local_secrets.py'
    legacy.parent.mkdir(parents=True)
    current = root / 'secrets/local_secrets.py'
    current.parent.mkdir()
    legacy.write_text('NEXT_AUTO_DELEGATION = False')
    assert config._load_local(root).NEXT_AUTO_DELEGATION is False
    current.write_text('raise AssertionError')
    with pytest.raises(ValueError, match='Conflicting'):
        config._load_local(root)
    legacy.replace(current)
    assert config._load_local(root).NEXT_AUTO_DELEGATION is False


@pytest.fixture
def application(tmp_path, monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock
    from app.companion import next_adapter
    from scripts.gguf_fixture import metadata_only_gguf
    from test_automatic_finding_delivery import Model

    root = tmp_path.resolve()
    (root / 'app').mkdir()
    model = Model(root / 'fixture.gguf', 'l1')
    model.model_path.write_bytes(metadata_only_gguf('gemma4'))
    model.clear_conversation_context = Mock()
    model.close = Mock()
    monkeypatch.setattr(os, 'environ', {})
    monkeypatch.setattr(config, '_local_secrets', None)
    settings = replace(config.load_settings({}), project_root=root, next_runtime='shared',
                       model_path=str(model.model_path), next_async_delegation=False, next_auto_delegation=False)
    monkeypatch.setattr(next_adapter, 'SETTINGS', settings)
    monkeypatch.setattr(next_adapter, 'NativeModel', lambda path: model)
    app = next_adapter.NextCompanion()
    assert app.root == root / 'data'
    try:
        yield app, model
    finally:
        app.close()


def test_forgetting_drains_and_keeps_the_owner(application):
    from app.ai.contracts import HistoryEntry
    from uuid import uuid4

    app, model = application
    app.start()
    session = app._session('popup')
    turn = uuid4()
    app._store.append_turn(session.conversation_id, HistoryEntry(turn, 'user', 'private fixture'),
                           HistoryEntry(turn, 'assistant', 'okay'))
    app.edit_memory(proposal=dict(source_turn_id=str(turn), text='private fixture', confirmed=True))
    assert len(app.memories()) == 1
    held = app.reserve('popup', 'busy', include_messages=False, text='busy')
    assert not app.forget_all_memory()['reset_started']
    model.clear_conversation_context.assert_not_called()
    app.cancel('popup', generation_id=str(held.turn_id))
    app.run_turn(held, 'busy', skip_memory=True, on_delta=lambda _: None)
    assert app.forget_all_memory() == {'memory_reset': True, 'restart_required': False}
    assert app.messages() == [] and app.memories() == []
    assert app._session('popup').created_at != session.created_at
    assert app.ready and app._native_model is model
    model.clear_conversation_context.assert_called_once_with()
    model.close.assert_not_called()
    app.close()
    model.close.assert_called_once_with()


def test_failed_context_reset_closes_admission_without_purge(application):
    app, model = application
    app.start()
    sentinel = app.root / 'profile.json'
    before = sentinel.read_bytes()
    model.clear_conversation_context.side_effect = RuntimeError('busy slot')
    with pytest.raises(RuntimeError, match='busy slot'):
        app.forget_all_memory()
    assert not app.ready and sentinel.read_bytes() == before
