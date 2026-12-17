"""Application boundary checks on disposable roots only."""

import json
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
    from app import session as session_runtime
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
    monkeypatch.setattr(session_runtime, 'SETTINGS', settings)
    monkeypatch.setattr(session_runtime, 'NativeModel', lambda path: model)
    app = session_runtime.Application()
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


def test_server_lifetime_and_authentication(application, monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    from app import server

    app, model = application
    make = Mock(return_value=app)
    monkeypatch.setattr(server, 'Application', make)
    monkeypatch.setattr(server, 'SETTINGS', replace(app.settings, server_api_token='test-only'))
    routes = server.create_app()
    make.assert_not_called()
    backend, _ = server.serve_in_thread('127.0.0.1', 0)
    try:
        make.assert_called_once_with()
        assert routes.state.companion is None
        base = 'http://127.0.0.1:' + str(backend._socket.getsockname()[1])
        with urlopen(base + '/health', timeout=5) as response:
            assert json.load(response)['model_loaded'] is True
        for headers, expected in [({}, 401), ({'Host': 'example.invalid'}, 403),
                                  ({'Origin': 'https://example.invalid'}, 403)]:
            with pytest.raises(HTTPError) as error:
                urlopen(Request(base + '/api/state', headers=headers), timeout=5)
            assert error.value.code == expected
            error.value.close()
        for headers in [{'Authorization': 'Bearer test-only'}, {'X-Akane-Token': 'test-only'}]:
            with urlopen(Request(base + '/api/state', headers=headers), timeout=5) as response:
                assert json.load(response)['messages'] == []
    finally:
        backend.shutdown()
    model.close.assert_called_once_with()


def test_startup_rollback_after_host_construction(application, monkeypatch):
    from app.session import Application

    app, model = application
    with monkeypatch.context() as patch:
        def fail():
            raise RuntimeError('simulated thread startup failure')
        patch.setattr(app, '_start_delivery', fail)
        with pytest.raises(RuntimeError, match='simulated thread'):
            app.start()
    assert not app.ready and app._store is None and app._server_lock is None
    model.close.assert_called_once_with()
    replacement = Application()
    try:
        replacement.start()
        assert replacement.ready
    finally:
        replacement.close()


def test_popup_bridge_settings_and_assets(application, monkeypatch):
    from dataclasses import replace
    from urllib.error import HTTPError
    from urllib.request import urlopen
    from urllib.parse import urlsplit
    from app import server
    from app.ui import popup
    from companion_http import listener

    app, _ = application
    settings = replace(app.settings, server_api_token='test-popup')
    monkeypatch.setattr(server, 'SETTINGS', settings)
    with listener(app) as base:
        monkeypatch.setattr(popup, 'SETTINGS', replace(settings, popup_backend_url=base))
        window = popup.PopupApp()
        assert window._serializable is False
        assert window.api.send_message_stream == window.send_message_stream
        start = urlsplit(window._build_start_url())
        assert start.scheme == 'file' and start.path.endswith('/ui/static/index.html')
        assert 'popup_role=companion' in start.query and 'test-popup' not in start.query
        assert window.api.runtime_preferences()['effective'] == settings.runtime_configuration()
        assert 'error' in window.api.runtime_preferences({'invalid': True})
        window._ensure_server()
        assert window.server is None
        for name in ('app.js', 'index.html', 'styles.css', 'background-tasks.js'):
            with urlopen(base + '/' + name, timeout=5) as response:
                assert response.read() == (window.static_index.parent / name).read_bytes()
        for path in ('%2e%2e/config.py', '.akane-mouth-v18/installed.json', 'icons/../popup.py'):
            with pytest.raises(HTTPError) as error:
                urlopen(base + '/' + path, timeout=5)
            assert error.value.code == 404
            error.value.close()


def test_popup_reset_timeout_and_local_only(monkeypatch):
    from unittest.mock import Mock
    from app.ui import popup

    transport = Mock()
    transport.open.side_effect = TimeoutError
    monkeypatch.setattr(popup, '_LOOPBACK_OPENER', transport)
    client = popup.WindowApi(SimpleNamespace(backend_url='http://127.0.0.1:1234'))
    assert 'Do not retry' in client.runtime_preferences({'forget_all': True})['error']
    assert transport.open.call_args.kwargs == {'timeout': 180}
    assert transport.open.call_args.args[0].get_header('X-akane-settings') == '1'
    client.app.backend_url = 'http://example.invalid'
    assert 'error' in client.runtime_preferences()
    transport.open.assert_called_once()
