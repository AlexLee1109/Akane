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
