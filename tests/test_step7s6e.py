"""Use disposable synthetic projects for all default path and relocation checks."""

import json
import os
from uuid import uuid4, uuid5

import pytest

from app.ai.memory.files import LOCAL_PROFILE_ID as OWNER, _fence, closing_fd
from app.ai.memory.storage import JSONContinuityStore
from app.companion.migrate_storage import migrate_default_storage
from app.core import config


@pytest.fixture
def project(tmp_path, monkeypatch):
    for key in ('AKANE_DATA_DIR', 'DATA_DIR', 'AKANE_NEXT_DATA_DIR'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config, '_local_secrets', None)
    (tmp_path / 'app').mkdir()
    return tmp_path


def managed(project):
    return JSONContinuityStore(config.next_data_directory(project), OWNER, project=project)


def seed(project):
    path = project / 'app/memory'
    with JSONContinuityStore(path, OWNER, single_profile=True) as store:
        store.create_session(uuid5(OWNER, 'session:popup'))
    return path


def test_fresh_default_and_fence(project):
    path = project / 'data'
    assert config.next_data_directory(project) == path and not path.exists()
    with pytest.raises(ValueError):
        JSONContinuityStore(path, uuid4(), project=project)
    with managed(project) as one, managed(project) as two:
        assert one.profile == two.profile
        with pytest.raises(BlockingIOError):
            _fence(project)
    assert (path / 'profile.json').is_file()
    with closing_fd(_fence(project)), pytest.raises(BlockingIOError):
        managed(project)
    with managed(project) as reopened:
        assert reopened.profile_id == OWNER
    path.rename(project / 'elsewhere')
    with pytest.raises(ValueError):
        managed(project)
    assert not path.exists()


def test_source_alone_and_explicit_custom(project, monkeypatch):
    path = seed(project)
    assert config.next_data_directory(project) == path
    with managed(project) as old:
        assert old.get_session(uuid5(OWNER, 'session:popup')).revision == 0
    assert not (project / 'data').exists()
    monkeypatch.setenv('AKANE_NEXT_DATA_DIR', 'custom')
    with managed(project) as custom:
        assert custom.list_sessions() == ()
    assert (project / 'custom/profiles' / str(OWNER)).is_dir()
    assert config.next_preferences_directory(project) == project / 'custom.settings'
    (project / 'custom/runtime-settings.json').touch()
    with pytest.raises(ValueError):
        config.next_preferences_directory(project)
    monkeypatch.setenv('AKANE_NEXT_DATA_DIR', 'app/memory')
    assert config.next_preferences_directory(project) == project / 'app/runtime'
    assert config.next_data_directory(project) == path
    monkeypatch.setenv('AKANE_NEXT_DATA_DIR', 'data')
    with pytest.raises(ValueError):
        managed(project)


@pytest.mark.parametrize('name', ['data', 'data/companion-v1', 'akane_next/data',
                                  'app/.memory-migration', 'app/memory/data', 'app/memory'])
def test_occupied_or_former_tree_blocks_initialization(project, name):
    (project / name).mkdir(mode=0o700, parents=True)
    with pytest.raises(ValueError):
        managed(project)
    assert not list(project.rglob('profile.json'))


@pytest.mark.parametrize('name', ['app/runtime', 'app/memory/child', 'data/sub',
                                  'legacy/companion-v1', '.akane-storage', 'legacy', 'app'])
def test_overlap(project, monkeypatch, name):
    monkeypatch.setenv('DATA_DIR', 'data')
    with pytest.raises(ValueError):
        managed(project)
    monkeypatch.setenv('AKANE_DATA_DIR', 'legacy')
    assert config.next_data_directory(project) == project / 'data'
    monkeypatch.setenv('AKANE_NEXT_DATA_DIR', name)
    with pytest.raises(ValueError):
        managed(project)


def test_former_profile_flatten_then_reopen(project):
    source = project / 'akane_next/data'
    popup = uuid5(OWNER, 'session:popup')
    with JSONContinuityStore(source, OWNER) as store:
        original = store.create_session(popup)
    config.write_runtime_preferences(source, {'NEXT_L2_CONCURRENT': False})
    migrate_default_storage(project, check_idle=lambda path: None)
    assert (project / 'app/memory/sessions/popup.json').exists()
    assert config.read_runtime_preferences(project / 'app/runtime') == {'NEXT_L2_CONCURRENT': False}
    with managed(project) as opened:
        assert opened.get_session(popup) == original
