"""Use disposable synthetic projects for all default path and relocation checks."""

from datetime import datetime, timezone
from hashlib import sha256
from types import SimpleNamespace
import json
import os
from uuid import uuid4, uuid5

import pytest

from app.ai.memory.files import LOCAL_PROFILE_ID as OWNER, _fence, closing_fd
from app.ai.memory.storage import JSONContinuityStore
from scripts import evaluate_step7s5b as b, evaluate_step7s5d as d, evaluate_step7s5f as f
from app.companion import relocate as relocation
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


def move(project, rollback=False):
    return relocation.relocate(project, rollback=rollback, check_idle=lambda path: None)


def test_latest_revision_consumption_and_rollback(project):
    old = seed(project)
    popup = uuid5(OWNER, 'session:popup')
    config.write_runtime_preferences(project / 'app/runtime', {'NEXT_L2_CONCURRENT': False})
    prefs = project / 'app/runtime/runtime-settings.json'
    original = prefs.read_bytes()
    with managed(project) as store:
        session = store.get_session(popup)
        memory = b.JSONMemoryStore(store)
        turn = f.append(store, session, 'Green notebook.', 'Acknowledged.')
        proposed = memory.propose(popup, turn, 'Green notebook.', memory_id=uuid4())
        memory.approve(proposed, expected_revision=0, approval=b.MemoryApproval(
            OWNER, proposed.memory_id, 'admit', datetime.now(timezone.utc), True))
        d.publish(store, session, 'Delivered', 'First')
        removed = d.publish(store, session, 'Withdrawn', 'Second', deliver=False)
        f.withdraw_finding(store, removed)
        pending = d.publish(store, session, 'Pending', 'Third', deliver=False)
        summaries, limits = b.JSONSummaryStore(store), b.CompactionLimits()
        token = d.TurnCancellationOwner().begin(uuid4())
        captured = summaries.capture_segment(popup, max_exchanges=1, limits=limits, cancellation=token)
        candidate = b.SegmentCandidate('Green notebook.', 1, datetime.now(timezone.utc), 'fixture',
                                       None, 256, 64, b.GenerationInfo(300, 64, 64, 1, 2))
        summaries.commit_segment(captured, candidate, checkpoint_id=uuid4(), limits=limits, cancellation=token)
    orphan = old / 'findings' / f'popup.orphaned-{uuid4()}.json'
    orphan.write_bytes(b'preserve unparsed')
    orphan.chmod(0o600)
    temporary = old / 'sessions' / f'.{uuid4()}.tmp'
    temporary.touch(mode=0o600)
    files = relocation._inventory(old)
    assert move(project) == move(project) == 'data'
    assert not old.exists()
    backup, = (project / '.akane-storage').glob('*/backup')
    assert relocation._inventory(backup) == files
    files.pop(str(temporary.relative_to(old)))
    assert relocation._inventory(project / 'data') == files
    with managed(project) as reopened:
        session = reopened.get_session(popup)
        epoch = uuid4()
        (request, _, _), = f.recover_findings(reopened, session, epoch)
        key = request.request_id
        assert key == pending.request_id
        token = d.TurnCancellationOwner().begin(uuid4())
        claim = d.DeliveryClaim(d.TaskReference(key, epoch), uuid4(), OWNER, popup, session.created_at,
                                token.turn_id, session.revision, request.detached.source_sha256,
                                sha256(b'Third').hexdigest())
        reopened.commit_continuation(claim, d.HistoryEntry(token.turn_id, 'assistant', 'Delivered.',
            attribution=d.SourceAttribution('l1', f'{OWNER}:{popup}:{token.turn_id}:assistant',
                                            d.delivery_uri(key))), token)
    with managed(project) as second:
        assert not f.recover_findings(second, second.get_session(popup), uuid4())
        f.append(second, session, 'Latest', 'After cutover.')
    latest = relocation._inventory(project / 'data')
    assert move(project, True) == move(project, True) == 'app/memory'
    assert not (project / 'data').exists() and relocation._inventory(old) == latest
    with managed(project) as restored:
        assert not f.recover_findings(restored, restored.get_session(popup), uuid4())
        assert restored.transcript(popup)[-1].text == 'After cutover.'
        assert b.JSONMemoryStore(restored).list_active().records[0].memory_id == proposed.memory_id
    assert prefs.read_bytes() == original


@pytest.mark.parametrize('problem', ['symlink', 'hardlink', 'mode', 'malformed', 'deep', 'foreign',
                                     'extra', 'mixed', 'occupied', 'broken', 'legacy', 'override', 'space'])
def test_refuse_without_cutover(project, monkeypatch, problem):
    old = seed(project)
    path = old / 'sessions/popup.json'
    new = project / 'data'
    if problem == 'symlink':
        path.rename(old / 'other')
        path.symlink_to(old / 'other')
    elif problem == 'hardlink':
        os.link(path, project / 'other')
    elif problem == 'mode':
        path.chmod(0o644)
    elif problem == 'malformed':
        path.write_bytes(b'{')
    elif problem == 'deep':
        path.write_bytes(b'[' * 2000 + b']' * 2000)
    elif problem == 'foreign':
        path.write_text(path.read_text().replace(str(OWNER), str(uuid4())))
    elif problem == 'extra':
        (old / 'unknown').touch(mode=0o600)
    elif problem == 'mixed':
        (new / 'companion-v1').mkdir(parents=True)
    elif problem == 'occupied':
        new.mkdir(mode=0o700)
    elif problem == 'broken':
        new.symlink_to(project / 'missing')
    elif problem == 'legacy':
        monkeypatch.setenv('DATA_DIR', 'data')
    elif problem == 'override':
        monkeypatch.setenv('AKANE_NEXT_DATA_DIR', 'app/memory')
    else:
        monkeypatch.setattr(relocation.shutil, 'disk_usage', lambda p: SimpleNamespace(free=0))
    before = path.read_bytes()
    with pytest.raises((OSError, ValueError, RuntimeError)):
        move(project)
    assert path.read_bytes() == before and not (new / 'profile.json').exists()


@pytest.mark.parametrize('lock', ['.lock', '.server.lock', 'opener'])
def test_live_lease(project, lock):
    old = seed(project)
    with (managed(project) if lock == 'opener' else closing_fd(relocation._lease(old / lock))):
        with pytest.raises(BlockingIOError):
            move(project)
    assert move(project) == 'data'


def test_no_replace_even_if_appears_late(project, monkeypatch):
    seed(project)
    real = relocation._rename

    def conflict(before, after):
        if after == project / 'data':
            after.mkdir(mode=0o700)
        real(before, after)

    monkeypatch.setattr(relocation, '_rename', conflict)
    with pytest.raises(FileExistsError):
        move(project)
    assert not list((project / 'data').iterdir())
    with pytest.raises(ValueError):
        managed(project)
    with pytest.raises(ValueError):
        move(project)
    assert list((project / '.akane-storage').glob('*/original/profile.json'))


def test_failed_sync_and_changed_stage(project, monkeypatch):
    old = seed(project)
    original = relocation._inventory(old)
    with monkeypatch.context() as patch:
        patch.setattr(os, 'fsync', fail_sync)
        with pytest.raises(OSError):
            move(project)
    assert relocation._inventory(old) == original

    def interrupt(before, after):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(relocation, '_rename', interrupt)
        with pytest.raises(KeyboardInterrupt):
            move(project)
    staged, = (project / '.akane-storage').glob('*/stage/profile.json')
    staged.write_text('{}')
    with pytest.raises(ValueError):
        move(project)
    assert move(project, True) == 'app/memory'
    assert relocation._inventory(old) == original


def fail_sync(fd):
    raise OSError('simulated failure')


@pytest.mark.parametrize('phase', ['copying', 'prepared', 'parked', 'published', 'committed'])
@pytest.mark.parametrize('abort', [False, True])
def test_interrupted_activation(project, phase, abort, monkeypatch):
    old = seed(project)
    files = relocation._inventory(old)
    save = relocation._save_journal

    def interrupt(root, **state):
        save(root, **state)
        if state['phase'] == phase:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(relocation, '_save_journal', interrupt)
        with pytest.raises(KeyboardInterrupt):
            move(project)
    if phase != 'committed':
        with pytest.raises(ValueError):
            managed(project)
    expected = 'app/memory' if abort else 'data'
    assert move(project, abort) == expected
    assert relocation._inventory(project / expected) == files
    assert config.next_data_directory(project) == project / expected


def test_undated_legacy_receipt_is_preserved_and_never_restored(project):
    path = seed(project)
    popup = uuid5(OWNER, 'session:popup')
    with managed(project) as store:
        request = d.publish(store, store.get_session(popup), 'Older', 'Recorded', deliver=False)
    file = path / 'findings/popup.json'
    data = json.loads(file.read_bytes())
    row = data['findings'][str(request.request_id)]
    del row['completed_at'], row['evidence_sha256']
    file.write_text(json.dumps(data))
    original = file.read_bytes()
    for rollback in (False, True):
        root = project / move(project, rollback)
        with managed(project) as store:
            assert not f.recover_findings(store, store.get_session(popup), uuid4())
        assert (root / 'findings/popup.json').read_bytes() == original


def test_linked_parent_and_alias_are_not_adopted(project, monkeypatch):
    old = seed(project)
    (project / 'alias').symlink_to(old)
    for name in ('alias', 'DATA', 'APP/memory', 'app/../data'):
        monkeypatch.setenv('AKANE_NEXT_DATA_DIR', name)
        with pytest.raises(ValueError):
            managed(project)
    monkeypatch.delenv('AKANE_NEXT_DATA_DIR')
    (project / '.akane-storage').symlink_to(old)
    with pytest.raises((ValueError, OSError)):
        move(project)
    assert not (old / 'lock').exists()
