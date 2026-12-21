"""Offline, no-replace relocation of the managed flat profile. Never merge roots."""

import argparse
from contextlib import ExitStack
import ctypes
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from uuid import uuid4, uuid5

from .compaction import JSONSummaryStore
from .files import (
    DIAGNOSTICS_FILE, LOCAL_PROFILE_ID as _PROFILE_ID, _check_path, _read, _root, _sync_directory,
    _active_root, _check_defaults, _fence, _identity, _journal, _lease, _private_directory,
    _publish, _regular, _save_journal, _stored_uuid, _temporary, closing_fd,
)
from .findings import _delivered, _read_finding, _receipts, historical_evidence
from .memory import JSONMemoryStore
from .storage import JSONContinuityStore

_OLD, _NEW = 'app/memory', 'data'
_LOCKS = ('.server.lock', '.lock')
_FOLDERS = {'sessions', 'summaries', 'findings'}


def _former_inventory(root):
    entries = {}
    for path in (root, *root.rglob('*')):
        info = path.lstat()
        directory = stat.S_ISDIR(info.st_mode)
        if info.st_uid != os.getuid() or (not directory and not stat.S_ISREG(info.st_mode)):
            raise ValueError('Unexpected ownership or file type in the former store.')
        if not directory and info.st_nlink != 1:
            raise ValueError('Hard-linked files cannot be migrated.')
        digest = None if directory else sha256(path.read_bytes()).digest()
        entries[path.relative_to(root)] = (info.st_ino, info.st_mode, digest)
    return entries


def _sync(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _sync_directory(descriptor)
    finally:
        os.close(descriptor)


def migrate_default_storage(root, *, check_idle):
    with closing_fd(_fence(root)):
        for name in ('app/memory/data', 'akane_next/data', 'app/runtime'):
            _check_path(root / name)
        if _journal(root) or os.path.lexists(root / 'data'):
            raise ValueError('Conflicting default storage.')
        _flatten(root, check_idle)


def _flatten(root, check_idle):
    from app.config import _private_path, _PREFERENCE_FILE, read_runtime_preferences

    target, runtime = root / 'app/memory', _private_path(root, 'runtime')
    marker = root / 'app/.memory-migration'
    old = [path for path in (target / 'data', root / 'akane_next/data') if os.path.lexists(path)]
    if len(old) != 1 or os.path.lexists(marker):
        raise ValueError('Expected one former store and no interrupted relocation.')
    source, = old
    if os.path.lexists(target) and (source.parent != target or target.is_symlink()
                                   or set(target.iterdir()) != {source}):
        raise ValueError('The flattened memory destination is already occupied.')
    profile = source / 'profiles' / str(_PROFILE_ID)
    settings = source / _PREFERENCE_FILE
    if (set(source.iterdir()) - {profile.parent, settings} or set(profile.parent.iterdir()) != {profile}
            or (os.path.lexists(settings) and os.path.lexists(runtime))):
        raise ValueError('Unexpected files, multiple profiles, or an existing settings destination.')

    check_idle(source)
    with ExitStack() as locks:
        for path in (source, profile):
            descriptor = _root(path)
            locks.callback(os.close, descriptor)
        if _read(descriptor, 'profile.json').get('profile_id') != str(_PROFILE_ID):
            raise ValueError('The former store belongs to a different profile.')
        for name in ('.server.lock', '.lock'):
            try:
                lease = os.open(name, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
            except FileNotFoundError:
                continue
            locks.callback(os.close, lease)
            _regular(lease)
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = _former_inventory(profile)
        preference = read_runtime_preferences(source)
        preference_info = _former_inventory(source).get(Path(_PREFERENCE_FILE)) if settings.exists() else None
        popup = uuid5(_PROFILE_ID, 'session:popup')
        aliases = {}
        for folder, suffix in (('sessions', '.json'), ('findings', '.json'),
                               ('summaries', '.json'), ('summaries', '.segments.json')):
            before = Path(folder) / f'{popup}{suffix}'
            after = Path(folder) / f'popup{suffix}'
            if after in original:
                raise ValueError('A popup filename already exists in the former store.')
            if before in original:
                aliases[before] = after

        marker.mkdir(mode=0o700)
        _sync(marker.parent)
        parked = marker / 'former'
        moves = []
        runtime_created = False

        def move(before, after):
            if os.path.lexists(after):
                raise ValueError('A migration destination was occupied.')
            before.rename(after)
            moves.append((before, after))
            _sync(before.parent)
            if before.parent != after.parent:
                _sync(after.parent)

        try:
            move(source, parked)
            if source.parent == target:
                target.rmdir()
            move(parked / profile.relative_to(source), target)
            for before, after in aliases.items():
                move(target / before, target / after)
            if preference_info is not None:
                runtime.mkdir(mode=0o700)
                runtime_created = True
                moved_settings = runtime / _PREFERENCE_FILE
                move(parked / _PREFERENCE_FILE, moved_settings)
                if (_former_inventory(runtime).get(Path(_PREFERENCE_FILE)) != preference_info
                        or read_runtime_preferences(runtime) != preference):
                    raise ValueError('Relocated settings do not match the former settings.')
            if _former_inventory(target) != {aliases.get(path, path): info for path, info in original.items()}:
                raise ValueError('Relocated profile does not match the former profile.')
        except BaseException:
            for before, after in reversed(moves):
                before.parent.mkdir(mode=0o700, exist_ok=True)
                after.rename(before)
                _sync(before.parent)
                if before.parent != after.parent:
                    _sync(after.parent)
            if runtime_created:
                runtime.rmdir()
            marker.rmdir()
            _sync(marker.parent)
            raise
        (parked / 'profiles').rmdir()
        parked.rmdir()
        marker.rmdir()
        _sync(marker.parent)


def _require_idle(path):
    handles = subprocess.run(['/usr/sbin/lsof', '-t', '+D', str(path)], capture_output=True, timeout=10)
    if handles.returncode != 1 or handles.stdout or handles.stderr:
        raise RuntimeError('Stop Akane and all tools using the former store before migrating it.')


def _rename(source, destination):
    # Both supported calls fail atomically if even an empty destination exists.
    libc = ctypes.CDLL(None, use_errno=True)
    before, after = os.fsencode(source), os.fsencode(destination)
    if sys.platform == 'darwin':
        result = libc.renamex_np(before, after, 4)  # RENAME_EXCL
    elif sys.platform == 'linux':
        result = libc.renameat2(-100, before, -100, after, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise OSError('No exclusive rename primitive.')
    if result:
        raise OSError(ctypes.get_errno(), 'Exclusive directory rename failed.')


def _mkdir(path):
    path.mkdir(mode=0o700)
    _sync(path.parent)


def _file(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        _regular(fd)
        if stat.S_IMODE(os.fstat(fd).st_mode) != 0o600:
            raise ValueError('Invalid profile file permissions.')
        return os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise


def _inventory(path):
    """Hash only recognized files. Keep orphan bytes opaque and temporaries backup-only."""
    _private_directory(path)
    names = set(os.listdir(path))
    sessions = path / 'sessions'
    _private_directory(sessions)
    stems = {name[:-5] for name in os.listdir(sessions) if name.endswith('.json')}
    result = {}
    for group in ['', *sorted(_FOLDERS & names)]:
        folder = path / group
        _private_directory(folder)
        if group:
            result[group] = None
        for name in sorted(os.listdir(folder)):
            if not group and name in _FOLDERS:
                continue
            item = folder / name
            with _file(item) as stream:
                if not group and name in _LOCKS:
                    if stream.read(1):
                        raise ValueError('Unexpected storage lease contents.')
                    continue
                if not _temporary(name):
                    if group == 'findings' and '.orphaned-' in name and name.endswith('.json'):
                        stem, suffix = name[:-5].split('.orphaned-')
                        _stored_uuid(suffix)
                        if stem != 'popup':
                            _stored_uuid(stem)
                    elif group:
                        suffix = '.segments.json' if group == 'summaries' and name.endswith('.segments.json') else '.json'
                        if not name.endswith(suffix) or name[:-len(suffix)] not in stems:
                            raise ValueError('Unbound profile archive.')
                    elif name not in ('profile.json', 'memories.json', DIAGNOSTICS_FILE):
                        raise ValueError('Unknown profile payload.')
                digest = sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
                result[str(item.relative_to(path))] = [stream.tell(), digest.hexdigest()]
    if 'profile.json' not in result:
        raise ValueError('Missing profile.')
    return result


def _records(path, files):
    """Decode from a cold descriptor under the caller's locks. No repairs or proposals."""
    with closing_fd(os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)) as directory, \
            JSONContinuityStore._offline_view(directory) as store:
        profile = store._read_profile()
        memories, records = {}, ()
        if 'memories.json' in files:
            memories, records = JSONMemoryStore(store, initialize=False)._state(repair=False)
        summaries = JSONSummaryStore(store, initialize=False)
        schemas = {'profile.json': 1}
        if memories:
            schemas['memories.json'] = memories['schema_version']
        sessions = {}
        for name in sorted(os.listdir(store._sessions_dir)):
            if _temporary(name):
                continue
            key = store._session_id(name)
            data, entries = store._load(key)
            session = store._session(data)
            schemas['sessions/' + name] = data['schema_version']
            checkpoint = segments = None
            if 'summaries' in files:
                checkpoint = summaries._read(key)
                if checkpoint:
                    summaries._validate_source(checkpoint, data, entries)
                    schemas['summaries/' + name] = checkpoint.schema_version
                segments = summaries._segments(data, entries, checkpoint)
                segment_name = 'summaries/' + name[:-5] + '.segments.json'
                if segment_name in files:
                    schemas[segment_name] = 1
            receipts = {}
            if 'findings/' + name in files:
                receipts = _receipts(store, session)['findings']
                schemas['findings/' + name] = 1
                for identifier, receipt in receipts.items():
                    if 'invalidated' in receipt:
                        if receipt['invalidated'] is not True:
                            raise ValueError('Invalid withdrawal marker.')
                        receipt = {k: v for k, v in receipt.items() if k != 'invalidated'}
                    _read_finding(store, session, data, entries, identifier, receipt, inspect_legacy=True)
            history = historical_evidence(store, data, entries, memories, records, (), None,
                                          current_receipts=receipts)
            sessions[key] = (session, checkpoint, segments, _delivered(data, entries),
                             history.findings, history.replies)
        return schemas, profile, memories, [(r.memory_id, r.status) for r in records], sessions


def _copy(source, destination, files):
    _mkdir(destination)
    for name, item in sorted(files.items()):
        target = destination / name
        if item is None:
            _mkdir(target)
        else:
            with _file(source / name) as stream, os.fdopen(os.open(
                    target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), 'wb') as output:
                shutil.copyfileobj(stream, output)
                output.flush()
                os.fsync(output.fileno())
    for name in _FOLDERS.intersection(files):
        _sync(destination / name)
    _sync(destination)


def _verify(path, identity, files, records):
    if (_identity(path) != identity or _inventory(path) != files
            or _records(path, files) != records):
        raise ValueError('Storage inventory or record identity changed.')


def _locked(stack, path, check_idle):
    identity = _identity(path)
    _private_directory(path)
    check_idle(path)
    for name in _LOCKS:
        stack.enter_context(closing_fd(_lease(path / name)))
    if identity != _identity(path):
        raise ValueError('Storage directory changed during lock acquisition.')
    return identity


def _located(first, second, identity):
    present = [path for path in (first, second) if os.path.lexists(path)]
    if len(present) != 1 or _identity(present[0]) != identity:
        raise ValueError('Ambiguous storage relocation.')
    return present[0]


def relocate(project: Path, *, rollback=False, check_idle=_require_idle):
    from app.config import _private_path, read_runtime_preferences, validate_storage_path

    if 'AKANE_NEXT_DATA_DIR' in os.environ:
        raise ValueError('Resolve explicit storage overrides before relocating defaults.')
    with ExitStack() as stack:
        stack.enter_context(closing_fd(_fence(project)))
        _check_defaults(project)
        for name in (_OLD, _NEW):
            validate_storage_path(project, project / name)
        control = project / '.akane-storage'
        preferences = read_runtime_preferences(_private_path(project, 'runtime'))
        settings_hash = sha256(json.dumps(preferences, sort_keys=True).encode()).hexdigest()
        state = _journal(project)
        wanted = _OLD if rollback else _NEW
        if not state or state.get('phase') == 'committed':
            source = _active_root(project)
            if not source.exists():
                raise ValueError('No existing managed profile.')
            active = str(source.relative_to(project))
            state = dict(active=active, identity=_identity(source), phase='start')
        else:
            active = state['active']
            if state.get('settings_hash') != settings_hash:
                raise ValueError('Preferences changed during offline relocation.')
            if not isinstance(state.get('files'), dict):
                raise ValueError('Missing source manifest.')
            if state.get('phase') not in ('copying', 'prepared', 'parked', 'published'):
                raise ValueError('Unrecognized relocation phase.')
            run = control / str(_stored_uuid(state['run']))
            if os.path.lexists(run):
                _private_directory(run)
        source = project / active
        target = project / (_NEW if active == _OLD else _OLD)
        preparing = state['phase'] in ('start', 'copying')
        current = source if preparing else _located(source, run / 'original', state['identity'])
        if preparing and os.path.lexists(target):
            raise ValueError('Destination occupied.')
        identity = _locked(stack, current, check_idle)
        files = _inventory(current)
        if identity != state['identity'] or files != state.get('files', files):
            raise ValueError('Source changed since relocation began.')
        records = _records(current, files)
        if preparing and active == wanted:
            if state['phase'] == 'copying':
                _save_journal(project, phase='committed', active=active, identity=identity)
            return active
        payload = {name: item for name, item in files.items() if not _temporary(Path(name).name)}
        if preparing:
            if (identity[0] != control.stat().st_dev or identity[0] != target.parent.stat().st_dev
                    or shutil.disk_usage(control).free < 2 * sum(row[0] for row in files.values() if row) + 1048576):
                raise OSError('Insufficient space or different storage devices.')
            run = control / str(uuid4())
            state = dict(active=active, identity=identity, run=run.name, files=files,
                         schemas=records[0], settings_hash=settings_hash, phase='copying')
            _save_journal(project, **state)
            _mkdir(run)
            _copy(current, run / 'backup', files)
        backup, parked, stage = run / 'backup', run / 'original', run / 'stage'
        _private_directory(run)
        _verify(backup, _identity(backup) if preparing else state['backup'], files, records)
        if preparing:
            _copy(current, stage, payload)
            state.update(backup=_identity(backup), stage=_identity(stage))
        candidate = _located(stage, target, state['stage'])
        _locked(stack, candidate, check_idle)
        _sync(candidate)
        if active != wanted or candidate == target:
            _verify(candidate, state['stage'], payload, records)
        _verify(current, identity, files, records)
        if preparing:
            with closing_fd(os.open(run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)) as directory:
                _publish(directory, 'manifest.json', dict(version=1, **state), None)
            state.update(phase='prepared')
            _save_journal(project, **state)

        def move(before, after):
            _check_defaults(project)
            _rename(before, after)
            _sync(before.parent)
            _sync(after.parent)

        if active == wanted:
            # Abort an interrupted switch before startup could accept any writes.
            if candidate == target:
                move(target, stage)
            if current == parked:
                move(parked, source)
            for parent in (source.parent, target.parent, run):
                _sync(parent)
            final, expected, manifest = source, identity, files
        else:
            if current == source:
                move(source, parked)
            _sync(source.parent)
            _sync(run)
            state.update(phase='parked')
            _save_journal(project, **state)
            _verify(parked, identity, files, records)
            if candidate == stage:
                move(stage, target)
            _sync(target.parent)
            _sync(run)
            state.update(phase='published')
            _save_journal(project, **state)
            final, expected, manifest = target, state['stage'], payload
        _check_defaults(project)
        if os.path.lexists(target if final == source else source):
            raise ValueError('Conflicting live stores.')
        _verify(final, expected, manifest, records)
        if read_runtime_preferences(_private_path(project, 'runtime')) != preferences:
            raise ValueError('Runtime preferences changed during relocation.')
        _save_journal(project, phase='committed', active=wanted, identity=expected, run=run.name)
        return wanted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('flatten', 'migrate', 'rollback'))
    args = parser.parse_args()
    try:
        from app.config import PROJECT_ROOT
        if args.action == 'flatten':
            migrate_default_storage(PROJECT_ROOT, check_idle=_require_idle)
            print('Migrated and verified the private companion store.')
            return
        active = relocate(PROJECT_ROOT, rollback=args.action == 'rollback')
    except Exception:
        parser.exit(1, 'Relocation refused or incomplete. Stop all clients, check paths and retry offline.\n')
    print('Verified active default:', active)


if __name__ == '__main__':
    main()
