"""Offline relocation of the former single-profile companion store."""

from contextlib import ExitStack
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import stat
import subprocess
from uuid import uuid5

from app.ai.memory.files import (
    LOCAL_PROFILE_ID as _PROFILE_ID, _check_path, _fence, _journal, _read, _regular, _root,
    _sync_directory, closing_fd,
)
from app.config import PROJECT_ROOT, _private_path, _PREFERENCE_FILE, read_runtime_preferences


def _inventory(root):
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
        original = _inventory(profile)
        preference = read_runtime_preferences(source)
        preference_info = _inventory(source).get(Path(_PREFERENCE_FILE)) if settings.exists() else None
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
                if (_inventory(runtime).get(Path(_PREFERENCE_FILE)) != preference_info
                        or read_runtime_preferences(runtime) != preference):
                    raise ValueError('Relocated settings do not match the former settings.')
            if _inventory(target) != {aliases.get(path, path): info for path, info in original.items()}:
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


if __name__ == '__main__':
    migrate_default_storage(PROJECT_ROOT, check_idle=_require_idle)
    print('Migrated and verified the private companion store.')
