"""Descriptor-relative private files shared by profile data and settings."""

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from ..inference.cancellation import CancellationToken

DIAGNOSTICS_FILE = 'l2-diagnostics.json'
LOCAL_PROFILE_ID = uuid5(NAMESPACE_URL, "https://akane.local/profiles/local-owner")


def _timestamp(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("Timestamps must include a timezone.")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _identifier(value: UUID) -> str:
    if not isinstance(value, UUID):
        raise ValueError("Profile, session, and turn identifiers must be UUID values.")
    return str(value)


def _stored_uuid(value) -> UUID:
    if not isinstance(value, str):
        raise ValueError("Stored identifiers must be strings.")
    result = UUID(value)
    if str(result) != value:
        raise ValueError("Stored identifiers must be canonical UUID strings.")
    return result


def _date(value) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Stored timestamps must be strings.")
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Stored timestamps must include a timezone.")
    return result


def _keys(value, names: set[str]) -> None:
    if not isinstance(value, dict) or set(value) != names:
        raise ValueError("Invalid or unsupported JSON storage fields.")


def _expected_revision(value: int | None, *, required=False) -> None:
    if required and value is None:
        raise ValueError("Memory mutations require an expected revision.")
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Expected revision must be a nonnegative integer.")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key.")
        result[key] = value
    return result


def _directory(parent: int, name: str, *, private: bool = True) -> int:
    try:
        os.mkdir(name, 0o700, dir_fd=parent)
        _sync_directory(parent)
    except FileExistsError:
        pass
    descriptor = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    if private and (os.fstat(descriptor).st_mode & 0o077):
        os.close(descriptor)
        raise ValueError("Storage directories must be private (0700).")
    return descriptor


def _root(path: Path) -> int:
    if ".." in path.parts:
        raise ValueError("Parent traversal is not allowed in the data directory.")
    path = path.absolute()
    if path == Path(path.anchor):
        raise ValueError("The data directory cannot be the filesystem root.")
    descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for index, part in enumerate(path.parts[1:]):
            child = _directory(descriptor, part, private=index == len(path.parts) - 2)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _regular(descriptor: int) -> None:
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
        raise ValueError("Storage files must be owned, regular files without hard links.")
    if info.st_mode & 0o077:
        raise ValueError("Storage files must be private (0600).")


def _read(directory: int, name: str, *, limit: int | None = None, raw=False):
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        _regular(descriptor)
        with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
            descriptor = -1
            if limit is None:
                if raw:
                    return stream.buffer.read()
                return json.load(stream, object_pairs_hook=_unique_object)
            # Runtime settings retain their existing character limit and decoder.
            content = stream.read(limit + 1)
            if len(content) > limit:
                raise ValueError('Runtime preferences file is too large.')
            return json.loads(content)
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _sync_directory(descriptor: int) -> None:
    try:
        os.fsync(descriptor)
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.ENOTSUP):
            raise


def _publish(directory: int, name: str, data: dict, cancellation: CancellationToken | None) -> None:
    temporary = f".{uuid4()}.tmp"
    descriptor = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            descriptor = -1
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if cancellation is not None:
            cancellation.raise_if_cancelled()
        # Reject replaced symlinks or non-regular destination files as well.
        try:
            current = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        except FileNotFoundError:
            pass
        else:
            try:
                _regular(current)
            finally:
                os.close(current)
        if cancellation is not None:
            cancellation.raise_if_cancelled()
        os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
        _sync_directory(directory)
        if cancellation is not None:
            cancellation.raise_if_cancelled()
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporary, dir_fd=directory)
        except FileNotFoundError:
            pass


@contextmanager
def _archive_directory(store, name, *, create=False):
    parent = store._profile_dir
    descriptor = (_directory(parent, name) if create else
                  os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent))
    try:
        if os.fstat(descriptor).st_mode & 0o077:
            raise ValueError('Archive directory must be private (0700).')
        yield descriptor
    finally:
        os.close(descriptor)


class ContinuityConflict(RuntimeError):
    """A write conflicts with an existing turn, session, or snapshot revision."""


class SessionNotFound(LookupError):
    """The session is unavailable to the selected profile."""


def _identity(path):
    info = path.lstat()
    return [info.st_dev, info.st_ino]


def _private_directory(path):
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError('Expected an owned private directory.')


def _lease(path, *, exclusive=True):
    """Return a nonblocking lease. The caller owns the descriptor."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        _regular(descriptor)
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        info = os.fstat(descriptor)
        if _identity(path) != [info.st_dev, info.st_ino]:
            raise ValueError('Storage lease changed.')
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _fence(project, *, exclusive=True):
    control = project / '.akane-storage'
    os.close(_root(control))
    _private_directory(control)
    return _lease(control / 'lock', exclusive=exclusive)


def _journal(project):
    control = project / '.akane-storage'
    if not os.path.lexists(control):
        return None
    _private_directory(control)
    with closing_fd(_root(control)) as directory:
        try:
            state = _read(directory, 'state.json')
        except FileNotFoundError:
            if any(not _temporary(name) for name in set(os.listdir(directory)) - {'lock'}):
                raise ValueError('Incomplete offline storage journal.')
            return None
    if (not isinstance(state, dict) or type(state.get('version')) is not int
            or state['version'] != 1 or state.get('active') not in ('app/memory', 'data')):
        raise ValueError('Unknown storage journal.')
    return state


@contextmanager
def closing_fd(descriptor):
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _save_journal(project, **state):
    with closing_fd(_root(project / '.akane-storage')) as directory:
        _publish(directory, 'state.json', dict(state, version=1), None)


def _within(path, parent):
    # Conservatively protect case-insensitive volumes, including absent leaves.
    return Path(str(path).casefold()).is_relative_to(str(parent).casefold())


def _check_path(path):
    if '..' in path.parts or path.absolute() != path.resolve():
        raise ValueError('Storage paths must be canonical and free of links.')


def _check_defaults(project):
    for name in ('app/memory', 'data', 'app/runtime', '.akane-storage', 'akane_next/data'):
        _check_path(project / name)
    if any(os.path.lexists(project / name) for name in (
            'app/memory/data', 'akane_next/data', 'app/.memory-migration')):
        raise ValueError('Resolve the former offline migration before starting Akane.')


def _temporary(name):
    if not (name.startswith('.') and name.endswith('.tmp')):
        return False
    _stored_uuid(name[1:-4])
    return True


def _active_root(project):
    """Read-only discovery. Repeat under the parent lease before opening a store."""
    _check_defaults(project)
    state = _journal(project)
    old, new = project / 'app/memory', project / 'data'
    present = [path for path in (old, new) if os.path.lexists(path)]
    if state is not None:
        path = project / state['active']
        if (state.get('phase') != 'committed' or present != [path]
                or state.get('identity') != _identity(path)):
            raise ValueError('Interrupted or conflicting storage relocation. Resolve offline.')
    elif not present:
        return new
    elif present == [old]:
        path = old
    else:
        raise ValueError('Occupied or unverified storage destination. Resolve offline.')
    _private_directory(path)
    names = set(os.listdir(path))
    allowed = {'profile.json', 'memories.json', DIAGNOSTICS_FILE, 'sessions', 'findings', 'summaries', '.server.lock', '.lock'}
    if any(not _temporary(name) for name in names - allowed) or not {'profile.json', 'sessions'} <= names:
        raise ValueError('Incomplete or mixed single-profile store.')
    for name in names & {'sessions', 'findings', 'summaries'}:
        _private_directory(path / name)
    for name in names - {'sessions', 'findings', 'summaries'}:
        with closing_fd(os.open(path / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)) as descriptor:
            _regular(descriptor)
    return path


_LOCKS = frozenset({'.lock', '.server.lock'})


def purge_closed_memory(directory: int, server_lease: int) -> None:
    """Purge a drained flat store without following symlinks or unlinking locks.

    Both descriptors are borrowed. The server lease must remain exclusively
    held by the caller (including across the original store's close()).
    """
    if not shutil.rmtree.avoids_symlink_attacks:
        raise ValueError('Safe directory removal is unavailable on this platform.')
    expected = os.stat('.server.lock', dir_fd=directory, follow_symlinks=False)
    actual = os.fstat(server_lease)
    if (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino):
        raise ValueError('The memory server lease no longer matches its directory.')
    if not stat.S_ISREG(actual.st_mode) or actual.st_nlink != 1 or actual.st_uid != os.getuid():
        raise ValueError('Unsafe server lease.')
    # The duplicated, already-held open file description retains its flock.
    fcntl.flock(server_lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock = os.open('.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK,
                   0o600, dir_fd=directory)
    try:
        _regular(lock)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another process is using memory. Stop it before resetting.') from error
        names = set(os.listdir(directory))
        if names.intersection({'data', 'profiles'}):
            raise ValueError('Legacy or multi-profile storage cannot be reset here.')
        for name in sorted(names - _LOCKS):
            entry = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if stat.S_ISDIR(entry.st_mode):
                shutil.rmtree(name, dir_fd=directory)
            else:
                os.unlink(name, dir_fd=directory)
        _sync_directory(directory)
        if set(os.listdir(directory)) - _LOCKS:
            raise ValueError('Memory reset incomplete; unexpected entries remain.')
    finally:
        os.close(lock)
