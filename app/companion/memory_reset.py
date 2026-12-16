"""Destructive local-owner reset; caller must drain the runtime and retain its lease."""

import errno
import fcntl
import os
import shutil
import stat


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
        info = os.fstat(lock)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError('Unsafe memory lock.')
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
        try:
            os.fsync(directory)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
        if set(os.listdir(directory)) - _LOCKS:
            raise ValueError('Memory reset incomplete; unexpected entries remain.')
    finally:
        os.close(lock)
