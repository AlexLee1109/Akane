"""Descriptor-relative private files shared by profile data and settings."""

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import stat
from uuid import UUID, uuid4

from ..conversation.cancellation import CancellationToken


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


def _expected_revision(value: int | None) -> None:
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


def _read(directory: int, name: str, *, limit: int | None = None):
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        _regular(descriptor)
        with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
            descriptor = -1
            if limit is None:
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
