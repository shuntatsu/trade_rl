"""Append-only filesystem mechanics for controlled experiment Studies."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, cast

from trade_rl.artifacts.atomic_write import (
    _temporary_name_suffix,
    atomic_rename_directory,
)
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.verified_file import (
    _open_directory_descriptor_nofollow,
    _trusted_process_directory_fd,
    open_regular_binary,
)
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    InvalidExperimentStateError,
    PublishedArtifactCleanupError,
)

_LOCK_NAME = ".mutation.lock"


def _require_no_study_parent_traversal(path: Path) -> None:
    """Reject lexical dot-dot before it can erase a symlink ancestor."""

    if ".." in path.parts:
        raise ArtifactIntegrityError("Study path must not contain parent traversal")


def _lock_file(handle: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        locking = getattr(msvcrt, "locking")
        lock_mode = getattr(msvcrt, "LK_LOCK")
        locking(handle.fileno(), lock_mode, 1)
        return

    import fcntl

    flock = getattr(fcntl, "flock")
    lock_ex = getattr(fcntl, "LOCK_EX")
    flock(handle.fileno(), lock_ex)


def _unlock_file(handle: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        locking = getattr(msvcrt, "locking")
        unlock_mode = getattr(msvcrt, "LK_UNLCK")
        locking(handle.fileno(), unlock_mode, 1)
        return

    import fcntl

    flock = getattr(fcntl, "flock")
    lock_un = getattr(fcntl, "LOCK_UN")
    flock(handle.fileno(), lock_un)


def _open_mutation_lock(root: Path) -> BinaryIO:
    """Open the Study lock without following symlinks on supported POSIX hosts."""

    _require_no_study_parent_traversal(Path(root))
    source = Path(os.path.abspath(root))
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
    if os.name == "posix":
        # A hostile FIFO must not block the open before fstat rejects its type.
        flags |= getattr(os, "O_NONBLOCK", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory_flag = getattr(os, "O_DIRECTORY", 0)
    descriptor = -1
    try:
        if (
            os.name == "posix"
            and nofollow
            and directory_flag
            and os.open in os.supports_dir_fd
        ):
            parent_fd = _open_directory_descriptor_nofollow(source)
            try:
                descriptor = os.open(
                    _LOCK_NAME, flags | nofollow, 0o666, dir_fd=parent_fd
                )
            finally:
                os.close(parent_fd)
        else:
            # Non-POSIX fallback checks static links; it cannot close the
            # concurrent replacement race without descriptor-relative opens.
            for directory in (source, *source.parents):
                if directory.is_symlink() or directory.is_junction():
                    raise ArtifactIntegrityError(
                        "Study mutation lock parent must not be a symlink or junction"
                    )
            lock_path = source / _LOCK_NAME
            if lock_path.is_symlink() or lock_path.is_junction() or lock_path.is_dir():
                raise ArtifactIntegrityError(
                    "Study mutation lock must be a regular file"
                )
            descriptor = os.open(lock_path, flags | nofollow, 0o666)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ArtifactIntegrityError("Study mutation lock must be a regular file")
        handle = os.fdopen(descriptor, "a+b")
        descriptor = -1
        return handle
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR):
            raise ArtifactIntegrityError(
                "Study mutation lock must be a regular file "
                "in non-symlinked directories"
            ) from error
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _assert_pinned_publication_parent(path: Path, descriptor: int) -> None:
    """Reject a changed parent pathname even while its old inode is open."""

    # Reopen through the shared no-follow chain: a trusted in-scope
    # /proc/self/fd/N capability is valid even though its name is a symlink.
    # Ordinary, untrusted symlink ancestors still fail closed.
    try:
        current_fd = _open_directory_descriptor_nofollow(path)
        try:
            current = os.fstat(current_fd)
        finally:
            os.close(current_fd)
    except OSError as error:
        raise ArtifactIntegrityError("Study publication parent changed") from error
    pinned = os.fstat(descriptor)
    current_identity = (current.st_dev, current.st_ino)
    pinned_identity = (pinned.st_dev, pinned.st_ino)
    if not stat.S_ISDIR(current.st_mode) or current_identity != pinned_identity:
        raise ArtifactIntegrityError("Study publication parent changed")


@contextmanager
def _pinned_publication_parent(
    parent: Path,
) -> Iterator[tuple[Path, Callable[[], None]]]:
    """Anchor publication paths to descriptor-verified POSIX directories."""

    _require_no_study_parent_traversal(parent)
    if os.name != "posix":
        # Portable static checks cannot prevent a concurrent replacement.
        def check_portable() -> None:
            if parent.is_symlink() or parent.is_junction() or not parent.is_dir():
                raise ArtifactIntegrityError(
                    "Study publication parent must be a regular directory"
                )

        check_portable()
        yield parent, check_portable
        return

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    if not (nofollow and directory and os.open in os.supports_dir_fd):
        raise ArtifactIntegrityError(
            "Study publication requires descriptor-relative no-follow support"
        )

    source = Path(os.path.abspath(parent))
    descriptor = -1
    try:
        # Only setup failures may be classified as a bad publication parent.
        # An OSError raised by the caller's publication body must propagate.
        try:
            descriptor = _open_directory_descriptor_nofollow(source)
            pinned: Path | None = None
            for prefix in ("/proc/self/fd", "/dev/fd"):
                candidate = Path(prefix) / str(descriptor)
                if candidate.is_dir():
                    pinned = candidate
                    break
            if pinned is None:
                raise ArtifactIntegrityError(
                    "Study publication requires a usable directory-fd path"
                )

            def check_parent() -> None:
                _assert_pinned_publication_parent(source, descriptor)

            check_parent()
        except OSError as error:
            if error.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR):
                raise ArtifactIntegrityError(
                    "Study publication parent must be a non-symlinked directory"
                ) from error
            raise

        with _trusted_process_directory_fd(descriptor):
            yield pinned, check_parent
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _mkdir_study_root_nofollow(root: Path) -> None:
    """Create a Study root without following any symlinked ancestor.

    Open the nearest existing directory with the shared no-follow capability
    helper, then create each missing child relative to its held descriptor.
    """

    source = Path(os.path.abspath(root))
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    if (
        os.name != "posix"
        or not nofollow
        or not directory
        or os.open not in os.supports_dir_fd
        or os.mkdir not in os.supports_dir_fd
    ):
        # Non-POSIX fallback checks static symlinks and junctions. It cannot
        # claim atomic protection against concurrent replacements.
        for ancestor in (source, *source.parents):
            if ancestor.is_symlink() or ancestor.is_junction():
                raise ArtifactIntegrityError("Study root has a linked ancestor")
        source.mkdir(parents=True, exist_ok=True)
        return

    missing: list[str] = []
    ancestor = source
    while not ancestor.exists() and not ancestor.is_symlink():
        missing.append(ancestor.name)
        ancestor = ancestor.parent

    descriptor = -1
    try:
        descriptor = _open_directory_descriptor_nofollow(ancestor)
        flags = getattr(os, "O_PATH", os.O_RDONLY) | directory | nofollow
        for name in reversed(missing):
            try:
                os.mkdir(name, dir_fd=descriptor)
            except FileExistsError:
                # A competing creator is acceptable only if it made a real
                # directory; O_NOFOLLOW on the next open enforces that.
                pass
            child = os.open(name, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        # The root may itself be an internally registered process-FD alias
        # for a builder stage. A lexical lstat would see the alias symlink;
        # the shared opener authenticates the exact FD and its directory inode.
        current_fd = _open_directory_descriptor_nofollow(source)
        try:
            current = os.fstat(current_fd)
        finally:
            os.close(current_fd)
        opened = os.fstat(descriptor)
        current_identity = (current.st_dev, current.st_ino)
        opened_identity = (opened.st_dev, opened.st_ino)
        if not stat.S_ISDIR(current.st_mode) or current_identity != opened_identity:
            raise ArtifactIntegrityError("Study root changed during creation")
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.ENOENT):
            raise ArtifactIntegrityError(
                "Study root must have non-symlinked directory ancestors"
            ) from error
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _cleanup_owned_staging_directory(path: Path, descriptor: int) -> None:
    """Remove children through the opened stage, never an unverified basename."""

    if os.name == "posix":
        # If no stage inode was pinned, or FD-safe traversal is unsupported,
        # leave the stage for manual inspection rather than deleting a swap.
        if descriptor < 0 or not shutil.rmtree.avoids_symlink_attacks:
            return
        try:
            _assert_pinned_publication_parent(path, descriptor)
        except ArtifactIntegrityError:
            return
        # Only recurse through the verified descriptor. rmtree's fd-safe
        # variant refuses symlink substitutions in descendant directories.
        # The pin is O_PATH on Linux; duplicate it as a readable directory
        # through "." without ever resolving the replaceable stage basename.
        readable = os.open(
            ".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor
        )
        try:
            for name in os.listdir(readable):
                try:
                    entry = os.stat(name, dir_fd=readable, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISDIR(entry.st_mode):
                    shutil.rmtree(name, dir_fd=readable)
                else:
                    os.unlink(name, dir_fd=readable)
        finally:
            os.close(readable)
        try:
            _assert_pinned_publication_parent(path, descriptor)
        except ArtifactIntegrityError:
            return
        # A concurrent replacement containing data cannot be rmdir'd.
        os.rmdir(path)
        return

    # Portable fallback has no atomic protection against hostile swaps.
    if path.exists() or path.is_symlink():
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def _unlink_owned_staging_file(path: Path, identity: tuple[int, int] | None) -> bool:
    """Delete a staging filename only if it is still the regular inode we opened.

    POSIX unlink remains name-based: this check protects observed substitutions,
    but a noncooperating writer may still race between lstat and unlink.
    """

    if identity is None:
        return False
    try:
        current = path.lstat()
    except FileNotFoundError:
        return True
    if (
        not stat.S_ISREG(current.st_mode)
        or (
            current.st_dev,
            current.st_ino,
        )
        != identity
    ):
        return False
    path.unlink(missing_ok=True)
    return True


class _StudyStorageSyncError(OSError):
    """An operational sync failure, not a malformed staging inventory."""


def _sync_study_descriptor(descriptor: int) -> None:
    try:
        os.fsync(descriptor)
    except OSError as error:
        raise _StudyStorageSyncError(*error.args) from error


def _snapshot_pinned_staging_contents(
    descriptor: int, *, sync_before_return: bool = False
) -> tuple[tuple[str, str, int, str], ...]:
    """Inventory a held directory, rejecting links and unstable file reads.

    Comparing builder-complete and post-rename snapshots catches additions and
    in-place mutations during commit. It does *not* make a same-UID untrusted
    writer unable to modify the directory after the writer lock is released.
    """

    entries: list[tuple[str, str, int, str]] = []
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)

    def walk(directory_fd: int, prefix: str, depth: int) -> None:
        if depth > 256:
            raise ArtifactIntegrityError("Study staging nesting exceeds safe limit")
        with os.scandir(directory_fd) as scanner:
            for entry in scanner:
                if len(entries) >= 100_000:
                    raise ArtifactIntegrityError(
                        "Study staging inventory exceeds safe entry limit"
                    )
                visit(directory_fd, prefix, depth, entry.name)
        # Flush child file data and directory entries before their parent.
        if sync_before_return:
            _sync_study_descriptor(directory_fd)

    def visit(directory_fd: int, prefix: str, depth: int, name: str) -> None:
        if name in (".", ".."):
            raise ArtifactIntegrityError("Study staging has an invalid entry")
        relative = f"{prefix}/{name}" if prefix else name
        before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISDIR(before.st_mode):
            child = os.open(name, directory_flags, dir_fd=directory_fd)
            try:
                opened = os.fstat(child)
                if (opened.st_dev, opened.st_ino) != (
                    before.st_dev,
                    before.st_ino,
                ):
                    raise ArtifactIntegrityError(
                        "Study staging directory changed during inventory"
                    )
                entries.append((relative, "directory", 0, ""))
                walk(child, relative, depth + 1)
                after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                if (after.st_dev, after.st_ino) != (
                    opened.st_dev,
                    opened.st_ino,
                ):
                    raise ArtifactIntegrityError(
                        "Study staging directory changed during inventory"
                    )
            finally:
                os.close(child)
        elif stat.S_ISREG(before.st_mode):
            child = os.open(name, file_flags, dir_fd=directory_fd)
            try:
                opened = os.fstat(child)
                if not stat.S_ISREG(opened.st_mode) or (
                    opened.st_dev,
                    opened.st_ino,
                ) != (before.st_dev, before.st_ino):
                    raise ArtifactIntegrityError(
                        "Study staging file changed during inventory"
                    )
                # An external hardlink can mutate the published bytes without
                # ever touching the Study pathname; require an unaliased inode.
                if opened.st_nlink != 1:
                    raise ArtifactIntegrityError(
                        "Study staging file has an unsafe hardlink count"
                    )
                digest = hashlib.sha256()
                with os.fdopen(os.dup(child), "rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                if sync_before_return:
                    _sync_study_descriptor(child)
                finished = os.fstat(child)
                current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                if (
                    opened.st_dev,
                    opened.st_ino,
                    opened.st_size,
                    opened.st_mtime_ns,
                    opened.st_ctime_ns,
                    opened.st_nlink,
                ) != (
                    finished.st_dev,
                    finished.st_ino,
                    finished.st_size,
                    finished.st_mtime_ns,
                    finished.st_ctime_ns,
                    finished.st_nlink,
                ) or (finished.st_dev, finished.st_ino, finished.st_nlink) != (
                    current.st_dev,
                    current.st_ino,
                    current.st_nlink,
                ):
                    raise ArtifactIntegrityError(
                        "Study staging file changed during inventory"
                    )
                entries.append((relative, "file", finished.st_size, digest.hexdigest()))
            finally:
                os.close(child)
        else:
            raise ArtifactIntegrityError(
                "Study staging must contain only regular files and directories"
            )

    try:
        directory_fd = os.open(".", directory_flags, dir_fd=descriptor)
        try:
            walk(directory_fd, "", 0)
        finally:
            os.close(directory_fd)
    except (ArtifactIntegrityError, _StudyStorageSyncError):
        raise
    except (OSError, ValueError) as error:
        raise ArtifactIntegrityError(
            "Study staging contents changed or cannot be verified"
        ) from error
    return tuple(sorted(entries))


class StudyStore:
    """Own append-only publication, safe paths, and the Study mutation lock."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        _require_no_study_parent_traversal(self.root)
        _mkdir_study_root_nofollow(self.root)
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._pending_directories: set[Path] = set()

    def _relative_path(self, relative: str | Path) -> Path:
        value = Path(relative)
        if value.is_absolute():
            raise ValueError("Study path must be relative")
        if not value.parts or value == Path("."):
            raise ValueError("Study path must be a non-empty relative path")
        if ".." in value.parts:
            raise ValueError("Study path must not contain parent traversal")
        if value.parts[0] == _LOCK_NAME:
            raise ValueError("Study path is reserved for the mutation lock")
        return value

    def _checked_target(self, relative: str | Path) -> Path:
        _require_no_study_parent_traversal(self.root)
        value = self._relative_path(relative)
        current = self.root
        for part in value.parts[:-1]:
            current = current / part
            if current.is_symlink():
                raise ArtifactIntegrityError("Study path parent must not be a symlink")
            if current.exists() and not current.is_dir():
                raise ArtifactIntegrityError(
                    "Study path parent must be a regular directory"
                )
        return self.root / value

    def _mkdir_checked_parents(self, target: Path) -> None:
        """Create missing parents without redirecting mkdir after a path swap."""

        relative_parent = target.parent.relative_to(self.root)
        if not relative_parent.parts:
            return

        nofollow = getattr(os, "O_NOFOLLOW", 0)
        directory_flag = getattr(os, "O_DIRECTORY", 0)
        if (
            os.name == "posix"
            and nofollow
            and directory_flag
            and os.open in os.supports_dir_fd
            and os.mkdir in os.supports_dir_fd
        ):
            descriptor = -1
            flags = getattr(os, "O_PATH", os.O_RDONLY) | directory_flag | nofollow
            try:
                # Hold the original Study directory and every intermediate
                # parent across mkdir. A lexical path swap cannot move these
                # writes outside the opened directory hierarchy.
                descriptor = _open_directory_descriptor_nofollow(self.root)
                for name in relative_parent.parts:
                    try:
                        os.mkdir(name, dir_fd=descriptor)
                    except FileExistsError:
                        # Accept only an existing real directory: the next
                        # O_NOFOLLOW open rejects symlinks and ordinary files.
                        pass
                    child = os.open(name, flags, dir_fd=descriptor)
                    os.close(descriptor)
                    descriptor = child
                _assert_pinned_publication_parent(target.parent, descriptor)
            except OSError as error:
                if error.errno in (
                    errno.ELOOP,
                    errno.ENOTDIR,
                    errno.EISDIR,
                    errno.ENOENT,
                ):
                    raise ArtifactIntegrityError(
                        "Study path parent must be a non-symlinked directory"
                    ) from error
                raise
            finally:
                if descriptor >= 0:
                    os.close(descriptor)
            return

        # Portable fallback is a static check only. It does not claim
        # atomic resistance to a concurrent parent directory replacement.
        current = self.root
        for part in relative_parent.parts:
            current = current / part
            if current.is_symlink() or current.is_junction():
                raise ArtifactIntegrityError("Study path parent must not be a symlink")
            if current.exists():
                if not current.is_dir():
                    raise ArtifactIntegrityError(
                        "Study path parent must be a regular directory"
                    )
                continue
            current.mkdir()

    @contextmanager
    def mutation_lock(self) -> Iterator[None]:
        """Serialize Study mutation across processes and support same-store nesting."""

        with self._thread_lock:
            _require_no_study_parent_traversal(self.root)
            if self._lock_depth > 0:
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                return

            if self.root.is_symlink() or not self.root.is_dir():
                # A nested Study can use a thread-scoped /proc/self/fd/N
                # directory alias. Authenticate its registered inode rather
                # than rejecting the symlink spelling. Ordinary symlinks and
                # unregistered aliases still fail closed; the lock opener
                # independently checks the directory chain again.
                if os.name != "posix":
                    raise ArtifactIntegrityError(
                        "Study root must be a regular directory"
                    )
                try:
                    root_fd = _open_directory_descriptor_nofollow(self.root)
                except OSError as error:
                    raise ArtifactIntegrityError(
                        "Study root must be a regular directory"
                    ) from error
                else:
                    os.close(root_fd)
            lock_path = self.root / _LOCK_NAME
            if lock_path.is_symlink():
                raise ArtifactIntegrityError(
                    "Study mutation lock must not be a symlink"
                )
            with _open_mutation_lock(self.root) as handle:
                _lock_file(handle)
                self._lock_depth = 1
                try:
                    yield
                finally:
                    self._lock_depth = 0
                    _unlock_file(handle)

    def publish_json_once(self, relative: str | Path, value: object) -> Path:
        """Atomically publish canonical JSON without replacing existing evidence."""

        target = self._checked_target(relative)
        self._mkdir_checked_parents(target)
        with _pinned_publication_parent(target.parent) as (parent, check_parent):
            pinned_target = parent / target.name
            check_parent()
            if pinned_target.exists() or pinned_target.is_symlink():
                raise InvalidExperimentStateError(
                    f"Study artifact already exists: {relative}"
                )

            staging = parent / f".{target.name}.staging-{_temporary_name_suffix()}"
            stage_identity: tuple[int, int] | None = None
            published = False
            try:
                with staging.open("xb") as handle:
                    opened = os.fstat(handle.fileno())
                    stage_identity = (opened.st_dev, opened.st_ino)
                    handle.write(canonical_json_bytes(value))
                    handle.flush()
                    os.fsync(handle.fileno())
                    check_parent()
                    if pinned_target.exists() or pinned_target.is_symlink():
                        raise InvalidExperimentStateError(
                            f"Study artifact already exists: {relative}"
                        )
                    # The source basename can be replaced after fsync. On Linux,
                    # link from the still-open file descriptor, not that name.
                    # A src_dir_fd requests linkat(AT_SYMLINK_FOLLOW), so the
                    # process FD alias resolves to the validated source inode.
                    try:
                        if os.name == "posix" and sys.platform == "linux":
                            source_alias = Path(f"/proc/self/fd/{handle.fileno()}")
                            if not source_alias.is_file():
                                raise ArtifactIntegrityError(
                                    "Study staging file descriptor unavailable"
                                )
                            parent_fd = _open_directory_descriptor_nofollow(parent)
                            try:
                                os.link(
                                    source_alias,
                                    pinned_target,
                                    src_dir_fd=parent_fd,
                                    follow_symlinks=True,
                                )
                                # Once linkat succeeds the artifact is committed,
                                # even if the parent FD subsequently fails to close.
                                published = True
                            finally:
                                os.close(parent_fd)
                        else:
                            # Other platforms retain hard-link exclusivity but
                            # cannot prove source-inode binding under name swaps.
                            os.link(staging, pinned_target)
                            published = True
                    except FileExistsError as error:
                        raise InvalidExperimentStateError(
                            f"Study artifact already exists: {relative}"
                        ) from error
            except BaseException as error:
                try:
                    # Only remove the exact stage inode we opened; a substituted
                    # basename (or a failed exclusive open) is not ours.
                    _unlink_owned_staging_file(staging, stage_identity)
                except OSError:
                    # Preserve the primary publication failure; staging may remain.
                    pass
                if published:
                    raise PublishedArtifactCleanupError(
                        "Study artifact was published, but finalizing the staging "
                        f"file failed: {relative}; do not retry publication"
                    ) from error
                raise

            # The canonical target is already committed. A replaced staging
            # basename belongs to another writer and must not be unlinked.
            try:
                if not _unlink_owned_staging_file(staging, stage_identity):
                    raise PublishedArtifactCleanupError(
                        "Study artifact was published, but staging cleanup failed "
                        f"(source name replaced): {relative}; do not retry publication"
                    )
            except OSError as error:
                raise PublishedArtifactCleanupError(
                    f"Study artifact was published, but staging cleanup failed: {relative}; "
                    "do not retry publication"
                ) from error
            try:
                check_parent()
            except ArtifactIntegrityError as error:
                raise PublishedArtifactCleanupError(
                    f"Study artifact may have been published into a detached parent: {relative}; do not retry"
                ) from error
        return target

    @contextmanager
    def _publication_read_lock(self) -> Iterator[None]:
        """Coordinate Study JSON readers with directory commit verification.

        A nonblocking shared lock rejects same-thread reads through a second
        Store instance rather than deadlocking against the publisher.
        """

        with self._thread_lock:
            if self._lock_depth > 0:
                yield
                return
            with _open_mutation_lock(self.root) as handle:
                if os.name == "posix":
                    import fcntl

                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise ArtifactIntegrityError(
                            "Study directory publication is in progress"
                        ) from error
                else:
                    _lock_file(handle)
                try:
                    yield
                finally:
                    _unlock_file(handle)

    def read_json(self, relative: str | Path) -> dict[str, object]:
        """Read only committed JSON through the Study publication gate."""

        with self._publication_read_lock():
            checked = self._relative_path(relative)
            if any(
                pending == checked or pending in checked.parents
                for pending in self._pending_directories
            ):
                raise ArtifactIntegrityError(
                    "Study directory publication is not committed"
                )
            return self._read_json_locked(checked)

    def _read_json_locked(self, relative: Path) -> dict[str, object]:
        target = self._checked_target(relative)
        # A link-free open is not enough: a competing writer can replace one
        # ordinary file inode with another after the initial is_file check.
        # Pin the prechecked inode and compare both the opened descriptor and
        # final pathname before JSON decoding.
        try:
            inspected = os.stat(target, follow_symlinks=False)
        except OSError as error:
            raise ArtifactIntegrityError(
                "Study artifact must be a regular file"
            ) from error
        if (
            not stat.S_ISREG(inspected.st_mode)
            or target.is_symlink()
            or not target.is_file()
        ):
            raise ArtifactIntegrityError("Study artifact must be a regular file")
        inspected_identity = (
            inspected.st_dev,
            inspected.st_ino,
            inspected.st_size,
            inspected.st_mtime_ns,
            inspected.st_ctime_ns,
        )
        try:
            with open_regular_binary(target, field="Study artifact") as handle:
                opened = os.fstat(handle.fileno())
                if (
                    opened.st_dev,
                    opened.st_ino,
                    opened.st_size,
                    opened.st_mtime_ns,
                    opened.st_ctime_ns,
                ) != inspected_identity:
                    raise ArtifactIntegrityError("Study artifact changed during read")
                # Read one extra byte to detect growth without buffering an
                # unbounded concurrent append. The inspected size is not a
                # global artifact size limit.
                encoded = handle.read(inspected.st_size + 1)
                if len(encoded) != inspected.st_size:
                    raise ArtifactIntegrityError("Study artifact changed during read")
                finished = os.fstat(handle.fileno())
                try:
                    visible = os.stat(target, follow_symlinks=False)
                except OSError as error:
                    raise ArtifactIntegrityError(
                        "Study artifact changed during read"
                    ) from error
                for current in (finished, visible):
                    if (
                        not stat.S_ISREG(current.st_mode)
                        or (
                            current.st_dev,
                            current.st_ino,
                            current.st_size,
                            current.st_mtime_ns,
                            current.st_ctime_ns,
                        )
                        != inspected_identity
                    ):
                        raise ArtifactIntegrityError(
                            "Study artifact changed during read"
                        )
        except ArtifactIntegrityError:
            # ArtifactIntegrityError also inherits ValueError. Do not remap a
            # precise identity-race failure to a misleading file-type error.
            raise
        except ValueError as error:
            raise ArtifactIntegrityError(
                "Study artifact must be a regular file"
            ) from error
        except OSError as error:
            raise ArtifactIntegrityError("Study artifact JSON is malformed") from error
        try:
            raw = strict_json_loads(encoded.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ArtifactIntegrityError("Study artifact JSON is malformed") from error
        except ValueError as error:
            raise ArtifactIntegrityError(f"Study artifact JSON: {error}") from error
        if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
            raise ArtifactIntegrityError("Study artifact must contain a JSON object")
        return cast(dict[str, object], raw)

    def publish_directory_once(
        self,
        relative: str | Path,
        builder: Callable[[Path], None],
        *,
        sync_before_return: bool = False,
    ) -> Path:
        """Build and publish under the Study-wide mutation lock.

        Opt-in Linux absolute-root direct-child publication syncs the staged files and
        directories before rename and the held Study root after verification.
        The caller must establish a durable, stable root/ancestor chain
        beforehand. Successful fsync calls do not prove physical power-loss
        durability. A post-rename sync failure is non-retryable.
        """
        if type(sync_before_return) is not bool:
            raise ValueError("sync_before_return must be boolean")
        checked = self._relative_path(relative)
        if sync_before_return and sys.platform != "linux":
            raise ValueError("synced directory publication requires Linux")
        if sync_before_return and (
            not self.root.is_absolute() or len(checked.parts) != 1
        ):
            raise ValueError(
                "synced directory publication requires an absolute root and direct child"
            )
        if sync_before_return and any(
            path.is_symlink() for path in (self.root, *self.root.parents)
        ):
            # An internally trusted stage FD is a valid builder capability,
            # not a durable external publication root.
            raise ValueError(
                "synced directory publication requires a stable unlinked root"
            )
        with self.mutation_lock():
            if any(
                checked == pending
                or checked in pending.parents
                or pending in checked.parents
                for pending in self._pending_directories
            ):
                raise InvalidExperimentStateError(
                    "Study directory publication already in progress"
                )
            self._pending_directories.add(checked)
            try:
                return self._publish_directory_once_locked(
                    checked, builder, sync_before_return=sync_before_return
                )
            finally:
                self._pending_directories.discard(checked)

    def _publish_directory_once_locked(
        self,
        relative: Path,
        builder: Callable[[Path], None],
        *,
        sync_before_return: bool = False,
    ) -> Path:
        """The exclusive writer lock spans builder, rename and inode check."""

        target = self._checked_target(relative)
        self._mkdir_checked_parents(target)
        with _pinned_publication_parent(target.parent) as (parent, check_parent):
            with _pinned_publication_parent(self.root) as (pinned_root, check_root):
                pinned_target = parent / target.name
                check_parent()
                check_root()
                if pinned_target.exists() or pinned_target.is_symlink():
                    raise InvalidExperimentStateError(
                        f"Study artifact already exists: {relative}"
                    )

                # Stage in the Study root to isolate builder writes from
                # substitution of a nested final-target parent directory.
                name = f".{target.name}.staging-{_temporary_name_suffix()}"
                pinned_staging = pinned_root / name
                check_parent()
                check_root()
                pinned_staging.mkdir()
                staging_descriptor = -1
                # A replacement leaf first observed after mkdir is not ours
                # to delete. Portable cleanup retains its prior best effort.
                staging_cleanup_allowed = os.name != "posix"
                try:
                    check_root()
                    if os.name == "posix":
                        # The pinned root alone cannot protect the staging
                        # leaf name. Hold its inode across the builder callback.
                        staging_descriptor = _open_directory_descriptor_nofollow(
                            pinned_staging
                        )
                        # mkdir does not return an inode FD. If another writer
                        # installed a pre-populated directory in the gap before
                        # the first open, refuse it *without deleting its data*.
                        # This is a necessary admission check, not a proof that
                        # an otherwise empty substituted inode is ours.
                        readable = os.open(
                            ".",
                            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=staging_descriptor,
                        )
                        try:
                            # Examine only the first entry: a hostile stage may
                            # contain millions of files and listdir would
                            # allocate all their names before we can refuse.
                            with os.scandir(readable) as entries:
                                if next(entries, None) is not None:
                                    raise ArtifactIntegrityError(
                                        "Study staging contains files before builder"
                                    )
                        finally:
                            os.close(readable)
                        staging_cleanup_allowed = True
                        stage_alias: Path | None = None
                        for prefix in ("/proc/self/fd", "/dev/fd"):
                            candidate = Path(prefix) / str(staging_descriptor)
                            if candidate.is_dir():
                                stage_alias = candidate
                                break
                        if stage_alias is None:
                            raise ArtifactIntegrityError(
                                "Study staging requires a usable directory-fd path"
                            )
                        with _trusted_process_directory_fd(staging_descriptor):
                            builder(stage_alias)
                        # Refuse to publish a replaced staging directory name.
                        _assert_pinned_publication_parent(
                            pinned_staging, staging_descriptor
                        )
                        completed_inventory = _snapshot_pinned_staging_contents(
                            staging_descriptor, sync_before_return=sync_before_return
                        )
                    else:
                        # Portable static checks cannot prevent leaf swaps.
                        builder(pinned_staging)
                    check_root()
                    check_parent()
                    if pinned_target.exists() or pinned_target.is_symlink():
                        raise InvalidExperimentStateError(
                            f"Study artifact already exists: {relative}"
                        )
                    # Exclusive rename protects the destination name, but
                    # a non-cooperating writer could replace its source leaf
                    # after the pre-rename inode check. Verify the moved inode
                    # and retain any mismatch outside the trusted final path.
                    atomic_rename_directory(pinned_staging, pinned_target)
                    if staging_descriptor >= 0:
                        try:
                            _assert_pinned_publication_parent(
                                pinned_target, staging_descriptor
                            )
                            if (
                                _snapshot_pinned_staging_contents(staging_descriptor)
                                != completed_inventory
                            ):
                                raise ArtifactIntegrityError(
                                    "Study staging contents changed during publication"
                                )
                        except ArtifactIntegrityError as error:
                            rejected = parent / (
                                f".{target.name}.rejected-{_temporary_name_suffix()}"
                            )
                            try:
                                atomic_rename_directory(pinned_target, rejected)
                            except (OSError, ValueError) as rollback_error:
                                raise PublishedArtifactCleanupError(
                                    "Unverified Study directory may be published; "
                                    "manual recovery required, do not retry"
                                ) from rollback_error
                            raise ArtifactIntegrityError(
                                "Study staging inode or contents changed during publication; "
                                "unverified directory retained outside the final path"
                            ) from error
                except BaseException:
                    # Preserve the causal publication or builder error, and
                    # never delete a pre-pin substitute that was not admitted.
                    if staging_cleanup_allowed:
                        try:
                            _cleanup_owned_staging_directory(
                                pinned_staging, staging_descriptor
                            )
                        except OSError:
                            pass
                    raise
                else:
                    # If publication succeeded, a cleanup error is explicitly
                    # non-retryable because the evidence may already be live.
                    try:
                        _cleanup_owned_staging_directory(
                            pinned_staging, staging_descriptor
                        )
                    except OSError as error:
                        raise PublishedArtifactCleanupError(
                            f"Study directory was published, but staging cleanup "
                            f"failed: {relative}; do not retry publication"
                        ) from error
                finally:
                    if staging_descriptor >= 0:
                        os.close(staging_descriptor)
                try:
                    check_parent()
                    check_root()
                    if sync_before_return:
                        root_fd = _open_directory_descriptor_nofollow(pinned_root)
                        try:
                            sync_fd = os.open(
                                ".",
                                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=root_fd,
                            )
                            try:
                                _sync_study_descriptor(sync_fd)
                            finally:
                                os.close(sync_fd)
                        finally:
                            os.close(root_fd)
                        check_parent()
                        check_root()
                except ArtifactIntegrityError as error:
                    raise PublishedArtifactCleanupError(
                        f"Study directory may have been published into a "
                        f"detached parent: {relative}; do not retry publication"
                    ) from error
                except OSError as error:
                    raise PublishedArtifactCleanupError(
                        f"Study directory may be published but parent sync failed: "
                        f"{relative}; do not retry publication"
                    ) from error
        return target


__all__ = ["StudyStore"]
