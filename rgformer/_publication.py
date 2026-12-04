"""Private file publication and directory ownership shared by result writers."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import uuid


class _PendingFile:
    """One owned temporary; commit is explicit and never rolled back."""

    def __init__(self, path, temporary, stream, logger):
        self.path = path
        self.temporary = temporary
        self.stream = stream
        self.logger = logger

    def finish(self):
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        self.stream = None

    def publish(self, *, replace_existing=False):
        if self.temporary is None or self.stream is not None:
            raise RuntimeError("publication requires a closed, staged file")
        temporary = self.temporary
        if replace_existing:
            os.replace(temporary, self.path)
        elif os.name == "nt":
            # Windows rename does not replace an existing destination.
            os.rename(temporary, self.path)
        else:
            # POSIX rename would clobber a late competitor.
            os.link(temporary, self.path)
            self.temporary = None
            try:
                temporary.unlink()
            except OSError as exc:
                self.logger.warning(
                    "published file but could not remove temporary file %s: %r",
                    temporary, exc)
            return
        self.temporary = None

    def discard(self):
        """Attempt both releases; preserve the original operation's error."""
        errors = []
        if self.stream is not None:
            try:
                self.stream.close()
            except OSError as exc:
                errors.append(exc)
            self.stream = None
        if self.temporary is not None:
            try:
                self.temporary.unlink(missing_ok=True)
            except OSError as exc:
                errors.append(exc)
            self.temporary = None
        return errors


@contextmanager
def staged_file(path, *, mode, prefix, logger, encoding=None, newline=None,
                permissions=0o666):
    """Own a unique private file until commit or context exit.

    No final name exists until finish() and publish() succeed. Abandoning
    a prepared file discards it. All operations stay on the same filesystem.
    """
    path = Path(path)
    if mode not in ("w", "wb"):
        raise ValueError("publication mode must be text or binary write")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    for _ in range(100):
        temporary = path.with_name(f"{prefix}{uuid.uuid4().hex}.tmp")
        try:
            fd = os.open(temporary, flags, permissions)
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(f"could not reserve a temporary file beside {path}")

    pending = _PendingFile(path, temporary, None, logger)
    try:
        if mode == "w":
            pending.stream = os.fdopen(fd, mode, encoding=encoding or "utf-8",
                                       newline=newline or "\n")
        else:
            pending.stream = os.fdopen(fd, mode)
        fd = None  # the stream now owns the descriptor
        yield pending
    except BaseException as exc:
        if fd is not None:
            try:
                os.close(fd)
            except OSError as error:
                exc.add_note(f"temporary descriptor close failed: {error!r}")
        for error in pending.discard():
            exc.add_note(f"temporary file cleanup failed: {error!r}")
        raise
    else:
        errors = pending.discard()
        if errors:
            for error in errors[1:]:
                errors[0].add_note(f"temporary file cleanup failed: {error!r}")
            raise errors[0]


@contextmanager
def directory_claim(output, marker_name, *, operation, logger, run_id=None):
    """Acquire before checking the namespace; never remove a foreign marker.

    Independent results release their reservation on exit. A successful
    training acquisition writes a permanent owner record, not a resume lease.
    """
    output = Path(output).resolve()
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(str(output))
    output.mkdir(parents=True, exist_ok=True)
    marker = output / marker_name
    try:
        stream = marker.open("x", encoding="utf-8", newline="\n")
    except FileExistsError as exc:
        raise FileExistsError(
            f"{operation} directory already reserved (active run or existing owner): {marker}"
        ) from exc
    try:
        with stream:
            if run_id is not None:
                json.dump({"run_id": run_id}, stream)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        yield output
    except BaseException as exc:
        try:
            marker.unlink()
        except OSError as error:
            exc.add_note(f"{operation} reservation cleanup failed: {error!r}")
        raise
    else:
        if run_id is None:
            try:
                marker.unlink()
            except OSError as error:
                logger.warning("%s completed but could not remove reservation %s: %r",
                               operation, marker, error)
