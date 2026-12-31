"""Atomic experiment artifacts and process-owned locks; no training dependencies."""

from contextlib import contextmanager
import json
import hashlib
import os
from pathlib import Path
import uuid


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path, writer, replace=False):
    """Publish a fully written sibling file; replace=True is for rolling checkpoints."""
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        writer(temporary)
        if replace:
            os.replace(temporary, path)
        elif os.name == 'nt':
            # Windows rename fails if destination exists; it never overwrites it.
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
            temporary.unlink()
    finally:
        # This is only the unique sibling temp file created by this call.
        if temporary.exists():
            temporary.unlink()
    return path


def write_new_json(path, payload):
    path = Path(path)
    index, candidate = 2, path

    def write(temporary):
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())

    while True:
        try:
            return atomic_write(candidate, write)
        except FileExistsError:
            candidate = path.with_name(f'{path.stem}_{index:02d}{path.suffix}')
            index += 1


@contextmanager
def exclusive_lock(path):
    """OS releases ownership when this process exits, including a forced exit.

    Lock files persist as harmless placeholders. Never infer ownership from a
    leftover filename or remove a purported stale lock belonging to another PID.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if not path.stat().st_size:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Experiment is already running; ownership lock: {path}') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
