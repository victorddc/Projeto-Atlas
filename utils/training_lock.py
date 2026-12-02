"""Cross-process exclusive lock for model/checkpoint writers."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import os
from pathlib import Path


@contextmanager
def training_lock():
    lock_path = Path(__file__).resolve().parents[1] / "models" / ".training.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Outro processo está treinando a rede. Aguarde a conclusão para preservar a memória.") from exc
        try:
            yield
        finally:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def exclusive_training(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with training_lock():
            return function(*args, **kwargs)
    return wrapped
