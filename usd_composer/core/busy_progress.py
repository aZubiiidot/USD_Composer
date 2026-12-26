"""
Lightweight GUI-agnostic busy-progress notification bridge for long-running core/renderer operations.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Callable, Optional

_LOCK = threading.Lock()
_BEGIN_FN: Optional[Callable[[str, int], None]] = None
_UPDATE_FN: Optional[Callable[[int, Optional[str], Optional[int]], None]] = None
_END_FN: Optional[Callable[[], None]] = None


def register_busy_handler(
    begin_fn: Optional[Callable[[str, int], None]],
    update_fn: Optional[Callable[[int, Optional[str], Optional[int]], None]],
    end_fn: Optional[Callable[[], None]],
) -> None:
    """Registers UI status progress callbacks (typically owned by ComposerMainWindow)."""
    global _BEGIN_FN, _UPDATE_FN, _END_FN
    with _LOCK:
        _BEGIN_FN = begin_fn
        _UPDATE_FN = update_fn
        _END_FN = end_fn


def unregister_busy_handler() -> None:
    """Clears active UI progress callbacks."""
    register_busy_handler(None, None, None)


def begin_busy(label: str = "Working...", maximum: int = 0) -> None:
    with _LOCK:
        fn = _BEGIN_FN
    if fn is not None:
        fn(label, maximum)


def update_busy(value: int = 0, label: Optional[str] = None, maximum: Optional[int] = None) -> None:
    with _LOCK:
        fn = _UPDATE_FN
    if fn is not None:
        fn(value, label, maximum)


def end_busy() -> None:
    with _LOCK:
        fn = _END_FN
    if fn is not None:
        fn()


@contextmanager
def busy_scope(label: str = "Working...", maximum: int = 0):
    """Guarantees begin_busy() / end_busy() pairing even if an exception occurs."""
    begin_busy(label=label, maximum=maximum)
    try:
        yield
    finally:
        end_busy()
