"""Work on the threads of a pool, also while the server ends."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

__all__ = ["submit"]


def submit(pool: ThreadPoolExecutor, work: Callable[..., Any], *args: Any) -> Future:
    """*work* on a thread of *pool*, or at once where that takes none.

    When the server ends, Python waits for the thread that analyses a video, but no pool accepts work any more.
    """
    try:
        return pool.submit(work, *args)
    except RuntimeError:
        done: Future = Future()
        try:
            done.set_result(work(*args))
        except Exception as exc:  # noqa: BLE001 - raised where the result is asked for, as from the thread
            done.set_exception(exc)
        return done
