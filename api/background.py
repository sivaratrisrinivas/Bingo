"""Background writes for search responses.

The response is sent without waiting for the cache write or the search log.
HTTP entry points wait for those writes after the response has been sent, so
Vercel does not freeze the instance before the data is stored.
"""

from __future__ import annotations

import atexit
import contextvars
import logging
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager

log = logging.getLogger(__name__)

_lock = threading.Lock()
_executors: dict[str, ThreadPoolExecutor] = {}
_pending: set[Future] = set()
_request: contextvars.ContextVar[list[Future] | None] = contextvars.ContextVar("bingo_request_writes", default=None)


def _done(future: Future) -> None:
    with _lock:
        _pending.discard(future)


def submit(fn: Callable[[], None], *, tracing: bool = False) -> Future:

    def run() -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            log.warning("Background search write failed: %s", type(e).__name__)

    with _lock:
        # Slow tracing must not hold up database writes.
        name = "bingo-traces" if tracing else "bingo-writes"
        if name not in _executors:
            _executors[name] = ThreadPoolExecutor(max_workers=2 if tracing else 1, thread_name_prefix=name)
        future = _executors[name].submit(run)
        if not tracing:
            _pending.add(future)
        current = _request.get()
        if current is not None:
            current.append(future)
    future.add_done_callback(_done)
    return future


@contextmanager
def collect() -> Iterator[list[Future]]:
    futures: list[Future] = []
    token = _request.set(futures)
    try:
        yield futures
    finally:
        _request.reset(token)


def wait_for(futures: list[Future], timeout: float = 10.0) -> None:
    if futures:
        wait(list(futures), timeout=timeout)


def flush(timeout: float = 10.0) -> None:
    with _lock:
        futures = list(_pending)
    wait_for(futures, timeout)


atexit.register(flush)
