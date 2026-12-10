"""The inference gate: one call of the model at a time, a short waiting line,
and a refusal when the line is full or the wait is too long.

A call runs in the one thread that the gate owns, so the event loop stays
free while the model works. Only that thread frees the slot, when the call
returns: a request that is cancelled while its call runs keeps the slot
until the call ends, so two calls never run together.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


class QueueFull(Exception):
    """The slot is busy and the waiting line is full."""


class QueueTimeout(Exception):
    """The request waited for the slot longer than the queue timeout."""


@dataclass(frozen=True)
class GateResult(Generic[T]):
    value: T
    queued_s: float
    """The time from the arrival at the gate to the start of the call."""
    call_s: float
    """The time of the call in the thread of the gate."""


class InferenceGate:
    def __init__(
        self,
        max_queue: int,
        queue_timeout_s: float,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self._slot = asyncio.Semaphore(1)
        self._max_queue = max_queue
        self._timeout = queue_timeout_s
        self._clock = clock
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self.waiting = 0
        """The number of requests that wait for the slot."""

    @property
    def busy(self) -> bool:
        """True while a call holds the slot."""
        return self._slot.locked()

    async def run(self, call: Callable[[], T]) -> GateResult[T]:
        """Runs `call` in the thread of the gate when the slot is free.

        Raises `QueueFull` at once when the slot is busy and `max_queue`
        requests already wait, and `QueueTimeout` when the wait is longer
        than the queue timeout. An error of `call` passes on to the caller.
        """
        if self._slot.locked() and self.waiting >= self._max_queue:
            raise QueueFull
        arrived = self._clock()
        self.waiting += 1
        try:
            async with asyncio.timeout(self._timeout):
                await self._slot.acquire()
        except TimeoutError:
            raise QueueTimeout from None
        finally:
            self.waiting -= 1
        queued_s = self._clock() - arrived
        loop = asyncio.get_running_loop()

        def work() -> tuple[T, float]:
            try:
                start = self._clock()
                value = call()
                return value, self._clock() - start
            finally:
                self._free_slot_from_the_thread(loop)

        try:
            future = loop.run_in_executor(self._thread, work)
        except BaseException:
            self._slot.release()  # The thread did not start.
            raise
        # The error of a call whose request was cancelled is read here, so
        # asyncio does not log its text.
        future.add_done_callback(lambda f: f.cancelled() or f.exception())
        value, call_s = await asyncio.shield(future)
        return GateResult(value=value, queued_s=queued_s, call_s=call_s)

    def _free_slot_from_the_thread(self, loop: asyncio.AbstractEventLoop) -> None:
        try:
            loop.call_soon_threadsafe(self._slot.release)
        except RuntimeError:
            pass  # The loop is closed: no request waits for the slot.

    def close(self) -> None:
        """Stops the thread of the gate after the call that runs, if any."""
        self._thread.shutdown(wait=True, cancel_futures=True)


def largest_max_queue_that_fits(inference_s: float, queue_timeout_s: float) -> int:
    """The largest line whose last request waits no longer than the queue
    timeout, when each call takes `inference_s`."""
    fits = math.floor(queue_timeout_s / inference_s)
    while fits > 0 and fits * inference_s > queue_timeout_s:
        fits -= 1
    return fits


def queue_timeout_warning(
    inference_s: float, max_queue: int, queue_timeout_s: float
) -> str | None:
    """A warning when a full line cannot fit the queue timeout, else None.

    The last request of a full line waits for the call in the slot and for
    the `max_queue - 1` requests before it: up to `max_queue x inference_s`.
    """
    longest_wait_s = max_queue * inference_s
    if inference_s <= 0 or longest_wait_s <= queue_timeout_s:
        return None
    fits = largest_max_queue_that_fits(inference_s, queue_timeout_s)
    return (
        f"a full line of {max_queue} requests waits up to {longest_wait_s:.2f} s "
        f"({max_queue} x {inference_s:.3f} s), more than the queue timeout of "
        f"{queue_timeout_s:g} s: the last requests of a full line get 503. "
        f"The largest max_queue that fits is {fits}"
    )
