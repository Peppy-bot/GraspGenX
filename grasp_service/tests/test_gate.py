"""The inference gate: one call at a time, the waiting line, the timeout and
the cancel cases.

A blocked call stays blocked until the test frees it, so no result depends
on the speed of the host. The timeouts of `until` and `entered` only stop a
test that hangs.
"""

import asyncio
import gc
import threading
import time

import pytest

from grasp_service.gate import (
    InferenceGate,
    QueueFull,
    QueueTimeout,
    queue_timeout_warning,
)

pytestmark = pytest.mark.anyio

HANG_S = 10.0


class Blocking:
    """A call that blocks in the thread of the gate until the test frees it."""

    def __init__(self, value=None, error=None, inside=None):
        self.value, self.error, self.inside = value, error, inside
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self):
        if self.inside is not None:
            self.inside.enter()
        self.entered.set()
        self.release.wait()
        if self.inside is not None:
            self.inside.leave()
        if self.error is not None:
            raise self.error
        return self.value


class Inside:
    """Counts the calls that are inside at the same time."""

    def __init__(self):
        self._lock = threading.Lock()
        self.now = self.most = 0
        self.order = []

    def enter(self):
        with self._lock:
            self.now += 1
            self.most = max(self.most, self.now)

    def leave(self):
        with self._lock:
            self.now -= 1


async def until(condition):
    deadline = time.monotonic() + HANG_S
    while not condition():
        assert time.monotonic() < deadline, "the condition never came true"
        await asyncio.sleep(0.001)


async def entered(call: Blocking):
    assert await asyncio.to_thread(call.entered.wait, HANG_S)


@pytest.fixture
def make():
    """Builds gates and blocking calls, and at the end frees each call and
    stops each gate."""
    gates, calls = [], []

    class Make:
        def gate(self, max_queue=4, queue_timeout_s=HANG_S, **kwargs):
            gates.append(InferenceGate(max_queue, queue_timeout_s, **kwargs))
            return gates[-1]

        def call(self, **kwargs):
            calls.append(Blocking(**kwargs))
            return calls[-1]

    yield Make()
    for call in calls:
        call.release.set()
    for gate in gates:
        gate.close()


async def test_a_free_slot_admits_a_call_with_no_wait(make):
    gate = make.gate(max_queue=0)  # no line: only a free slot admits
    result = await gate.run(lambda: "done")
    assert result.value == "done"
    assert not gate.busy and gate.waiting == 0


async def test_at_most_one_call_runs_at_a_time(make):
    gate = make.gate(max_queue=2)
    inside = Inside()
    calls = [make.call(value=i, inside=inside) for i in range(3)]
    tasks = [asyncio.create_task(gate.run(calls[0]))]
    await entered(calls[0])
    tasks += [asyncio.create_task(gate.run(call)) for call in calls[1:]]
    await until(lambda: gate.waiting == 2)
    assert not calls[1].entered.is_set() and not calls[2].entered.is_set()
    calls[0].release.set()
    await entered(calls[1])
    assert not calls[2].entered.is_set()
    calls[1].release.set()
    calls[2].release.set()
    results = await asyncio.gather(*tasks)
    assert [r.value for r in results] == [0, 1, 2]
    assert inside.most == 1


async def test_a_request_after_a_full_line_is_refused_at_once(make):
    gate = make.gate(max_queue=1)
    first, second = make.call(value=1), make.call(value=2)
    running = asyncio.create_task(gate.run(first))
    await entered(first)
    waiting = asyncio.create_task(gate.run(second))
    await until(lambda: gate.waiting == 1)
    with pytest.raises(QueueFull):
        await gate.run(lambda: "never")
    assert gate.waiting == 1
    first.release.set()
    second.release.set()
    assert [r.value for r in await asyncio.gather(running, waiting)] == [1, 2]


async def test_a_wait_longer_than_the_timeout_is_refused(make):
    gate = make.gate(queue_timeout_s=0.01)
    holder = make.call(value=1)
    running = asyncio.create_task(gate.run(holder))
    await entered(holder)
    with pytest.raises(QueueTimeout):
        await gate.run(lambda: "never")
    assert gate.waiting == 0 and gate.busy
    holder.release.set()
    assert (await running).value == 1


async def test_a_cancelled_request_keeps_the_slot_until_its_call_returns(make):
    gate = make.gate()
    first, second = make.call(value=1), make.call(value=2)
    cancelled = asyncio.create_task(gate.run(first))
    await entered(first)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    assert gate.busy
    waiting = asyncio.create_task(gate.run(second))
    await until(lambda: gate.waiting == 1)
    assert not second.entered.is_set()
    first.release.set()
    await entered(second)
    second.release.set()
    assert (await waiting).value == 2
    assert not gate.busy


async def test_a_cancelled_waiter_leaves_the_line_and_loses_no_slot(make):
    gate = make.gate(max_queue=1)
    holder = make.call(value=1)
    running = asyncio.create_task(gate.run(holder))
    await entered(holder)
    waiter = asyncio.create_task(gate.run(lambda: "never"))
    await until(lambda: gate.waiting == 1)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert gate.waiting == 0
    holder.release.set()
    await running
    assert (await gate.run(lambda: "next")).value == "next"
    assert not gate.busy


async def test_a_call_that_raises_frees_the_slot_and_passes_its_error_on(make):
    gate = make.gate()

    def fails():
        raise ValueError("the model failed")

    with pytest.raises(ValueError, match="the model failed"):
        await gate.run(fails)
    assert not gate.busy
    assert (await gate.run(lambda: "next")).value == "next"


async def test_an_error_of_a_call_whose_request_was_cancelled_is_not_logged(
    make, caplog
):
    gate = make.gate()
    call = make.call(error=RuntimeError("TEXT-OF-THE-ERROR"))
    task = asyncio.create_task(gate.run(call))
    await entered(call)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    call.release.set()
    await until(lambda: not gate.busy)
    del task
    gc.collect()
    await asyncio.sleep(0)
    assert "TEXT-OF-THE-ERROR" not in caplog.text
    assert "never retrieved" not in caplog.text


async def test_a_thread_that_cannot_start_frees_the_slot(make):
    gate = make.gate()
    gate.close()
    with pytest.raises(RuntimeError):
        await gate.run(lambda: "never")
    assert not gate.busy and gate.waiting == 0


async def test_the_wait_time_and_the_call_time_are_reported(make):
    # Arrival, start of the call (after the wait), and the two ends of the
    # call in the thread.
    times = iter([10.0, 10.5, 20.0, 20.25])
    gate = make.gate(clock=lambda: next(times))
    result = await gate.run(lambda: "done")
    assert (result.queued_s, result.call_s) == (0.5, 0.25)


def test_a_full_line_that_waits_longer_than_the_queue_timeout_gives_a_warning():
    warning = queue_timeout_warning(inference_s=3.0, max_queue=4, queue_timeout_s=10)
    assert warning is not None
    assert "waits up to 12.00 s (4 x 3.000 s)" in warning
    assert "queue timeout of 10 s" in warning


@pytest.mark.parametrize(
    "inference_s, max_queue", [(0.27, 4), (2.5, 4), (0.0, 4), (30.0, 0)]
)
def test_a_full_line_that_fits_the_queue_timeout_gives_no_warning(
    inference_s, max_queue
):
    assert queue_timeout_warning(inference_s, max_queue, queue_timeout_s=10) is None


@pytest.mark.parametrize(
    "inference_s, fits",
    [(3.0, 3), (2.6, 3), (0.11, 90), (11.0, 0)],
)
def test_the_warning_names_the_largest_max_queue_that_fits(inference_s, fits):
    warning = queue_timeout_warning(inference_s, max_queue=100, queue_timeout_s=10)
    assert warning.endswith(f"The largest max_queue that fits is {fits}")
