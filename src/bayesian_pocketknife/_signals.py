"""Ctrl-C and SIGTERM: a run or study stops between two steps of a chain, and no signal is lost."""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from .errors import RunInterrupted

#: The signals that stop a run or study: Ctrl-C, and what batch systems send at a job's time limit (and scancel).
STOPPING = (signal.SIGINT, signal.SIGTERM)

#: The signals that :func:`raised` received, for :func:`check`.
_received: list[str] = []


def _raise(signum, frame) -> None:
    _received.append(signal.Signals(signum).name)
    raise RunInterrupted(f"{_received[-1]} received")


@contextmanager
def raised() -> Iterator[None]:
    """Around a run or study: SIGINT and SIGTERM raise RunInterrupted, so that it is marked and can be resumed.
    Around a whole command too, for the signals that come while it reads its inputs.

    During sampling they are :func:`deferred` instead.  Main thread only (else a no-op); an ignored signal stays
    ignored, and SIGINT keeps a handler of the calling program.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {}
    try:
        if not any(signal.getsignal(sig) is _raise for sig in STOPPING):  # else within another, which has set them
            _received.clear()
            if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
                previous[signal.SIGINT] = signal.signal(signal.SIGINT, _raise)
            if signal.getsignal(signal.SIGTERM) != signal.SIG_IGN:
                previous[signal.SIGTERM] = signal.signal(signal.SIGTERM, _raise)
        check()
        yield
        check()
    finally:
        _received.clear()
        for sig, former in previous.items():
            signal.signal(sig, former if former is not None else signal.SIG_DFL)


def check() -> None:
    """Raise RunInterrupted if a signal arrived and its exception got lost: Python drops an exception that a handler
    raises inside a weakref callback or a ``__del__``, and Matplotlib uses many of them."""
    if _received:
        raise RunInterrupted(f"{_received[0]} received")


class StopRequest:
    """Signal handler that asks the sampling loop to stop at the end of the current step.

    A second signal stops at once, except while a step is being written to the chain file: then
    it takes effect when the write is complete, so the file is never left half-updated.
    """

    def __init__(self) -> None:
        self.signal_name: str | None = None
        self.saving = False
        self.pending: str | None = None

    def __call__(self, signum, frame) -> None:
        name = signal.Signals(signum).name
        if self.signal_name is None:
            self.signal_name = name
        elif self.saving:
            self.pending = name
        else:
            raise RunInterrupted(f"{name} received twice: sampling stopped mid-step")


@contextmanager
def deferred(enabled: bool = True, default_action: bool = True) -> Iterator[StopRequest]:
    """While active, SIGINT and SIGTERM only set a stop request (main thread only; else a no-op).

    A signal the process ignores (e.g. SIGINT of a background job started from a script) stays ignored.  Without
    ``default_action``, one that would end the process at once (SIGTERM outside a run) still does.
    """
    stop = StopRequest()
    if not enabled or threading.current_thread() is not threading.main_thread():
        yield stop
        return
    kept = {signal.SIG_IGN} if default_action else {signal.SIG_IGN, signal.SIG_DFL}
    previous = {sig: signal.getsignal(sig) for sig in STOPPING}
    for sig, handler in previous.items():
        if handler not in kept:
            signal.signal(sig, stop)
    try:
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler if handler is not None else signal.SIG_DFL)
