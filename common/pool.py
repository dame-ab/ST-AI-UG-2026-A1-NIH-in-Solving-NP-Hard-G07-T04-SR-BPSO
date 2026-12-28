"""Run independent tasks on worker processes so that one bad task never costs the others."""
from __future__ import annotations

import sys
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

WINDOWS_MAX_WORKERS = 61                       # limit of ProcessPoolExecutor on Windows
KILLED = "the worker process was killed, also when the task ran alone (out of memory?)"


@dataclass
class Outcome:
    """What did not work: (task name, reason) pairs, and why and where the session was stopped."""

    failures: list[tuple[str, str]] = field(default_factory=list)
    stopped: str | None = None
    not_started: int = 0


def run_all(fn: Callable, tasks: list[tuple], jobs: int, name: Callable[[tuple], str],
            stop: Callable[[], str | None] = lambda: None) -> Outcome:
    """Call ``fn(*task)`` for every task, print each result line and return what failed.

    ``stop`` is asked before every task is started; a text from it ends the scheduling, and the running
    tasks are finished. With ``jobs`` = 1 the tasks run in this process.

    A killed worker breaks the whole pool, and it is not known which task was at fault. The pool is
    then rebuilt and the interrupted tasks are run again one at a time; a task that kills its worker
    when it runs alone is a failure.
    """
    result = Outcome()

    def report(task, call) -> None:
        try:
            print(call(), flush=True)
        except BrokenProcessPool:
            raise
        except Exception as exc:               # keep the session going; the caller reports the failures
            fail(task, repr(exc))

    def fail(task, reason: str) -> None:
        result.failures.append((name(task), reason))
        print(f"FAILED {name(task)}: {reason}", file=sys.stderr, flush=True)

    waiting = deque(tasks)
    if jobs == 1:
        while waiting and not (reason := stop()):
            task = waiting.popleft()
            report(task, lambda: fn(*task))
        result.stopped = reason if waiting else None
        result.not_started = len(waiting)
        return result

    workers = min(jobs, WINDOWS_MAX_WORKERS) if sys.platform == "win32" else jobs
    suspects: deque = deque()                  # interrupted by a killed worker; run alone
    running: dict = {}                         # future -> (task, runs alone)
    pool = None

    def interrupted(task, alone: bool) -> None:
        fail(task, KILLED) if alone else suspects.append(task)

    try:
        while True:
            while (suspects or waiting) and len(running) < (1 if suspects else workers) and not result.stopped:
                result.stopped = stop()
                if result.stopped:
                    break
                alone = bool(suspects)
                task = (suspects or waiting).popleft()
                pool = pool or ProcessPoolExecutor(max_workers=workers)
                try:
                    running[pool.submit(fn, *task)] = (task, alone)
                except BrokenProcessPool:      # a worker died between two tasks
                    pool.shutdown()
                    pool = None
                    interrupted(task, alone)
                    break
            if not running:
                if result.stopped or not (suspects or waiting):
                    break
                continue
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            broken = False
            for fut in done:
                task, alone = running.pop(fut)
                try:
                    report(task, fut.result)
                except BrokenProcessPool:
                    broken = True
                    interrupted(task, alone)
            if broken and pool is not None:
                pool.shutdown()                # the other running futures now fail in the same way
                pool = None
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)      # Ctrl+C: nothing new is started
    result.not_started = len(suspects) + len(waiting)
    return result
