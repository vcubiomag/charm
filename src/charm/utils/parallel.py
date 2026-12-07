import multiprocessing as mp
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor


class WorkerProcess:
    """A spawned process for a stage of the pipeline, which returns all of its memory to the system by exiting.

    It starts right away, so that it imports its modules while the caller does other work. Leaving the context doesn't
    wait for it to exit, which took seconds when the system had paged out the code its shutdown runs.
    """

    def __init__(self, preload: Callable, initializer: Callable | None = None, initargs: tuple = ()):
        self._executor = ProcessPoolExecutor(
            max_workers=1, mp_context=mp.get_context("spawn"), initializer=initializer, initargs=initargs
        )
        self._executor.submit(preload)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._executor.shutdown(wait=False, cancel_futures=True)

    def submit(self, fn: Callable, *args) -> Future:
        """Start fn(*args) after the calls before it, and return its future."""
        return self._executor.submit(fn, *args)

    def run(self, fn: Callable, *args):
        """The result of fn(*args), raising its exception if any."""
        return self.submit(fn, *args).result()


class BackgroundTasks:
    """Calls of `fn` on each tuple of arguments in `iterable`, running in a pool of
    spawned processes while the caller does other work."""

    def __init__(
        self, n_workers: int, fn: Callable, iterable, initializer: Callable | None = None, initargs: tuple = ()
    ):
        self._executor = ProcessPoolExecutor(
            max_workers=n_workers, mp_context=mp.get_context("spawn"), initializer=initializer, initargs=initargs
        )
        self._futures = [self._executor.submit(fn, *args) for args in iterable]
        # Lets the workers exit, and release their memory, once the tasks are done rather than when they are waited for
        self._executor.shutdown(wait=False)

    def wait(self) -> list:
        """The results in order, raising the first exception of a task if any."""
        try:
            return [future.result() for future in self._futures]
        finally:
            self.cancel()

    def cancel(self) -> None:
        """Drop the tasks not started yet, without waiting for the others."""
        for future in self._futures:
            future.cancel()
