"""Process-level parallelism for the FORGE pipeline.

Alpha Discovery (per candidate) and Rule Discovery (per contract) evaluate
independent items, so both can be spread over worker processes with results
that are identical to the sequential run — every item's evaluation is a
deterministic function of the item and of read-only session data, and results
are always collected **in input order**.

Start method
------------
``fork`` on Linux: workers inherit the session data (KPI frame, candidates,
forward-return arrays) copy-on-write, with no serialisation.  ``spawn``
everywhere else (macOS, where ``fork`` is unsafe with system frameworks, and
Windows, where it does not exist): the session data is pickled **once per
worker** through the pool initializer, never once per task.

Native threads
--------------
numpy's BLAS (OpenBLAS / MKL) runs its own thread pool.  N workers each
spawning a full pool oversubscribe the cores — measured on 29k bars: M2 ran
0.6× *slower* with 2 workers until BLAS was pinned to one thread per worker,
then 1.9× faster (the sequential run gains nothing from BLAS threads on these
matrix shapes).  Workers therefore pin native pools to one thread: through
``threadpoolctl`` when installed, else by calling the BLAS library's own
``*_set_num_threads`` (under ``fork``), and through the ``*_NUM_THREADS``
environment variables read at import (under ``spawn``).

Inside a daemonic process (e.g. ``forge()`` called from a worker of the
caller's own ``multiprocessing.Pool``) child processes are not allowed, so
everything falls back to the sequential path.
"""
from __future__ import annotations

import contextlib
import ctypes
import multiprocessing as mp
import os
import sys
from typing import Any, Callable, Iterator, Optional, Sequence, Tuple

__all__ = ["resolve_n_jobs", "start_method", "can_fork_workers", "ordered_map"]


def resolve_n_jobs(n_jobs: Optional[int]) -> int:
    """Normalise ``n_jobs``: a positive count, or ``-1`` for every core.

    ``None`` means 1 (sequential).  ``0`` and negative values other than
    ``-1`` are rejected.
    """
    if n_jobs is None:
        return 1
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int):
        raise TypeError(f"n_jobs must be an int (or -1 for all cores), got {n_jobs!r}.")
    if n_jobs == -1:
        return max(os.cpu_count() or 1, 1)
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be >= 1 or -1 (all cores), got {n_jobs}.")
    return n_jobs


def start_method() -> str:
    """``"fork"`` on Linux, ``"spawn"`` on every other platform."""
    return "fork" if sys.platform.startswith("linux") else "spawn"


def can_fork_workers() -> bool:
    """Whether this process may start child processes (not a daemon)."""
    return not mp.current_process().daemon


def effective_workers(n_jobs: int, n_items: int, min_items_per_worker: int = 1) -> int:
    """Workers actually worth starting for ``n_items`` items (1 = sequential)."""
    if n_jobs <= 1 or not can_fork_workers():
        return 1
    return max(1, min(n_jobs, n_items // max(min_items_per_worker, 1)))


def ordered_map(
    fn: Callable[[Any], Any],
    items: Sequence[Any],
    n_workers: int,
    initializer: Optional[Callable[..., None]] = None,
    initargs: Tuple = (),
    chunksize: int = 1,
) -> Iterator[Any]:
    """``map(fn, items)`` over ``n_workers`` processes, results in input order.

    With ``n_workers <= 1`` the initializer runs in this process and the map
    is a plain generator — the same code path the workers execute, so the
    sequential and parallel results cannot diverge.  ``fn`` and
    ``initializer`` must be module-level functions (picklable under
    ``spawn``).
    """
    if n_workers <= 1:
        if initializer is not None:
            initializer(*initargs)
        return (fn(x) for x in items)
    return _pool_map(fn, items, n_workers, initializer, initargs, chunksize)


_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
_BLAS_SETTERS = ("openblas_set_num_threads", "openblas_set_num_threads64_",
                 "scipy_openblas_set_num_threads", "scipy_openblas_set_num_threads64_",
                 "MKL_Set_Num_Threads", "omp_set_num_threads")


def limit_native_threads(n: int = 1) -> None:
    """Pin the BLAS / OpenMP thread pools of *this* process to ``n`` threads."""
    try:
        from threadpoolctl import threadpool_limits  # optional

        threadpool_limits(n)
        return
    except Exception:
        pass
    try:
        with open("/proc/self/maps") as fh:
            libs = {
                line.split()[-1] for line in fh
                if "/" in line and any(k in line.lower() for k in ("blas", "mkl", "gomp", "omp"))
            }
    except OSError:  # not Linux: nothing loaded we can reach this way
        return
    for path in libs:  # set-order: irrelevant
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym in _BLAS_SETTERS:
            fn = getattr(lib, sym, None)
            if fn is not None:
                try:
                    fn(ctypes.c_int(n))
                except Exception:
                    pass


def _worker_bootstrap(initializer, initargs) -> None:
    limit_native_threads(1)
    if initializer is not None:
        initializer(*initargs)


@contextlib.contextmanager
def _single_thread_env():
    """Children started by ``spawn`` read these at numpy import."""
    old = {k: os.environ.get(k) for k in _THREAD_ENV}
    os.environ.update({k: "1" for k in _THREAD_ENV})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _pool_map(fn, items, n_workers, initializer, initargs, chunksize) -> Iterator[Any]:
    ctx = mp.get_context(start_method())
    with _single_thread_env():
        pool = ctx.Pool(n_workers, initializer=_worker_bootstrap,
                        initargs=(initializer, initargs))
    with pool:
        for result in pool.imap(fn, items, chunksize=max(int(chunksize), 1)):
            yield result
