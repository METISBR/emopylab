"""Thread-oversubscription control for multi-process campaigns.

Every worker of a benchmark campaign runs one optimization. If each of them also lets its linear-algebra runtime
(OpenBLAS, MKL, Accelerate, OpenMP, numexpr) start one thread per core, W workers on a C-core node ask for W x C
threads and spend their time context switching. The cure is to give every worker exactly one numerical thread.

The thread count of a BLAS runtime is read from the environment when the library is loaded, so the variables have
to be in place *before* the worker imports NumPy. Two pieces make that hold on every start method:

* :func:`single_threaded_workers` pins the variables in the parent for as long as the pool exists, so that children
  created with ``spawn`` or ``forkserver`` inherit them and load their BLAS single-threaded;
* :func:`worker_initializer` runs inside each worker and caps the runtimes that are configured at run time
  (PyTorch, Numba, and whatever ``threadpoolctl`` can reach when it is installed), which also covers ``fork``.
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
import threading
from typing import Any, Iterator

__all__ = [
    "BLAS_THREAD_ENV_VARS",
    "pin_blas_threads",
    "restore_environment",
    "single_threaded_workers",
    "worker_initializer",
    "warm_up_engine",
    "plan_worker_count",
]

#: Environment variables that bound the thread pools of the numerical runtimes used by the scientific Python stack.
BLAS_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def pin_blas_threads(n_threads: int = 1) -> dict[str, str | None]:
    """Set every variable of :data:`BLAS_THREAD_ENV_VARS` to ``n_threads``.

    Returns the previous values (``None`` for variables that were unset) so the caller can undo the change with
    :func:`restore_environment`.
    """
    value = str(max(1, int(n_threads)))
    previous: dict[str, str | None] = {}
    for name in BLAS_THREAD_ENV_VARS:
        previous[name] = os.environ.get(name)
        os.environ[name] = value
    return previous


def restore_environment(previous: dict[str, str | None]) -> None:
    """Undo :func:`pin_blas_threads`."""
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@contextlib.contextmanager
def single_threaded_workers(n_threads: int = 1) -> Iterator[None]:
    """Keep the BLAS variables pinned in this process while a worker pool is alive.

    Use it around the pool: ``with single_threaded_workers(), ProcessPoolExecutor(...) as pool: ...``.
    The parent's own, already loaded, numerical libraries are not affected; its environment is restored on exit.
    """
    previous = pin_blas_threads(n_threads)
    try:
        yield
    finally:
        restore_environment(previous)


def worker_initializer(n_threads: int = 1) -> None:
    """Initializer for campaign worker processes: one numerical thread per worker.

    Safe to call in any process; a runtime that is not installed, or not yet imported, is skipped.
    """
    n = max(1, int(n_threads))
    pin_blas_threads(n)

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.set_num_threads(n)
        except Exception:  # noqa: BLE001
            pass

    numba = sys.modules.get("numba")
    if numba is not None:
        try:
            numba.set_num_threads(min(n, int(numba.config.NUMBA_NUM_THREADS)))
        except Exception:  # noqa: BLE001
            pass

    try:  # optional dependency: reaches BLAS/OpenMP pools that were loaded before the variables were set (fork)
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=n)
    except Exception:  # noqa: BLE001
        pass


_WARM_LOCK = threading.Lock()


def warm_up_engine() -> None:
    """Load once what the first run of a process would load: tensor runtimes, compiled kernels and indicators.

    Call it before starting a clock. Otherwise the first run of every worker is charged for it: seconds, against
    tenths of a second for a short run. No random number is drawn, so results do not depend on this call.
    """
    with _WARM_LOCK:  # a second caller waits for the first one, then finds everything loaded
        _warm_up_once()


@functools.lru_cache(maxsize=1)
def _warm_up_once() -> None:
    import numpy as np

    F = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [1.0, 1.0]])
    steps = (_warm_kernels, _warm_torch, _warm_mlx, _warm_indicators)
    for step in steps:
        try:
            step(F)
        except Exception:  # noqa: BLE001  (optional runtime missing or broken: the run itself will tell)
            pass


def _warm_kernels(F: Any) -> None:
    import core.optimize  # noqa: F401
    from scipy.stats import qmc  # noqa: F401  (Latin hypercube and Sobol designs)
    from util.nds.non_dominated_sorting import NonDominatedSorting

    NonDominatedSorting().do(F)
    NonDominatedSorting().do(F, only_non_dominated_front=True)


def _warm_torch(F: Any) -> None:
    import torch

    torch.cdist(torch.as_tensor(F), torch.as_tensor(F))


def _warm_mlx(F: Any) -> None:
    import mlx.core as mx

    mx.eval(mx.array(F.astype("float32")).sum())


def _warm_indicators(F: Any) -> None:
    from metrics.evaluator import evaluate_front

    evaluate_front(F, pf_true=F)


def plan_worker_count(
    requested: int | None,
    n_tasks: int | None = None,
    *,
    cpu_count: int | None = None,
    reserve_fraction: float = 0.10,
) -> int:
    """Number of worker processes to start.

    ``requested`` is honoured up to the number of cores and tasks. When it is ``None`` or not positive, the policy of
    the Santos Dumont campaign is applied: use the node but keep ``reserve_fraction`` of its cores (at least one, when
    there is more than one core) for the operating system, file I/O and inter-process serialization. A 40-core node
    therefore gets 36 workers.
    """
    cores = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    if requested is not None and int(requested) > 0:
        workers = min(int(requested), cores)
    else:
        reserved = max(1, round(cores * float(reserve_fraction))) if cores > 1 else 0
        workers = max(1, cores - reserved)
    if n_tasks is not None:
        workers = min(workers, max(1, int(n_tasks)))
    return max(1, workers)
