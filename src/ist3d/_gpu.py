"""Isolate CUDA workers and respect device memory limits."""

import multiprocessing as mp
import os
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager


def run_gpu_workers(
    worker: Callable[..., None], items: Sequence, num_gpus: int, *args: object
) -> None:
    """Run one ordered batch per GPU, visible to its worker as CUDA device 0.

    Parameters
    ----------
    worker : callable
        Process target accepting a batch followed by the shared arguments.
    items : sequence
        Acquisition rounds, readouts or tiles to divide between devices.
    num_gpus : int
        Maximum number of GPUs to use in the parent's visible device order.
    *args : object
        Remaining arguments to pass to each worker.
    """
    if not items:
        return
    if num_gpus < 1:
        raise RuntimeError("Processing requires a GPU.")

    spawn = mp.get_context("spawn")
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    count = min(num_gpus, len(items))
    devices = (
        previous.split(",")[:count]
        if previous is not None
        else list(map(str, range(count)))
    )
    size, extra = divmod(len(items), len(devices))
    processes = []
    start = 0
    try:
        for index, device in enumerate(devices):
            stop = start + size + (index < extra)
            process = spawn.Process(target=worker, args=(items[start:stop], *args))
            # Spawn reimports the caller, which can initialize CUDA before worker().
            os.environ["CUDA_VISIBLE_DEVICES"] = device
            process.start()
            processes.append(process)
            start = stop
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous
        for process in processes:
            process.join()

    for gpu, process in zip(devices, processes, strict=True):
        if process.exitcode:
            raise RuntimeError(f"GPU {gpu} worker exited with code {process.exitcode}.")


@contextmanager
def _gpu_memory_budget(gpu_id: int) -> Generator[None]:
    """Limit CuPy to physical memory and restore any tighter caller limit.

    Parameters
    ----------
    gpu_id : int
        Local CUDA device index.
    """
    import cupy as cp

    with cp.cuda.Device(gpu_id):
        pool = cp.get_default_memory_pool()
        original_limit = pool.get_limit()
        free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
        budget = max(1, min(total_bytes, free_bytes + pool.total_bytes()))
        if original_limit:
            budget = min(budget, original_limit)
        pool.set_limit(size=budget)
        try:
            yield
        finally:
            pool.set_limit(size=original_limit)


def _available_gpu_bytes() -> int:
    """Return reusable and free bytes within the current CuPy device limit."""
    import cupy as cp

    free, _ = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    available = free + pool.free_bytes()
    if limit := pool.get_limit():
        return min(available, limit - pool.used_bytes())
    return available


def _is_gpu_memory_error(exc: BaseException) -> bool:
    """Identify CUDA allocation failures eligible for a smaller working set.

    Parameters
    ----------
    exc : BaseException
        Exception raised during GPU processing.
    """
    import cupy as cp

    return isinstance(exc, cp.cuda.memory.OutOfMemoryError) or any(
        code in str(exc).lower()
        for code in ("out of memory", "out_of_memory", "alloc_failed")
    )
