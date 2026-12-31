"""Spawn isolated GPU workers for preprocessing and decoding."""

import multiprocessing as mp
import os
from collections.abc import Callable, Sequence

SPAWN = mp.get_context("spawn")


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
        Number of physical GPUs available, starting at device zero.
    *args : object
        Remaining arguments to pass to each worker.
    """
    if not items:
        return
    if num_gpus < 1:
        raise RuntimeError("Processing requires a GPU.")

    count = min(num_gpus, len(items))
    size, extra = divmod(len(items), count)
    processes = []
    start = 0
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        for gpu in range(count):
            stop = start + size + (gpu < extra)
            process = SPAWN.Process(target=worker, args=(items[start:stop], *args))
            # Spawn reimports the caller, which can initialize CUDA before worker().
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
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

    for gpu, process in enumerate(processes):
        if process.exitcode:
            raise RuntimeError(f"GPU {gpu} worker exited with code {process.exitcode}.")
