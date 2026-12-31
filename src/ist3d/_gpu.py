"""Spawn isolated GPU workers for preprocessing and decoding."""

import multiprocessing as mp
import os
from collections.abc import Callable, Sequence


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
