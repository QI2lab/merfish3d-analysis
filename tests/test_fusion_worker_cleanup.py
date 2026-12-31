"""Semaphore cleanup inside multiview-stitcher fusion workers."""

import os
import subprocess
import sys

import pytest


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX named semaphores")
def test_loky_worker_cleanup_race_exits_without_stale_tracker_warnings():
    """Release worker locks with and without a competing semaphore unlink."""
    # A subprocess lets us check stderr after the resource trackers exit too.
    # Removing a name before finalization reproduces Python 3.12's stale-entry
    # bug while the underlying lock remains usable by its current owner.
    script = """
import gc
import multiprocessing as mp
from joblib.externals.loky import get_reusable_executor
from ist3d.storage.mvs import fusion_batch_options

def work(remove_first):
    '''Release a named worker lock.

    Parameters
    ----------
    remove_first : bool
        Unlink the semaphore before Python finalizes the lock.
    '''
    from multiprocessing.synchronize import sem_unlink
    lock = mp.get_context("spawn").RLock()
    if remove_first:
        sem_unlink(lock._semlock.name)
    with lock:
        pass
    del lock
    gc.collect()
    print(f"released {remove_first}", flush=True)

if __name__ == "__main__":
    options = fusion_batch_options(2)
    options["batch_func"](work, [False, True], **options["batch_func_kwargs"])
    get_reusable_executor().shutdown(wait=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "released True" in result.stdout
    assert "released False" in result.stdout
    assert "resource_tracker:" not in result.stderr, result.stderr
    assert "Exception ignored" not in result.stderr, result.stderr
