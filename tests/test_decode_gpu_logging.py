"""GPU isolation at the spawned-worker boundary."""

import os
from pathlib import Path

import pytest

from ist3d.DataRegistration import _SPAWN_CONTEXT, _restrict_worker_to_assigned_gpu


def _record_worker_device(
    path: Path, gpu_id: int | None = None, probe_cuda: bool = False
) -> None:
    """Record the physical device exposed to a spawned worker.

    Parameters
    ----------
    path : Path
        Worker output file.
    gpu_id : int or None
        Physical registration GPU; None uses the decoder's inherited mask.
    probe_cuda : bool, default False
        Verify the isolated CUDA context and physical PCI address.
    """
    if gpu_id is not None:
        assert _restrict_worker_to_assigned_gpu(gpu_id) == 0
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    if probe_cuda:
        import cupy as cp
        import torch

        assert cp.cuda.runtime.getDeviceCount() == torch.cuda.device_count() == 1
        cp.cuda.Device(0).use()
        torch.cuda.set_device(0)
        assert cp.cuda.Device().id == torch.cuda.current_device() == 0
        assert int(cp.ones(1).sum()) == torch.ones(1, device="cuda:0").item() == 1
        visible += "\n" + cp.cuda.Device(0).pci_bus_id
    path.write_text(visible)


def _worker_devices(
    tmp_path: Path, worker: str, gpu_count: int, probe_cuda: bool = False
) -> list[str]:
    """Inspect actual spawned workers without changing the parent's environment.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for worker outputs.
    worker : str
        Registration or decoding isolation entry point.
    gpu_count : int
        Number of workers assigned distinct physical devices.
    probe_cuda : bool, default False
        Run a small CUDA operation and report the physical PCI address.
    """
    from ist3d.PixelDecoder import _join_gpu_workers, _start_gpu_worker_process

    initial_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    paths = [tmp_path / f"gpu{gpu}.txt" for gpu in range(gpu_count)]
    processes = []
    for gpu_id, path in enumerate(paths):
        if worker == "registration":
            process = _SPAWN_CONTEXT.Process(
                target=_record_worker_device, args=(path, gpu_id, probe_cuda)
            )
            process.start()
        else:
            process = _start_gpu_worker_process(
                target=_record_worker_device,
                args=(path, None, probe_cuda),
                physical_gpu_id=gpu_id,
            )
        processes.append(process)
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == initial_visible

    _join_gpu_workers(processes, "GPU isolation")
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == initial_visible
    return [path.read_text() for path in paths]


@pytest.mark.unit
@pytest.mark.parametrize("initial_visible", [None, "8,9"])
@pytest.mark.parametrize("worker", ["registration", "decode"])
def test_spawn_workers_receive_distinct_gpu_assignments(
    monkeypatch, tmp_path, initial_visible, worker
):
    """Expose distinct physical GPUs without changing the parent's mask.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Set and restore the parent's device mask.
    tmp_path : Path
        Temporary worker output directory.
    initial_visible : str or None
        Initial CUDA_VISIBLE_DEVICES value.
    worker : str
        Registration or decoding worker isolation.
    """
    if initial_visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", initial_visible)

    assert _worker_devices(tmp_path, worker, 2) == ["0", "1"]


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("worker", ["registration", "decode"])
def test_spawn_workers_use_distinct_physical_devices(cuda, tmp_path, gpu_count, worker):
    """Verify real CUDA isolation and physical device identity in each worker.

    Parameters
    ----------
    cuda : module
        CuPy with available CUDA devices.
    tmp_path : Path
        Temporary worker output directory.
    gpu_count : int
        Number of physical GPUs being exercised.
    worker : str
        Registration or decoding worker isolation.
    """
    expected = [
        f"{gpu}\n{cuda.cuda.Device(gpu).pci_bus_id}" for gpu in range(gpu_count)
    ]
    assert _worker_devices(tmp_path, worker, gpu_count, probe_cuda=True) == expected
