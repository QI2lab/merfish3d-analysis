"""Verify CUDA isolation before a spawned worker imports its target."""

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from ist3d._gpu import run_gpu_workers

# Capture this before the spawned process invokes its target.
_MASK_AT_IMPORT = os.environ.get("CUDA_VISIBLE_DEVICES")


@pytest.mark.unit
@pytest.mark.parametrize(
    "imports",
    [
        pytest.param(
            "from ist3d import istPreprocess\nassert 'cupy' not in sys.modules",
            id="preprocess",
        ),
        pytest.param("from ist3d import istDecode", id="decoder"),
        pytest.param(
            "import ist3d.cli.statphysbio_simulation.convert_to_datastore", id="convert"
        ),
    ],
)
def test_processing_import_preserves_application_multiprocessing_context(imports):
    """Keep the caller's start method and defer CUDA until worker assignment.

    Parameters
    ----------
    imports : str
        Processing imports to run in a fresh interpreter.
    """
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import multiprocessing as mp, sys\n"
            "mp.set_start_method('fork')\n"
            f"{imports}\n"
            "assert mp.get_start_method() == 'fork'",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _record_worker_device(paths: Sequence[Path], probe_cuda: bool = False) -> None:
    """Record the assigned GPU once for each item in a worker's batch.

    Parameters
    ----------
    paths : sequence of Path
        One output file per scheduled item.
    probe_cuda : bool, default False
        Run a CUDA operation and record the physical PCI address.
    """
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    assert visible == _MASK_AT_IMPORT
    if probe_cuda:
        import cupy as cp
        import torch

        assert cp.cuda.runtime.getDeviceCount() == torch.cuda.device_count() == 1
        assert cp.cuda.Device().id == torch.cuda.current_device() == 0
        assert int(cp.ones(1).sum()) == torch.ones(1, device="cuda:0").item() == 1
        visible += "\n" + cp.cuda.Device(0).pci_bus_id
    for path in paths:
        with path.open("x") as output:
            output.write(visible)


@pytest.mark.unit
@pytest.mark.parametrize(
    "initial_visible, expected",
    [
        (None, ["0", "0", "1", "2"]),
        ("5,2,7", ["5", "5", "2", "7"]),
        ("5,2", ["5", "5", "2", "2"]),
        pytest.param("5,2,7", ["5"], id="reference-round"),
        pytest.param("5,2", [], id="empty-batch"),
    ],
)
def test_workers_split_batches_and_restore_mask(
    monkeypatch, tmp_path, initial_visible, expected
):
    """Assign every item once within the parent's visible device order.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restore the original device mask after the test.
    tmp_path : Path
        Directory for the worker outputs.
    initial_visible : str or None
        Parent mask before spawning the workers.
    expected : list of str
        Physical device assigned to each item in input order.
    """
    if initial_visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", initial_visible)
    paths = [tmp_path / str(i) for i in range(len(expected))]
    run_gpu_workers(_record_worker_device, paths, 3)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == initial_visible
    assert [path.read_text() for path in paths] == expected


@pytest.mark.unit
def test_worker_failure_reaches_parent_after_other_workers_finish(
    tmp_path, monkeypatch
):
    """An output collision on one device must fail the whole stage.

    Parameters
    ----------
    tmp_path : Path
        Directory containing one existing worker output.
    monkeypatch : pytest.MonkeyPatch
        Select two worker devices independently of the host mask.
    """
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    paths = [tmp_path / "first", tmp_path / "second"]
    paths[0].touch()
    with pytest.raises(RuntimeError, match="GPU 0 worker"):
        run_gpu_workers(_record_worker_device, paths, 2)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert paths[1].read_text() == "1"


@pytest.mark.integration
@pytest.mark.gpu
def test_workers_use_distinct_physical_devices(cuda, tmp_path, gpu_count):
    """Verify real CUDA isolation and physical device identity in each worker.

    Parameters
    ----------
    cuda : module
        CuPy with available CUDA devices.
    tmp_path : Path
        Directory for the worker outputs.
    gpu_count : int
        Number of physical GPUs being exercised.
    """
    paths = [tmp_path / str(i) for i in range(gpu_count)]
    run_gpu_workers(_record_worker_device, paths, gpu_count, True)
    for gpu, path in enumerate(paths):
        assert path.read_text().splitlines()[1] == cuda.cuda.Device(gpu).pci_bus_id


@pytest.mark.unit
def test_nonempty_batch_requires_device(tmp_path):
    """Require at least one device before starting a processing batch.

    Parameters
    ----------
    tmp_path : Path
        Destination for the assigned device number.
    """
    with pytest.raises(RuntimeError, match="GPU"):
        run_gpu_workers(_record_worker_device, [tmp_path / "round"], 0)
