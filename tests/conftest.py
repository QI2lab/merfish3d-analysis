import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register dataset and optional integration-matrix command-line options.

    Parameters
    ----------
    parser : pytest.Parser
        Pytest command-line parser.
    """
    parser.addoption(
        "--run-simulation-exhaustive",
        action="store_true",
        default=False,
        help="Run the exhaustive local simulation matrix tests.",
    )
    parser.addoption(
        "--simulation-data-root",
        action="store",
        default=None,
        help="Path to the extracted Zenodo simulation dataset.",
    )
    parser.addoption(
        "--sofima-output-png",
        action="store",
        default=None,
        help="Optional path for writing the SOFIMA deformable recovery PNG.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register the unit and integration categories and matrix execution option.

    Parameters
    ----------
    config : pytest.Config
        Pytest run configuration.
    """
    config.addinivalue_line("markers", "unit: isolated component behavior")
    config.addinivalue_line(
        "markers", "integration: behavior across connected components"
    )
    config.addinivalue_line(
        "markers", "gpu: requires local GPU execution; excluded from GitHub CI"
    )
    config.addinivalue_line(
        "markers",
        "simulation_exhaustive: exhaustive local simulation matrix test",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Require one test category and select the optional simulation matrix.

    Parameters
    ----------
    config : pytest.Config
        Pytest run configuration.
    items : list[pytest.Item]
        Collected tests to categorize and select.
    """
    for item in items:
        markers = {marker.name for marker in item.iter_markers()}
        categories = markers & {"unit", "integration"}
        if len(categories) != 1 or markers & {"regression", "smoke", "api"}:
            raise pytest.UsageError(
                f"{item.nodeid} must have exactly one test category: "
                "@pytest.mark.unit or @pytest.mark.integration; "
                "regression, smoke and API categories are not allowed."
            )

    if config.getoption("--run-simulation-exhaustive"):
        return

    skip_exhaustive = pytest.mark.skip(reason="requires --run-simulation-exhaustive")
    for item in items:
        if "simulation_exhaustive" in item.keywords:
            item.add_marker(skip_exhaustive)


@pytest.fixture
def image_datastore(tmp_path, request):
    """A synthetic multi-round acquisition using public APIs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the synthetic datastore.
    request : pytest.FixtureRequest
        Acquisition configuration selected by the parametrized test.
    """
    import numpy as np
    import pandas as pd

    from ist3d.qi2labDataStore import qi2labDataStore

    datastore = qi2labDataStore(tmp_path / "qi2labdatastore")
    six_bits = getattr(request, "param", None) in {"six_bits", "six_bits_one_tile"}
    zero_slot = getattr(request, "param", None) == "zero_slot"
    six_tiles = getattr(request, "param", None) == "six_tiles"
    segmentation_sources = {
        "segmentation": {"nucleus": (2, 1), "cell": (2, 2)},
        "segmentation_fiducial": {"nucleus": (0, 0), "cell": (2, 2)},
        "segmentation_shared": {"nucleus": (0, 0), "cell": (0, 0)},
        "segmentation_readout": {"nucleus": (0, 1), "cell": (2, 2)},
        "segmentation_nucleus_only": {"nucleus": (2, 1)},
        "segmentation_cell_first_round": {"cell": (0, 2)},
    }.get(getattr(request, "param", None))
    one_tile = segmentation_sources is not None or getattr(request, "param", None) in {
        "one_tile",
        "six_bits_one_tile",
    }
    shading_tiles = {"shading_16": 16, "shading_100": 100}.get(
        getattr(request, "param", None)
    )
    datastore.channels_in_data = ["fiducial", "readout1", "readout2"]
    datastore.voxel_size_zyx_um = [0.4, 0.2, 0.4]
    datastore.num_tiles = shading_tiles or (1 if one_tile else 6 if six_tiles else 2)
    datastore.experiment_order = np.array(
        [[1, 1, 2], [2, 3, 4], [3, 5, 6]]
        if six_bits
        else [[1, 1, 0], [2, 2, 3], [3, 4, 0]]
        if getattr(request, "param", None) == "segmentation_cell_first_round"
        else [[1, 1, 3], [2, 2, 4], [3, 0, 0]]
        if segmentation_sources is not None
        else [[1, 1, 0], [2, 2, 3]]
        if zero_slot
        else [[1, 1, 3], [2, 2, 4]]
    )
    if segmentation_sources is not None:
        datastore.segmentation_sources = segmentation_sources
    datastore.tile_overlap = 0.1
    datastore.binning = 1
    datastore.e_per_ADU = 1.0
    datastore.na = 1.4
    datastore.ri = 1.5
    datastore.microscope_type = "synthetic"
    datastore.camera_model = "synthetic"
    datastore.codebook = pd.DataFrame(
        {
            "gene_id": ["gene"],
            **{
                f"bit{bit:02}": [1]
                for bit in range(1, 7 if six_bits else 4 if zero_slot else 5)
            },
        }
    )
    with datastore.batch_updates():
        for tile in range(datastore.num_tiles):
            datastore.initialize_tile(tile)
            for bit in range(datastore.num_bits):
                wavelengths = (0.63, 0.67) if bit < 2 else (0.53, 0.58)
                datastore.save_local_wavelengths_um(wavelengths, tile=tile, bit=bit)
    datastore.datastore_state = {"Calibrations": True}
    return datastore


@pytest.fixture
def pending_scene(image_datastore):
    """Use the acquisition Scene initialized by the datastore API.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Synthetic acquisition datastore.
    """
    return image_datastore.tile_scene_path


@pytest.fixture
def cuda():
    """Return CuPy when a CUDA device is available."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("requires CUDA")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires CUDA")
    return cp


@pytest.fixture(params=[1, 2], ids=["one-gpu", "two-gpus"])
def gpu_count(cuda, request):
    """Use one or two physical GPUs for integration tests.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    request : pytest.FixtureRequest
        Requested number of devices.
    """
    count = request.param
    if cuda.cuda.runtime.getDeviceCount() < count:
        pytest.skip(f"requires {count} GPUs")
    return count
