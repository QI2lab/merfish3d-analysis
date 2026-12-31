from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    import pandas as pd
    from ndv import ArrayViewer
    from qtpy.QtWidgets import QApplication
    from shapely.geometry import Polygon

    from ist3d import istDatastore, istPreprocess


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
def six_bit_codewords() -> np.ndarray:
    """Three weight-four codewords with pairwise Hamming distance four."""
    return np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1]])


@pytest.fixture
def image_datastore(tmp_path, request, six_bit_codewords):
    """A synthetic multi-round acquisition using public APIs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the synthetic datastore.
    request : pytest.FixtureRequest
        Acquisition configuration selected by the parametrized test.
    six_bit_codewords : np.ndarray
        Binary readout patterns for six-bit acquisitions.
    """
    import pandas as pd

    from ist3d import istDatastore

    datastore = istDatastore(tmp_path / "istdatastore")
    case = getattr(request, "param", None)
    segmentation_sources = {
        "segmentation": {"nucleus": (2, 1), "cell": (2, 2)},
        "registration": {"nucleus": (2, 1), "cell": (2, 2)},
        "segmentation_fiducial": {"nucleus": (0, 0), "cell": (2, 2)},
        "segmentation_shared": {"nucleus": (0, 0), "cell": (0, 0)},
        "segmentation_same_stain": {"nucleus": (2, 2), "cell": (2, 2)},
        "segmentation_readout": {"nucleus": (0, 1), "cell": (2, 2)},
        "segmentation_nucleus_only": {"nucleus": (2, 1)},
        "segmentation_cell_first_round": {"cell": (0, 2)},
    }.get(case)
    order = [[1, 1, 3], [2, 2, 4]]
    six_bits = [[1, 1, 2], [2, 3, 4], [3, 5, 6]]
    if segmentation_sources:
        order.append([3, 0, 0])
    # Each row lists the round followed by one bit per optical channel.
    tiles, order = {
        "single_readout": (1, [[1, 1]]),
        "one_tile": (1, order),
        "registration": (2, order),
        "six_tiles": (6, order),
        "shading_16": (16, order),
        "shading_100": (100, order),
        "zero_slot": (2, [[1, 1, 0], [2, 2, 3]]),
        "repeated_bit": (2, [[1, 1, 3], [2, 2, 4], [3, 1, 0]]),
        "segmentation_cell_first_round": (1, [[1, 1, 0], [2, 2, 3], [3, 4, 0]]),
        "moving_readouts": (1, [[1, 3, 4], [2, 1, 2]]),
        "six_bits": (2, six_bits),
        "three_genes": (2, six_bits),
        "with_blank": (2, six_bits),
        "one_tile_with_blank": (1, six_bits),
        "six_bits_one_tile": (1, six_bits),
        "alternating_bits": (1, [[1, 1, 3, 5], [2, 2, 4, 6]]),
        "six_bits_two_rounds": (1, [[1, 1, 2, 3], [2, 4, 5, 6]]),
    }.get(case, (1 if segmentation_sources else 2, order))
    datastore.channels_in_data = ["fiducial", "readout1", "readout2", "readout3"][
        : len(order[0])
    ]
    datastore.voxel_size_zyx_um = [0.4, 0.4, 0.4]
    datastore.num_tiles = tiles
    datastore.experiment_order = order
    if segmentation_sources is not None:
        datastore.segmentation_sources = segmentation_sources
    datastore.tile_overlap = 0.1
    datastore.binning = 1
    datastore.e_per_ADU = 1.0
    datastore.na = 1.4
    datastore.ri = 1.5
    datastore.microscope_type = "synthetic"
    datastore.camera_model = "synthetic"
    if datastore.num_bits == 6:
        genes = ["A", "B"]
        if case == "three_genes":
            genes.append("C")
        elif case in {"with_blank", "one_tile_with_blank"}:
            genes[1] = "Blank1"
        codebook = pd.DataFrame(six_bit_codewords[: len(genes)])
        codebook.insert(0, "gene_id", genes)
        datastore.codebook = codebook
    else:
        datastore.codebook = pd.DataFrame([["gene", *([1] * datastore.num_bits)]])
    datastore.initialize_acquisition()
    # This test supplies its own wavelengths before and after calibration.
    if case == "repeated_bit":
        return datastore
    for tile in range(datastore.num_tiles):
        for bit in range(datastore.num_bits):
            wavelengths = (0.63, 0.67) if bit < 2 else (0.53, 0.58)
            datastore.save_local_wavelengths_um(wavelengths, tile=tile, bit=bit)
    return datastore


@pytest.fixture
def fiducials() -> np.ndarray:
    """Generate three fluorescent beads in a ZYX volume."""
    shape = (24, 48, 48)
    z, y, x = np.indices(shape)
    fixed = np.zeros(shape, dtype=np.float32)
    for z0, y0, x0 in [(7, 12, 14), (12, 30, 27), (18, 22, 38)]:
        fixed += np.exp(
            -(((z - z0) / 1.8) ** 2 + ((y - y0) / 3.2) ** 2 + ((x - x0) / 3.2) ** 2)
        )
    return fixed


@pytest.fixture
def calibrated_readout(image_datastore):
    """Calibrate the fiducial and readout channels for nine-plane imaging.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with one or two readout channels.
    """
    from ist3d.utils.chromatic import generate_channel_psfs

    store = image_datastore
    store.channel_psfs = generate_channel_psfs(
        num_z=9,
        voxel_size_zyx_um=store.voxel_size_zyx_um,
        wavelengths_um=(0.52, 0.67, 0.58)[: len(store.channels_in_data)],
    )
    store.save_local_wavelengths_um((0.488, 0.52), 0, round=0)
    return store


@pytest.fixture
def single_round_acquisition(calibrated_readout):
    """Acquire native fiducial and barcode images of the same point sources.

    Parameters
    ----------
    calibrated_readout : istDatastore
        Datastore with calibrated channel PSFs.
    """
    from scipy.signal import fftconvolve

    store = calibrated_readout
    rng = np.random.default_rng(12)
    spots = np.zeros((9, 96, 96), dtype=np.float32)
    for point in rng.integers([1, 8, 8], [8, 88, 88], size=(24, 3)):
        spots[tuple(point)] = 12000
    store.save_local_stage_position_zyx_um([0, 0, 0], np.eye(4), 0, 0)
    for c, psf in enumerate(store.channel_psfs):
        blurred = fftconvolve(spots, psf, mode="same")
        native = rng.poisson(5 + blurred.clip(min=0)).astype(np.uint16)
        store.save_local_corrected_image(native, 0, round=0, channel=c, psf_idx=c)
    store.datastore_state = {"Corrected": True}

    return store


@pytest.fixture
def preprocessor(image_datastore: "istDatastore") -> "istPreprocess":
    """Use corrected fiducials and one fusion worker.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition shared by the preprocessor and downstream consumers.
    """
    from ist3d import istPreprocess
    from ist3d.preprocess import GlobalRegistrationConfig

    return istPreprocess(
        image_datastore,
        decon_fiducial=False,
        verbose=0,
        global_registration_config=GlobalRegistrationConfig(fusion_workers=1),
    )


@pytest.fixture
def proseg_exports(image_datastore: "istDatastore") -> tuple["Polygon", "Polygon"]:
    """Write the default and named Proseg outputs and return their main outlines.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition containing the two exported genes.
    """
    import gzip
    import json

    import pandas as pd
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping

    root = image_datastore.datastore_path / "proseg/3D"
    first = Polygon([(1, 3), (3, 3), (3, 5), (1, 5)])
    second = Polygon([(4, 3), (6, 3), (6, 5), (4, 5)])
    fragment = Polygon([(0, 0), (1, 0), (0, 1)])
    # Proseg produces the compressed transcript and polygon files.
    for path, gene, x, geometry in (
        (root, "A", 2, first),
        (root / "fdr.75", "B", 5, MultiPolygon([fragment, second])),
    ):
        path.mkdir(parents=True)
        pd.DataFrame({"gene": [gene], "x": [x], "y": [4], "z": [1]}).to_csv(
            path / "transcript_metadata_3D.csv.gz", index=False
        )
        # Empty GeoJSON geometries have no outline to display.
        features = [
            {
                "type": "Feature",
                "properties": {"cell": cell},
                "geometry": mapping(boundary),
            }
            for cell, boundary in enumerate(
                (geometry, MultiPolygon(), GeometryCollection()), start=7
            )
        ]
        with gzip.open(
            path / "cell_polygons_3D.geojson.gz", "wt", encoding="utf-8"
        ) as file:
            json.dump({"type": "FeatureCollection", "features": features}, file)

    return first, second


@pytest.fixture
def baysor_exports(
    image_datastore: "istDatastore",
) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """Write the Baysor molecule and cell tables in their native Parquet format.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition containing the two exported genes.
    """
    import pandas as pd
    from shapely.geometry import Polygon

    root = image_datastore.datastore_path / "baysor/3D"
    root.mkdir(parents=True)
    polygon = Polygon([(1, 1), (3, 1), (3, 3), (1, 1)])
    cells = pd.DataFrame(
        {"cell": ["cell1"], "layer": ["[0.0, 1.0]"], "geometry": [polygon.wkb]}
    )
    molecules = pd.DataFrame(
        {"gene": ["A", "B"], "x": [2, 4], "y": [1, 2], "z": [1, 0]}
    )
    cells.to_parquet(root / "cell_boundaries_3d.parquet", index=False)
    molecules.to_parquet(root / "molecules.parquet", index=False)
    return molecules, cells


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


@pytest.fixture
def qt_app(monkeypatch: pytest.MonkeyPatch) -> "QApplication":
    """Use the viewer's Qt application for synchronous offscreen rendering.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Limit offscreen rendering and synchronous reads to this test.
    """
    from ist3d.viewer.app import _qt_application

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("NDV_SYNCHRONOUS", "1")
    return _qt_application()


@pytest.fixture
def ndv_viewers(monkeypatch: pytest.MonkeyPatch) -> list["ArrayViewer"]:
    """Collect the real NDV viewers opened by a blocking launcher.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restore the viewer constructor after the launcher exits.
    """
    import ndv

    viewers = []
    constructor = ndv.ArrayViewer

    def record(*args: Any, **kwargs: Any) -> "ArrayViewer":
        """Keep the created viewer available during the Qt event loop.

        Parameters
        ----------
        *args : tuple
            Positional viewer arguments.
        **kwargs : dict
            Display options passed to NDV.
        """
        viewer = constructor(*args, **kwargs)
        viewers.append(viewer)
        return viewer

    monkeypatch.setattr(ndv, "ArrayViewer", record)
    return viewers
