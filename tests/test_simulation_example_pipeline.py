"""Simulation pipeline integration tests against the published Zenodo data.

The matrix converts StatPhysBio simulation outputs into ist3d datastores,
runs preprocessing, decodes transcripts, and scores decoded features against
simulation ground truth. Both matrices use 3D RLGC at 0.315 and 1.0 µm
and independent XY RLGC at 1.5 µm for fiducials and readouts.
"""

import hashlib
import json
import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from ist3d import istDatastore, istPreprocess
from ist3d.cli.statphysbio_simulation.calculate_F1 import calculate_F1
from ist3d.cli.statphysbio_simulation.convert_simulation_to_experiment import (
    convert_simulation,
)
from ist3d.cli.statphysbio_simulation.convert_to_datastore import convert_data
from ist3d.cli.statphysbio_simulation.decode import decode_pixels

AXIAL_SPACING_UM = ("0.315", "1.0", "1.5")
SIMULATION_DATASET_DIRS = {
    "cells": "example_16bit_cells",
    "uniform": "example_16bit_flat",
}
RLGC_MODE = {"0.315": "3D", "1.0": "3D", "1.5": "2D"}
F1_ACCURACY_ALLOWANCE = 0.02
F1_RADIUS_BY_AXIAL_SPACING_UM = {
    "0.315": 1.0,
    "1.0": 1.0,
    "1.5": 1.5,
}
REQUIRED_SIMULATION_FILES = (
    "aligned_1.tiff",
    "bit_order.csv",
    "codebook.csv",
    "GT_spots.csv",
    "scan_metadata.csv",
)

# SHA-256 of each aligned_1.tiff in Zenodo record 17274305. Hashing the image
# payloads prevents an older server-side simulation set from silently being
# used for the published F1 accuracy measurements.
ZENODO_ALIGNED_IMAGE_SHA256 = {
    (
        "cells",
        "0.315",
    ): "2a60a8a2442c91c1b2e41bb8de5e21daba097c278be442c9056eb0481a41dfc5",
    (
        "cells",
        "1.0",
    ): "591f1a0231637dd68a3331b8ba3521f690ec89db4cf36f4e54529572687f9eec",
    (
        "cells",
        "1.5",
    ): "9f1a0b86fafa287105cac80038330246f127bbf46b6ead9470a7b258cf8cd02e",
    (
        "uniform",
        "0.315",
    ): "068e8d6974cf67c54ed45b96e3a1eb66364dbd8677be6588e0ad70f017b923f1",
    (
        "uniform",
        "1.0",
    ): "830fea90b1e0da349e3b8e91558ca470361ab536f0d1d86e08ca32b095a89c81",
    (
        "uniform",
        "1.5",
    ): "9e21b88fc5cb0cb39f4a9c9f90540145e903e6b6fcc6c1e94b012d6042a83b16",
}

# Accuracy targets for both registration modes on Zenodo record 17274305
# established with the original distance cutoff.
STANDARD_EXPECTED_F1_SCORES = {
    ("cells", "0.315", "no-chromatic"): 0.9958,
    ("cells", "0.315", "chromatic"): 0.9933,
    ("cells", "1.0", "no-chromatic"): 0.9975,
    ("cells", "1.0", "chromatic"): 0.9726,
    ("cells", "1.5", "no-chromatic"): 0.9966,
    ("cells", "1.5", "chromatic"): 0.9567,
    ("uniform", "0.315", "no-chromatic"): 0.9954,
    ("uniform", "0.315", "chromatic"): 0.9946,
    ("uniform", "1.0", "no-chromatic"): 0.9979,
    ("uniform", "1.0", "chromatic"): 0.9708,
    ("uniform", "1.5", "no-chromatic"): 0.9983,
    ("uniform", "1.5", "chromatic"): 0.9601,
}


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory.

    Parameters
    ----------
    path : Path
        Source file to hash.
    """
    with path.open("rb") as file_handle:
        return hashlib.file_digest(file_handle, "sha256").hexdigest()


@pytest.fixture(scope="session")
def simulation_dataset_root(pytestconfig: pytest.Config) -> Path:
    """Resolve the simulation dataset root passed to pytest.

    Parameters
    ----------
    pytestconfig : pytest.Config
        Pytest configuration containing the dataset option.
    """
    configured_root = pytestconfig.getoption("--simulation-data-root")
    if not configured_root:
        pytest.skip("Pass --simulation-data-root with the extracted Zenodo dataset.")
    root = Path(configured_root).expanduser().resolve()
    if not root.is_dir():
        pytest.fail(f"Simulation dataset root is not a directory: {root}")
    return root


@pytest.fixture(scope="session")
def simulation_dataset_dirs(simulation_dataset_root: Path) -> dict[str, Path]:
    """Resolve variant paths; each selected case validates only its inputs.

    Parameters
    ----------
    simulation_dataset_root : Path
        Extracted published simulation dataset.
    """
    return {
        variant: simulation_dataset_root / directory
        for variant, directory in SIMULATION_DATASET_DIRS.items()
    }


def _link_or_copy(src: Path, dst: Path) -> None:
    """Use symlinks for large files when possible, with copy fallback.

    Parameters
    ----------
    src : Path
        Source simulation file.
    dst : Path
        Destination within the test workspace.
    """
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _prepare_case_workspace(source_case_dir: Path, work_root: Path) -> Path:
    """Create an isolated workspace with only files needed for this pipeline.

    Parameters
    ----------
    source_case_dir : Path
        Source simulation variant and axial-spacing directory.
    work_root : Path
        Root of the isolated simulation workspace.
    """
    missing_files = [
        filename
        for filename in REQUIRED_SIMULATION_FILES
        if not (source_case_dir / filename).is_file()
    ]
    if missing_files:
        pytest.fail(
            f"Missing required simulation files in {source_case_dir}: {missing_files}"
        )

    variant = next(
        name
        for name, directory in SIMULATION_DATASET_DIRS.items()
        if directory == source_case_dir.parent.name
    )
    image_path = source_case_dir / "aligned_1.tiff"
    expected_hash = ZENODO_ALIGNED_IMAGE_SHA256[(variant, source_case_dir.name)]
    actual_hash = _sha256_file(image_path)
    if actual_hash != expected_hash:
        pytest.fail(
            "Simulation data do not match Zenodo record 17274305: "
            f"{image_path}: expected {expected_hash}, got {actual_hash}"
        )

    case_root = work_root / source_case_dir.name
    case_root.mkdir(parents=True, exist_ok=False)

    for filename in REQUIRED_SIMULATION_FILES:
        _link_or_copy(source_case_dir / filename, case_root / filename)

    return case_root


def _convert_acquisition(
    source: Path, tmp_path: Path, *, chromatic: bool = False
) -> Path:
    """Convert a published simulation into an isolated acquisition.

    Parameters
    ----------
    source : Path
        Simulation directory for one distribution and axial spacing.
    tmp_path : Path
        Workspace for the acquisition and its datastore.
    chromatic : bool, default False
        Apply synthetic chromatic aberration during conversion.
    """
    case_root = _prepare_case_workspace(source, tmp_path)
    convert_simulation(case_root)
    acquisition_root = case_root / "sim_acquisition"
    convert_data(acquisition_root, synthetic_chromatic_aberration=chromatic)
    return acquisition_root


def _simulation_f1(case_root: Path, decode_run_key: str | None = None) -> float:
    """Check the decoded scores against the ground-truth match counts.

    Parameters
    ----------
    case_root : Path
        Simulation directory named for its axial spacing in micrometers.
    decode_run_key : str or None, default None
        Named decode run or None for the default output.
    """
    assert (case_root / "sim_acquisition" / "istdatastore").is_dir()
    scores = calculate_F1(
        case_root,
        search_radius=F1_RADIUS_BY_AXIAL_SPACING_UM[case_root.name],
        decode_run_key=decode_run_key,
    )
    tp, fp, fn = (
        scores[key] for key in ("True Positives", "False Positives", "False Negatives")
    )
    assert all(isinstance(count, int) and count >= 0 for count in (tp, fp, fn))
    assert tp > 0
    assert scores["Precision"] == pytest.approx(tp / (tp + fp))
    assert scores["Recall"] == pytest.approx(tp / (tp + fn))
    assert scores["F1 Score"] == pytest.approx(2 * tp / (2 * tp + fp + fn))
    return scores["F1 Score"]


def _run_simulation_case(
    source: Path,
    tmp_path: Path,
    decoder_method: str,
    *,
    perform_deformable_registration: bool,
    chromatic: bool,
    reuse_normalization: bool = False,
) -> float:
    """Convert, register and decode one simulation before scoring it.

    Parameters
    ----------
    source : Path
        Simulation directory for one distribution and axial spacing.
    tmp_path : Path
        Workspace for the acquisition and its datastore.
    decoder_method : str
        Iterative or CoSiD normalization.
    perform_deformable_registration : bool
        Estimate residual SOFIMA transforms.
    chromatic : bool
        Simulate chromatic aberration and estimate its correction during fitting.
    reuse_normalization : bool, default False
        Decode a second time using the saved fit before scoring.
    """
    acquisition_root = _convert_acquisition(source, tmp_path, chromatic=chromatic)
    datastore = istDatastore(acquisition_root / "istdatastore")
    processor = istPreprocess(
        datastore=datastore,
        perform_deformable_registration=perform_deformable_registration,
        overwrite_outputs=True,
        decon_readout=True,
    )
    processor.register_all_tiles()
    processor.global_register(create_max_proj_tiff=False)
    for tile in datastore.tile_ids:
        for r in datastore.round_ids:
            assert (
                datastore.load_local_deconvolved_image(
                    tile, round=r, return_future=None
                )
                is not None
            )
        for bit in datastore.bit_ids:
            assert (
                datastore.load_local_deconvolved_image(
                    tile, bit=bit, return_future=None
                )
                is not None
            )

    decode_pixels(
        acquisition_root, decoder=decoder_method, estimate_chromatic_affines=chromatic
    )
    if reuse_normalization:
        decode_pixels(acquisition_root, decoder=decoder_method, skip_optimization=True)
    return _simulation_f1(acquisition_root.parent)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("workflow", ["zhuang", "statphysbio"])
def test_published_simulation_cli_preprocessing_at_1_5_um(
    simulation_dataset_dirs, tmp_path, workflow
):
    """Check both CLI workflows on the published 1.5 µm simulation.

    Parameters
    ----------
    simulation_dataset_dirs : dict
        Verified published simulation directories by distribution.
    tmp_path : Path
        Workspace for the converted acquisition.
    workflow : str
        CLI to run, either the Zhuang example or the simulation command.
    """
    acquisition_root = _convert_acquisition(
        simulation_dataset_dirs["uniform"] / "1.5", tmp_path
    )
    runner = CliRunner()
    if workflow == "zhuang":
        example = runpy.run_path(
            str(
                Path(__file__).resolve().parents[1]
                / "examples/paper/zhuang_lab/02_register_and_deconvolve.py"
            )
        )
        result = runner.invoke(example["app"], [str(acquisition_root), "--local-only"])
    else:
        from ist3d.cli.statphysbio_simulation import register_and_deconvolve

        result = runner.invoke(register_and_deconvolve.app, [str(acquisition_root)])
    assert result.exit_code == 0, (result.output, result.exception)
    datastore = istDatastore(acquisition_root / "istdatastore")
    assert datastore.datastore_state["LocalRegistered"]
    for round_id in datastore.round_ids:
        transform = datastore.load_local_round_transform_zyx_um(0, round_id)
        assert transform is not None and np.isfinite(transform).all()
        fiducial = datastore.load_local_deconvolved_image(
            0, round=round_id, return_future=None
        )
        assert (fiducial is not None) == (workflow == "statphysbio")
    for bit in datastore.bit_ids:
        corrected = datastore.load_local_corrected_image(0, bit=bit, return_future=None)
        prediction = datastore.load_local_feature_predictor_image(0, bit, None)
        assert prediction is not None and prediction.shape == corrected.shape
        assert datastore.load_local_feature_predictor_spots(0, bit) is not None
        readout = datastore.load_local_deconvolved_image(0, bit=bit, return_future=None)
        assert (readout is not None) == (workflow == "statphysbio")
    projection = datastore.load_global_fiducial_projection(False)
    if workflow == "zhuang":
        assert projection is None
    else:
        assert projection is not None
        fiducial = datastore.load_local_deconvolved_image(
            0, round=0, return_future=False
        )
        np.testing.assert_array_equal(projection[0], fiducial.max(axis=0))


@pytest.mark.integration
@pytest.mark.gpu
def test_ist3d_fiducial_only_then_no_decon_preprocessing(
    simulation_dataset_dirs, tmp_path
):
    """Complete fiducial-only preprocessing at 1.5 µm with deconvolution off.

    Parameters
    ----------
    simulation_dataset_dirs : dict
        Verified published simulation directories by distribution.
    tmp_path : Path
        Workspace for the converted acquisition.
    """
    from ist3d.cli import preprocess

    acquisition_root = _convert_acquisition(
        simulation_dataset_dirs["uniform"] / "1.5", tmp_path
    )
    runner = CliRunner()

    def run_preprocess(*, fiducial_only: bool):
        """Run preprocessing without deconvolution and reopen its output.

        Parameters
        ----------
        fiducial_only : bool
            Limit preprocessing to fiducials, leaving readouts untouched.
        """
        arguments = [str(acquisition_root), "--no-decon"]
        if fiducial_only:
            arguments.append("--fiducial-registration-only")
        result = runner.invoke(preprocess.app, arguments)
        assert result.exit_code == 0, (result.output, result.exception)
        return istDatastore(acquisition_root / "istdatastore")

    datastore = run_preprocess(fiducial_only=True)
    assert not datastore.datastore_state["LocalRegistered"]
    for round_id in datastore.round_ids:
        assert datastore.load_local_round_transform_zyx_um(0, round_id) is not None
        assert (
            datastore.load_local_deconvolved_image(
                0, round=round_id, return_future=None
            )
            is None
        )
    assert datastore.load_global_fiducial_projection(False) is not None
    for bit in datastore.bit_ids:
        assert (
            datastore.load_local_deconvolved_image(0, bit=bit, return_future=None)
            is None
        )
        assert datastore.load_local_feature_predictor_image(0, bit, None) is None
        assert datastore.load_local_feature_predictor_spots(0, bit) is None

    datastore = run_preprocess(fiducial_only=False)
    assert datastore.datastore_state["LocalRegistered"]
    for bit in datastore.bit_ids:
        assert (
            datastore.load_local_deconvolved_image(0, bit=bit, return_future=None)
            is None
        )
        corrected = datastore.load_local_corrected_image(0, bit=bit, return_future=None)
        np.testing.assert_array_equal(
            datastore.load_local_readout_image(0, bit, False),
            corrected.read().result(),
        )
        assert (
            datastore.load_local_image_metadata(
                0, bit=bit, image_name="feature_predictor_data"
            )["source_image"]
            == "corrected_data"
        )
        prediction = datastore.load_local_feature_predictor_image(0, bit, None)
        assert prediction is not None and prediction.shape == corrected.shape
        assert datastore.load_local_feature_predictor_spots(0, bit) is not None

    first_bit = datastore.bit_ids[0]
    original_prediction = datastore.load_local_feature_predictor_image(
        0, first_bit, False
    )
    original_spots = datastore.load_local_feature_predictor_spots(0, first_bit)
    datastore = run_preprocess(fiducial_only=True)
    assert datastore.datastore_state["LocalRegistered"]
    for bit in datastore.bit_ids:
        assert datastore.load_local_feature_predictor_image(0, bit, None) is not None
        assert datastore.load_local_feature_predictor_spots(0, bit) is not None
    np.testing.assert_array_equal(
        datastore.load_local_feature_predictor_image(0, first_bit, False),
        original_prediction,
    )
    import pandas as pd

    pd.testing.assert_frame_equal(
        datastore.load_local_feature_predictor_spots(0, first_bit), original_spots
    )


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize(
    "decoder_method,decode_run_key,normalization_features,check_exclusions",
    [
        pytest.param(
            "iterative", None, "all", False, id="iterative-default-run-all-features"
        ),
        pytest.param(
            "iterative", "integration_run", None, False, id="iterative-named-run"
        ),
        pytest.param(
            "iterative", "exclusion_baseline", None, True, id="iterative-excluded-cells"
        ),
        pytest.param("cosid", None, None, False, id="cosid-default-run"),
        pytest.param("cosid", "integration_run", None, False, id="cosid-named-run"),
    ],
)
def test_ist3d_commands_decode_simulation_ground_truth(
    simulation_dataset_dirs,
    tmp_path,
    decoder_method,
    decode_run_key,
    normalization_features,
    check_exclusions,
):
    """Run the standard ist3d commands with deconvolution at 0.315 µm.

    Parameters
    ----------
    simulation_dataset_dirs : dict
        Verified published simulation directories by distribution.
    tmp_path : Path
        Workspace for the converted acquisition.
    decoder_method : str
        Decoding strategy.
    decode_run_key : str or None
        Named output and normalization run, or None for the default run.
    normalization_features : str or None
        Selection of features used for normalization, or None for the default.
    check_exclusions : bool
        Check cell-restricted fitting with an excluded gene.
    """
    from ist3d.cli import decode, preprocess

    acquisition_root = _convert_acquisition(
        simulation_dataset_dirs["uniform"] / "0.315", tmp_path
    )
    case_root = acquisition_root.parent

    runner = CliRunner()
    result = runner.invoke(preprocess.app, [str(acquisition_root)])
    assert result.exit_code == 0, (result.output, result.exception)

    # The 256x256 simulation has a centered stage position: XY is
    # -128 * 0.081 um rounded to 0.01 um, and recorded stage Z is zero.
    # Reopen the datastore; command completion alone is insufficient.
    datastore = istDatastore(acquisition_root / "istdatastore")
    affine, origin, spacing = datastore.load_global_coord_xforms_um(tile=0)
    np.testing.assert_array_equal(affine, np.eye(4))
    np.testing.assert_allclose(origin, [0, -10.37, -10.37])
    np.testing.assert_allclose(spacing, [0.315, 0.081, 0.081])
    assert datastore.datastore_state["LocalRegistered"]
    for bit in datastore.bit_ids:
        corrected = datastore.load_local_corrected_image(0, bit=bit, return_future=None)
        deconvolved = datastore.load_local_deconvolved_image(
            0, bit=bit, return_future=None
        )
        prediction = datastore.load_local_feature_predictor_image(0, bit, None)
        assert deconvolved is not None and deconvolved.shape == corrected.shape
        assert prediction is not None and prediction.shape == corrected.shape
        assert datastore.load_local_feature_predictor_spots(0, bit) is not None

    arguments = [str(acquisition_root), "--decoder", decoder_method]
    if normalization_features is not None:
        arguments.extend(["--normalization-features", normalization_features])
    if decode_run_key is not None:
        arguments.extend(["--decode-run-key", decode_run_key])
    result = runner.invoke(decode.app, arguments)
    assert result.exit_code == 0, (result.output, result.exception)
    datastore = istDatastore(acquisition_root / "istdatastore")
    baseline = datastore.load_local_decoded_spots(tile=0, decode_run_key=decode_run_key)
    assert baseline is not None
    assert (
        datastore.load_global_filtered_decoded_spots(decode_run_key=decode_run_key)
        is not None
    )
    other_run = "integration_run" if decode_run_key is None else None
    assert datastore.load_local_decoded_spots(tile=0, decode_run_key=other_run) is None
    assert (
        datastore.load_global_filtered_decoded_spots(decode_run_key=other_run) is None
    )
    if decoder_method == "iterative":
        for kind in ("global", "iterative"):
            normalization, background, metadata = (
                datastore.load_decode_normalization_vectors(decode_run_key, kind)
            )
            assert normalization is not None
            assert background is not None
            assert metadata["normalization_features"] == (
                normalization_features or "all"
            )
    else:
        histogram, cosine, _ = datastore.load_decode_normalization_vectors(
            decode_run_key, "cosid"
        )
        assert np.all(histogram > 0) and np.all(cosine > 0)
    assert _simulation_f1(case_root, decode_run_key) >= (
        STANDARD_EXPECTED_F1_SCORES[("uniform", "0.315", "no-chromatic")]
        - F1_ACCURACY_ALLOWANCE
    )

    if decode_run_key is None:
        from ist3d.cli.statphysbio_simulation import sweep_f1

        result = runner.invoke(
            sweep_f1.app,
            [
                str(case_root),
                "--decoder",
                decoder_method,
                "--mag-threshold-range",
                "0.75",
                "0.8",
                "--minimum-pixels-range",
                "0",
                "9",
                "--minimum-pixels-step",
                "4",
            ],
        )
        assert result.exit_code == 0, (result.output, result.exception)
        records = json.loads((case_root / "decode_params_results.json").read_text())
        # Record the invalid cutoff and continue with two sizes sharing one fit.
        parameters = [
            {
                "target_gross_misid_rate": 0.05,
                "min_pixels": minimum,
                "mag_lower_thresh": 0.75,
            }
            for minimum in (0.0, 4.0, 8.0)
        ]
        assert list(records) == [str(params) for params in parameters]
        invalid, small, large = records.values()
        assert "minimum_pixels" in invalid["error"]
        assert small["True Positives"] > 0 and large["True Positives"] > 0
        assert large == calculate_F1(case_root, search_radius=1.0)

    if check_exclusions:
        import shapely
        from roifile import ImagejRoi, roiwrite

        from ist3d import istDecode

        # Choose a frequent nonblank gene and cover only part of the decoded field.
        genes = baseline["gene_id"].astype("string")
        excluded_gene = (
            genes[~genes.str.lower().str.startswith("blank")].value_counts().index[0]
        )
        x_min, x_max = (
            baseline["global_x"].min() - 1,
            baseline["global_x"].quantile(0.75),
        )
        y_min, y_max = baseline["global_y"].min() - 1, baseline["global_y"].max() + 1
        roi = ImagejRoi.frompoints(
            np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]])
        )
        roiwrite(datastore.cellpose_global_rois_path, [roi], mode="w")
        polygon = shapely.Polygon(
            next(iter(datastore.load_global_cellpose_roi_zip().values()))
        )
        assert not shapely.intersects_xy(
            polygon, baseline.global_x, baseline.global_y
        ).all()

        run = "excluded_cells"
        decoder = istDecode(
            datastore,
            merfish_bits=datastore.num_bits,
            num_gpus=1,
            verbose=0,
            decode_run_key=run,
            normalization_features="cells",
        )
        decoder.optimize_normalization_by_decoding(
            n_random_tiles=1,
            n_iterations=1,
            excluded_gene_ids=[excluded_gene, excluded_gene],
        )

        training = decoder._df_barcodes_loaded
        assert not training.empty
        assert excluded_gene not in training["gene_id"].values
        assert shapely.intersects_xy(
            polygon, training.global_x, training.global_y
        ).all()
        _, _, metadata = datastore.load_decode_normalization_vectors(run, "iterative")
        assert metadata["excluded_gene_ids"] == [excluded_gene]
        assert metadata["normalization_features"] == "cells"
        global_cells, _, _ = datastore.load_decode_normalization_vectors(run, "global")
        global_all, _, _ = datastore.load_decode_normalization_vectors(
            decode_run_key, "global"
        )
        assert not np.allclose(global_cells, global_all)

        # Exclusions apply to fitting only; the final decoder still calls that gene.
        decoder.decode_one_tile(
            tile_idx=0,
            normalization_method="iterative",
        )
        assert (decoder.decoded_barcodes["gene_id"] == excluded_gene).any()


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("decoder_method", ["iterative", "cosid"])
@pytest.mark.parametrize("chromatic_mode", ["no-chromatic", "chromatic"])
@pytest.mark.parametrize("axial_spacing_um", AXIAL_SPACING_UM)
@pytest.mark.parametrize("dataset_variant", list(SIMULATION_DATASET_DIRS))
def test_simulation_standard_matrix(
    simulation_dataset_dirs: dict[str, Path],
    dataset_variant: str,
    axial_spacing_um: str,
    chromatic_mode: str,
    tmp_path: Path,
    decoder_method: str,
) -> None:
    """Require ground-truth accuracy for both affine and SOFIMA processing.

    Parameters
    ----------
    simulation_dataset_dirs : dict[str, Path]
        Root directories keyed by simulation variant.
    dataset_variant : str
        Cellular or uniform transcript distribution.
    axial_spacing_um : str
        Axial spacing and dataset directory name in micrometers.
    chromatic_mode : str
        Whether to simulate and correct chromatic aberration.
    tmp_path : Path
        Temporary directory for test data.
    decoder_method : str
        Iterative or CoSiD normalization.
    """
    source = simulation_dataset_dirs[dataset_variant] / axial_spacing_um
    chromatic = chromatic_mode == "chromatic"
    affine_f1 = _run_simulation_case(
        source,
        tmp_path / "affine",
        decoder_method,
        perform_deformable_registration=False,
        chromatic=chromatic,
    )
    sofima_f1 = _run_simulation_case(
        source,
        tmp_path / "sofima",
        decoder_method,
        perform_deformable_registration=True,
        chromatic=chromatic,
    )
    expected = STANDARD_EXPECTED_F1_SCORES[
        (dataset_variant, axial_spacing_um, chromatic_mode)
    ]
    assert affine_f1 >= expected - F1_ACCURACY_ALLOWANCE
    assert sofima_f1 >= expected - F1_ACCURACY_ALLOWANCE
    assert round(sofima_f1, 3) >= round(affine_f1, 3)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.simulation_exhaustive
@pytest.mark.parametrize("decoder_method", ["iterative", "cosid"])
@pytest.mark.parametrize(
    "axial_spacing_um",
    [pytest.param(z, id=f"{z}-{RLGC_MODE[z]}-sofima") for z in AXIAL_SPACING_UM],
)
@pytest.mark.parametrize("dataset_variant", list(SIMULATION_DATASET_DIRS))
def test_simulation_exhaustive_matrix(
    simulation_dataset_dirs: dict[str, Path],
    dataset_variant: str,
    axial_spacing_um: str,
    tmp_path: Path,
    decoder_method: str,
) -> None:
    """Score a second decode using normalization fitted with chromatic correction.

    Parameters
    ----------
    simulation_dataset_dirs : dict[str, Path]
        Root directories keyed by simulation variant.
    dataset_variant : str
        Cellular or uniform transcript distribution.
    axial_spacing_um : str
        Axial spacing and dataset directory name in micrometers.
    tmp_path : Path
        Temporary directory for test data.
    decoder_method : str
        Iterative or CoSiD normalization.
    """
    f1 = _run_simulation_case(
        simulation_dataset_dirs[dataset_variant] / axial_spacing_um,
        tmp_path,
        decoder_method,
        perform_deformable_registration=True,
        chromatic=True,
        reuse_normalization=True,
    )
    expected = STANDARD_EXPECTED_F1_SCORES[
        (dataset_variant, axial_spacing_um, "chromatic")
    ]
    assert f1 >= expected - F1_ACCURACY_ALLOWANCE
