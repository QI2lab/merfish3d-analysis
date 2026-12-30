"""Repeat the optional CoSiD search on independent training and validation FOVs."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
from cupyx.scipy.spatial import KDTree
from decode import FIELDS, check_fields, fit, make_decoder
from figures import grid
from sweep import WORLD, metrics, reference, retained

from ist3d import istDatastore
from ist3d.PixelDecoder import PixelDecoder
from ist3d.utils.cosine import fit_cosine_divisors
from ist3d.utils.dataio import resolve_datastore_path
from ist3d.utils.decode_warping import (
    load_bit_round_transform_zyx_um,
    load_optimizer_chromatic_affine,
    map_round_points_to_reference,
)
from ist3d.utils.rlgc import _gpu_memory_budget

LOCAL_COORDS = ["z", "y", "x"]
GRID = tuple(product((0.001, 0.002, 0.005, 0.01), (0.01, 0.1, 0.5, 1, 2)))


def train(
    decoder: PixelDecoder,
    training: list[int] | None = None,
    *,
    grid: tuple[tuple[float, float], ...] = GRID,
) -> dict:
    """Fit the same registered traces under each pair of penalties.

    Parameters
    ----------
    decoder : PixelDecoder
        Calibrated CoSiD decoder with fixed histogram divisors.
    training : list of int or None, default None
        Signal-containing tile indices. None reuses the single loaded field.
    grid : tuple of pairs, default GRID
        L2 and entropy coefficients to fit independently.
    """
    # The public optimizer also fits the histogram and chromatic transform.
    # Here those are fixed and only one FOV is held at a time.
    tiles = [decoder._tile_idx] if training is None else training
    vectors = {pair: np.ones(decoder._datastore.num_bits) for pair in grid}
    previous = {}
    active = list(vectors)
    for iteration in range(10):
        if not active:
            break
        print(
            f"Iteration {iteration + 1}, fitting {len(active)} combinations", flush=True
        )
        batches = {key: [] for key in active}
        for tile in tiles:
            if training is not None:
                decoder._tile_idx = tile
                decoder._load_bit_data()
            cache = {}
            for pair in active:
                decoder._cosine_divisors = vectors[pair]
                key = tuple(vectors[pair])
                if key not in cache:
                    value = decoder._collect_fit_tile("training", iteration)
                    cache[key] = decoder._host_stage_result("training", value)
                    del value
                batches[pair].append(cache[key])
            del cache
            if training is not None:
                decoder._cleanup()
        for pair in active.copy():
            traces, labels, signature = zip(*batches.pop(pair), strict=True)
            config = replace(
                decoder._cosine_config, penalty_l2=pair[0], penalty_entropy=pair[1]
            )
            diagnostics = {}
            vectors[pair] = cp.asnumpy(
                fit_cosine_divisors(
                    vectors[pair],
                    traces,
                    labels,
                    decoder._decoding_matrix,
                    config,
                    diagnostics=diagnostics,
                )
            )
            if previous.get(pair) == signature and diagnostics["stationary"]:
                active.remove(pair)
            previous[pair] = signature
            del traces, labels
    return vectors


def readout_centers(decoder: PixelDecoder, tile: int) -> list[cp.ndarray]:
    """Register saved U-FISH centers into the round-one frame.

    Parameters
    ----------
    decoder : PixelDecoder
        Decoder with the fixed acquisition calibration.
    tile : int
        Zero-based tile index.

    Returns
    -------
    list of cupy.ndarray
        Finite readout localizations in physical ZYX microns.
    """
    datastore = decoder._datastore
    spacing = np.asarray(datastore.voxel_size_zyx_um)
    centers = []
    for bit in datastore.bit_ids:
        spots = datastore.load_local_feature_predictor_spots(tile, bit)
        if spots is None:
            raise FileNotFoundError(f"Missing U-FISH centers: tile {tile}, {bit}")
        points = cp.asarray(spots[LOCAL_COORDS].to_numpy(dtype=np.float64))
        points = points[cp.isfinite(points).all(axis=1)] * cp.asarray(spacing)
        round_id, affine = load_bit_round_transform_zyx_um(
            datastore, tile=tile, bit_id=bit
        )
        if round_id is not None:
            flow = datastore.load_local_sofima_flow_field(
                tile=tile, round=round_id, return_future=False
            )
            if flow is not None and not str(
                flow[1].get("sofima_status", "")
            ).startswith("identity_fallback"):
                raise ValueError("This comparison requires SOFIMA to be disabled.")
        _, wavelength = datastore.load_local_wavelengths_um(tile=tile, bit=bit)
        chromatic = cp.asarray(
            load_optimizer_chromatic_affine(datastore, wavelength_um=wavelength)
        )
        corrected = points @ chromatic[:3, :3].T + chromatic[:3, 3]
        registered = map_round_points_to_reference(
            corrected, round_transform_zyx_um=affine, spacing_zyx_um=spacing
        )
        centers.append(registered[cp.isfinite(registered).all(axis=1)])
    return centers


def bit_support(
    points: cp.ndarray, trees: list[KDTree | None], radius: np.ndarray
) -> cp.ndarray:
    """Find independent readout peaks inside a fixed anisotropic neighborhood.

    Parameters
    ----------
    points : cupy.ndarray
        Query centers in ZYX microns.
    trees : list of KDTree or None
        Readout peak trees in radius-normalized physical coordinates.
    radius : numpy.ndarray
        ZYX ellipsoid radii in microns.

    Returns
    -------
    cupy.ndarray
        Boolean evidence in readout by location order.
    """
    queries = cp.ascontiguousarray(points / cp.asarray(radius))
    return cp.stack(
        [
            tree.query(queries, k=1, distance_upper_bound=1.0)[0] <= 1.0
            if tree is not None
            else cp.zeros(len(points), dtype=bool)
            for tree in trees
        ]
    )


def withheld_sites(origins: cp.ndarray, support: cp.ndarray, bit: int) -> cp.ndarray:
    """Select three-bit-supported locations without the withheld readout.

    Parameters
    ----------
    origins : cupy.ndarray
        Bit mask identifying readouts with a peak rounded to each location.
    support : cupy.ndarray
        Boolean joint peak and positive-intensity evidence in readout by location order.
    bit : int
        Zero-based readout omitted from selection.
    """
    return (origins != (1 << bit)) & (support.sum(axis=0) - support[bit] >= 3)


def average_ranks(values: cp.ndarray) -> cp.ndarray:
    """Rank intensities, giving equal values their average one-based rank.

    Parameters
    ----------
    values : cupy.ndarray
        Withheld intensities at the fixed locations.
    """
    ordered = cp.sort(values)
    return (
        cp.searchsorted(ordered, values, side="left")
        + cp.searchsorted(ordered, values, side="right")
        + 1
    ) / 2.0


def rank_auc(ranks: cp.ndarray, predicted: cp.ndarray) -> float:
    """Measure withheld-intensity discrimination by predicted on-bit state.

    Parameters
    ----------
    ranks : cupy.ndarray
        Average one-based ranks of observed withheld intensities.
    predicted : cupy.ndarray
        Boolean on-bit predictions obtained without the withheld readout.
    """
    n_on = int(predicted.sum())
    n_off = predicted.size - n_on
    if not n_on or not n_off:
        return 0.5
    return float((ranks[predicted].sum() - n_on * (n_on + 1) / 2) / (n_on * n_off))


def leaveout_inputs(
    decoder: PixelDecoder,
    centers: list[cp.ndarray],
    trees: list[KDTree | None],
    radius: np.ndarray,
) -> list[tuple[cp.ndarray, cp.ndarray]]:
    """Prepare common evaluation sites and withheld intensity ranks.

    Parameters
    ----------
    decoder : PixelDecoder
        Decoder holding the registered, masked BZYX intensity array.
    centers : list of cupy.ndarray
        Registered U-FISH centers per readout in microns.
    trees : list of KDTree or None
        Readout peak trees in radius-normalized coordinates.
    radius : numpy.ndarray
        ZYX matching radii in microns.

    Returns
    -------
    list of tuple
        Histogram-prescaled traces from the other readouts, withheld raw
        intensity ranks for each omitted bit.
    """
    images = decoder._image_data
    spacing = np.asarray(decoder._datastore.voxel_size_zyx_um)
    shape = images.shape[1:]
    sites = []
    for points in centers:
        indices = cp.rint(points / cp.asarray(spacing)).astype(cp.int64)
        indices = indices[
            cp.all((indices >= 0) & (indices < cp.asarray(shape)), axis=1)
        ]
        sites.append(cp.unique(cp.ravel_multi_index(indices.T, shape)))
    locations = cp.unique(cp.concatenate(sites))
    origins = cp.zeros(len(locations), dtype=cp.uint32)
    for bit, indices in enumerate(sites):
        origins[cp.searchsorted(locations, indices)] |= 1 << bit
    indices = cp.column_stack(cp.unravel_index(locations, shape))
    support = bit_support(indices * cp.asarray(spacing), trees, radius)
    image_indices = indices if isinstance(images, cp.ndarray) else cp.asnumpy(indices)
    traces = cp.asarray(
        images[:, image_indices[:, 0], image_indices[:, 1], image_indices[:, 2]]
    )
    prescaled = (
        traces / cp.asarray(decoder._histogram_divisors, dtype=cp.float32)[:, None]
    )
    signal_support = support & (traces > 0)
    inputs = []
    for bit in range(len(centers)):
        active = np.arange(len(centers)) != bit
        # The omitted readout cannot create a site or contribute to eligibility.
        keep = withheld_sites(origins, signal_support, bit)
        assert keep.any(), f"No independent test locations for bit {bit + 1}"
        inputs.append(
            (
                prescaled[active][:, keep],
                average_ranks(traces[bit, keep]),
            )
        )
    return inputs


def evaluate(
    decoder: PixelDecoder,
    vectors: dict,
    validation: list[int],
    area: int,
    magnitude: float,
    expression: pd.Series,
) -> pd.DataFrame:
    """Test withheld bits and score blank-adjusted supported calls.

    Parameters
    ----------
    decoder : PixelDecoder
        Calibrated CoSiD decoder with fixed histogram divisors.
    vectors : dict
        Fitted readout divisors indexed by L2 and entropy coefficient.
    validation : list of int
        Held-out field indices.
    area : int
        Inclusive minimum component area in pixels.
    magnitude : float
        Final scaled L2 magnitude threshold.
    expression : pandas.Series
        Matched bulk measurements for independent reporting.
    """
    targets = pd.Index(decoder._gene_ids)
    matrix = decoder._codebook_matrix
    spacing = np.asarray(decoder._datastore.voxel_size_zyx_um)
    config = decoder._chromatic_affine_config
    radius = np.array(
        [
            spacing[0] * config.residual_threshold_z_spacing_fraction,
            config.residual_threshold_um,
            config.residual_threshold_um,
        ]
    )
    tables = {k: [] for k in vectors}
    scores = np.zeros((len(vectors), len(validation), matrix.shape[1]))
    predicted = np.zeros((len(vectors), matrix.shape[1]), dtype=np.int64)
    sites = np.zeros(matrix.shape[1], dtype=np.int64)
    for j, tile in enumerate(validation):
        decoder._tile_idx = tile
        decoder._load_bit_data()
        centers = readout_centers(decoder, tile)
        trees = [
            KDTree(points / cp.asarray(radius)) if len(points) else None
            for points in centers
        ]
        inputs = leaveout_inputs(decoder, centers, trees, radius)
        for bit, (traces, ranks) in enumerate(inputs):
            active = np.arange(matrix.shape[1]) != bit
            code = matrix[:, active].astype(np.float32)
            code /= np.linalg.norm(code, axis=1, keepdims=True)
            sites[bit] += len(ranks)
            for i, divisors in enumerate(vectors.values()):
                scaled = (
                    traces / cp.asarray(divisors[active], dtype=cp.float32)[:, None]
                )
                unit = scaled / cp.linalg.norm(scaled, axis=0)[None, :]
                _, nearest = decoder._calculate_distances(unit, code)
                on = cp.asarray(matrix[:, bit], dtype=bool)[nearest]
                predicted[i, bit] += int(on.sum())
                scores[i, j, bit] = rank_auc(ranks, on)
        del inputs, centers, traces, ranks, unit, scaled, on, nearest
        for pair, vector in vectors.items():
            decoder._cosine_divisors = vector
            decoder._decode_loaded_tile(
                magnitude_threshold=magnitude,
                distance_threshold=0.5176,
                minimum_pixels=area,
            )
            table = decoder.decoded_barcodes
            points = cp.asarray(table[LOCAL_COORDS].to_numpy()) * cp.asarray(spacing)
            observed = bit_support(points, trees, radius)
            ids = table.barcode_id.to_numpy(dtype=int) - 1
            expected = cp.asarray(matrix[ids].T, dtype=bool)
            frame = table[
                [
                    "gene_id",
                    "tile_idx",
                    *WORLD,
                    "area",
                    "distance_min",
                    "magnitude_mean",
                ]
            ].copy()
            frame["supported"] = cp.asnumpy((expected != observed).sum(axis=0) <= 1)
            tables[pair].append(frame)
            del table, points, observed, expected
        del trees
        decoder._cleanup()

    rows = []
    for i, pair in enumerate(vectors):
        by_tile = scores[i].mean(axis=1)
        row = {
            "l2": pair[0],
            "entropy": pair[1],
            "auc": by_tile.mean(),
            "se": by_tile.std(ddof=1) / np.sqrt(len(validation)),
            "variable": ((predicted[i] > 0) & (predicted[i] < sites)).all(),
        }
        collapsed = retained(
            decoder, pd.concat(tables.pop(pair), ignore_index=True), True, True
        )
        decoder._filter_all_barcodes_blank_fraction(target_gross_misid_rate=0.05)
        for prefix, table in [
            ("collapsed_", collapsed),
            ("", decoder._df_filtered_barcodes),
        ]:
            calls = table.gene_id.value_counts().reindex(targets, fill_value=0)
            result = metrics(calls, expression)
            supported = table.loc[table.supported, "gene_id"]
            blank = supported.str.lower().str.startswith("blank").sum()
            factor = len(targets) / targets.str.lower().str.startswith("blank").sum()
            row[prefix + "supported_estimated_true"] = len(supported) - blank * factor
            row[prefix + "fdr_percent"] = result["estimated_fdr_percentage"]
        row["pearson_r"] = result["pearson_r"]
        rows.append(row)
    return pd.DataFrame(rows)


def select(table: pd.DataFrame) -> None:
    """Mark the best supported yield within one standard error of best AUC.

    Parameters
    ----------
    table : pandas.DataFrame
        Validation statistics for every fitted pair, updated in place.
    """
    valid = table[table.variable]
    if valid.empty:
        raise ValueError("No combination predicted both states for every bit.")
    best = valid.loc[valid.auc.idxmax()]
    table["auc_eligible"] = (table.variable & (table.auc >= best.auc - best.se)).astype(
        int
    )
    table["selected"] = 0
    for stage in ("collapsed_", ""):
        feasible = table[(table.auc_eligible == 1) & (table[stage + "fdr_percent"] < 5)]
        if not feasible.empty:
            chosen = feasible.sort_values(
                [stage + "supported_estimated_true", "auc"], ascending=False
            ).index[0]
            table.loc[chosen, "selected"] = 1
            return
    raise ValueError("No eligible combination reached the FDR target.")


def search(sample: str, output: Path, bulk: Path, area: int) -> None:
    """Calibrate once and evaluate the optional penalty grid.

    Parameters
    ----------
    sample : str
        Acquisition key in FIELDS.
    output : Path
        Directory containing the preprocessed datastore.
    bulk : Path
        Independent sequencing reference.
    area : int
        Inclusive minimum component area in validation.
    """
    ds = istDatastore(resolve_datastore_path(output), validate=False)
    check_fields(ds, sample)
    training, validation = FIELDS[sample]
    expression = reference(bulk, pd.Index(ds.load_codebook_parsed()[0]))
    previous = ds.load_chromatic_affine_transforms_zyx_um()
    try:
        ds.save_chromatic_affine_transforms_zyx_um({})
        control = (0.01, 2.0) if sample == "culture" else (0.002, 1.0)
        decoder = make_decoder(ds, sample, "cosid", f"control-{sample}", control)
        magnitude = fit(decoder, sample, area)
        with _gpu_memory_budget(0):
            vectors = train(decoder, training)
            table = evaluate(decoder, vectors, validation, area, magnitude, expression)
    finally:
        ds.save_chromatic_affine_transforms_zyx_um(previous)
    select(table)
    directory = output / f"area{area}"
    directory.mkdir(exist_ok=True)
    table.to_csv(directory / "penalties.tsv", sep="\t", index=False)
    grid(directory / "penalties.tsv", directory / "optimization.png")
    print(table[table.selected == 1].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=FIELDS)
    parser.add_argument("output", type=Path)
    parser.add_argument("bulk", type=Path)
    parser.add_argument("--area", type=int, choices=[2, 3], default=3)
    args = parser.parse_args()
    search(args.sample, args.output, args.bulk, args.area)
