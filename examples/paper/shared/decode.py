"""Fit and decode 4T1 and Zhuang FOVs for a component mean-distance sweep."""

import argparse
import json
from inspect import signature
from pathlib import Path

import cupy as cp
import numpy as np
from cucim.skimage.measure import label

from ist3d import istDatastore
from ist3d.decoding._iterative import _IterativeDecoder
from ist3d.PixelDecoder import CosineOptimizationConfig, PixelDecoder
from ist3d.utils.dataio import resolve_datastore_path

# Field indices from the comparison, in fitting and independent validation order.
FIELDS = {
    "culture": ([2, 11, 3, 10, 0], [4, 7, 5, 14, 12]),
    "tissue": ([45, 11, 18, 10, 23], [28, 4, 36, 34, 27]),
    "zhuang": (
        [
            189,
            420,
            2,
            447,
            62,
            159,
            319,
            20,
            177,
            125,
            286,
            392,
            257,
            61,
            33,
            167,
            276,
            440,
            222,
            251,
        ],
        [
            105,
            21,
            366,
            172,
            293,
            229,
            42,
            364,
            183,
            154,
            282,
            65,
            212,
            115,
            153,
            428,
            14,
            301,
            49,
            96,
        ],
    ),
}
PENALTIES = {"culture": (0.001, 1.0), "tissue": (0.01, 0.1), "zhuang": (0.001, 0.01)}


class IterativeDistances(_IterativeDecoder):
    """Record unrounded assignment distances for the component mean only."""

    def _calculate_distances(
        self, pixel_traces: cp.ndarray, codebook_matrix: cp.ndarray, gpu_id: int = 0
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Collect one distance plane before the diagnostic image is rounded.

        Parameters
        ----------
        pixel_traces : cupy.ndarray
            Unit-normalized bit traces in the current plane.
        codebook_matrix : cupy.ndarray
            Unit codewords in target order.
        gpu_id : int, default 0
            Local CUDA device index.
        """
        distance, index = super()._calculate_distances(
            pixel_traces, codebook_matrix, gpu_id
        )
        if hasattr(self, "planes"):
            self.planes.append(cp.asnumpy(distance))
        return distance, index

    def measure(self, tile: int, area: int, magnitude: tuple[float, float]) -> None:
        """Annotate the native iterative components without modifying assignments.

        Parameters
        ----------
        tile : int
            Zero-based datastore tile index.
        area : int
            Minimum number of connected pixels in XY.
        magnitude : tuple of float
            Inclusive decoder magnitude bounds.
        """
        self.planes = []
        result = self.decode_one_tile(
            tile,
            minimum_pixels=area,
            magnitude_threshold=magnitude,
            return_results=True,
        )
        stored, assignments = result[-2:]
        # The iterative table stores only the minimum. Follow the native label order.
        maximum = signature(self._extract_barcodes).parameters["maximum_pixels"].default
        means, areas = [], []
        for plane, image, distance in zip(
            assignments, stored, self.planes, strict=True
        ):
            ids = cp.asnumpy(
                label(cp.asarray(plane), background=-1, connectivity=2)
            ).ravel()
            sizes = np.bincount(ids)
            smallest = np.full(len(sizes), np.inf)
            np.minimum.at(smallest, ids, image.ravel())
            keep = (
                (sizes >= area)
                & (sizes <= maximum)
                & (smallest <= self._transcript_distance_threshold)
            )
            keep[0] = False
            areas.append(sizes[keep])
            means.append(np.bincount(ids, weights=distance.ravel())[keep] / sizes[keep])
        del self.planes
        np.testing.assert_array_equal(np.concatenate(areas), self._df_barcodes.area)
        self._df_barcodes["distance_mean"] = np.concatenate(means)


def make_decoder(
    ds: istDatastore,
    sample: str,
    method: str,
    key: str,
    penalties: tuple[float, float],
) -> PixelDecoder:
    """Build a decoder for one named run.

    Parameters
    ----------
    ds : istDatastore
        Preprocessed acquisition.
    sample : str
        Culture, tissue or Zhuang profile.
    method : str
        Iterative or CoSiD decoding.
    key : str
        Datastore run key.
    penalties : tuple of float
        CoSiD L2 and entropy coefficients.
    """
    cls = IterativeDistances if method == "iterative" else PixelDecoder
    options = {}
    if method == "iterative":
        options["normalization_features"] = "cells" if sample == "zhuang" else "all"
    else:
        options["cosine_config"] = CosineOptimizationConfig(
            penalty_l2=penalties[0],
            penalty_entropy=penalties[1],
            magnitude_threshold=0.25 if sample == "zhuang" else 1.0,
        )
    return cls(
        ds,
        merfish_bits=ds.num_bits,
        decoder=method,
        decode_run_key=key,
        decode_mode="2d",
        estimate_chromatic_affines=True,
        **options,
    )


def fit(decoder: PixelDecoder, sample: str, area: int) -> float | tuple[float, float]:
    """Fit on the screened training fields and return the final magnitude gate.

    Parameters
    ----------
    decoder : PixelDecoder
        Named run initialized with the dataset settings.
    sample : str
        Dataset key in FIELDS.
    area : int
        Minimum component area used in iterative optimization and prediction.
    """
    training = FIELDS[sample][0]
    iterative = decoder.decoder == "iterative"
    magnitude = (
        (0.25 if sample == "zhuang" else 0.7, 10.0)
        if iterative
        else (0.25 if sample == "zhuang" else 0.75)
    )
    options = (
        {"minimum_pixels": area, "magnitude_threshold": magnitude} if iterative else {}
    )
    decoder.optimize_normalization_by_decoding(
        n_random_tiles=len(training),
        tile_indices=training,
        n_iterations=3 if iterative else 10,
        **options,
    )
    return magnitude


def run_key(sample: str, method: str, area: int) -> str:
    """Name a set of local calls for the measurement and plotting steps.

    Parameters
    ----------
    sample : str
        Acquisition key in FIELDS.
    method : str
        Iterative or CoSiD decoder.
    area : int
        Minimum XY component size.
    """
    if sample == "zhuang":
        suffix = "fitmag0.25-mag0.25" if method == "cosid" else "mag0.25"
        return f"zhuang-{method}-area{area}-xy-rlgc-{suffix}"
    return f"ist3d-4t1-{sample}-{method}-area-{area}"


def check_fields(ds: istDatastore, sample: str) -> list[int]:
    """Check the fitting and validation fields against the fiducial signal screen.

    Parameters
    ----------
    ds : istDatastore
        Preprocessed datastore with the illumination estimate.
    sample : str
        Acquisition key in FIELDS.
    """
    training, validation = FIELDS[sample]
    eligible = [
        ds.tile_ids.index(t)
        for t in json.loads(ds.shading_flatfield_tile_ids_path().read_text())
    ]
    if not set(training + validation).issubset(eligible):
        raise ValueError(
            "The comparison fields did not pass the fiducial signal screen."
        )
    if sample == "zhuang" and not ds.datastore_state["SegmentedCells"]:
        raise ValueError("Run Zhuang Cellpose segmentation before normalization.")
    return eligible


def run(sample: str, output: Path, method: str, area: int) -> None:
    """Decode fields serially, preserving separate profiles and the shared calibration.

    Parameters
    ----------
    sample : str
        Acquisition key in FIELDS.
    output : Path
        Directory containing the preprocessed datastore.
    method : str
        Name of the decoder to fit.
    area : int
        Inclusive minimum XY component size.
    """
    ds = istDatastore(resolve_datastore_path(output), validate=False)
    eligible = check_fields(ds, sample)
    training, validation = FIELDS[sample]
    (output / "fields.json").write_text(
        json.dumps(
            {"eligible": eligible, "training": training, "validation": validation}
        )
    )
    key = run_key(sample, method, area)
    previous = ds.load_chromatic_affine_transforms_zyx_um()
    try:
        ds.save_chromatic_affine_transforms_zyx_um({})
        decoder = make_decoder(ds, sample, method, key, PENALTIES[sample])
        magnitude = fit(decoder, sample, area)
        (output / f"{key}-chromatic.json").write_text(
            json.dumps(ds.load_chromatic_affine_transforms_zyx_um())
        )
        if method == "cosid":
            decoder.decode_all_tiles(
                assign_to_cells=False,
                minimum_pixels=area,
                magnitude_threshold=magnitude,
            )
            return
        for tile in range(ds.num_tiles):
            decoder.measure(tile, area, magnitude)
            ds.save_local_decoded_spots(
                decoder.decoded_barcodes, tile, decode_run_key=key
            )
            decoder._cleanup()
        decoder.optimize_filtering(assign_to_cells=False)
    finally:
        ds.save_chromatic_affine_transforms_zyx_um(previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=FIELDS)
    parser.add_argument("output", type=Path)
    parser.add_argument("method", choices=("iterative", "cosid"))
    parser.add_argument("--area", type=int, choices=(2, 3), default=3)
    args = parser.parse_args()
    run(args.sample, args.output, args.method, args.area)
