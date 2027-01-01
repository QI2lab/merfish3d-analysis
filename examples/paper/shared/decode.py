"""Fit and decode 4T1 and Zhuang FOVs for a component mean-distance sweep."""

import argparse
import json
from pathlib import Path

from ist3d import istDatastore, istDecode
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


def fit(ds: istDatastore, sample: str, method: str) -> None:
    """Fit normalization and chromatic transforms on the manuscript training fields.

    Parameters
    ----------
    ds : istDatastore
        Registered acquisition with independent readout channels.
    sample : str
        Acquisition key in FIELDS.
    method : str
        Iterative or CoSiD normalization.
    """
    training = FIELDS[sample][0]
    decoder = istDecode(
        ds,
        merfish_bits=ds.num_bits,
        decoder=method,
        decode_run_key=method,
        estimate_chromatic_affines=True,
    )
    decoder.optimize_normalization_by_decoding(
        n_random_tiles=len(training), tile_indices=training
    )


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
    eligible = [ds.tile_ids.index(tile) for tile in ds.flatfield_tile_ids]
    if not set(training + validation).issubset(eligible):
        raise ValueError(
            "The comparison fields did not pass the fiducial signal screen."
        )
    return eligible


def decode_area(ds: istDatastore, method: str, area: int = 3) -> None:
    """Decode a named area comparison using the method's common fit.

    Parameters
    ----------
    ds : istDatastore
        Registered acquisition with this method's chromatic correction active.
    method : str
        Iterative or CoSiD normalization.
    area : int, default 3
        Inclusive minimum connected component area in XY pixels.
    """
    key = f"{method}-{area}px"
    scale, background, metadata = ds.load_decode_normalization_vectors(method, method)
    ds.save_decode_normalization_vectors(
        key, method, scale, background, decode_mode="2d", metadata=metadata
    )
    decoder = istDecode(
        ds, merfish_bits=ds.num_bits, decoder=method, decode_run_key=key
    )
    decoder.decode_all_tiles(assign_to_cells=False, minimum_pixels=area)


def run(sample: str, output: Path, method: str) -> None:
    """Fit once and decode both component areas under the same calibration.

    Parameters
    ----------
    sample : str
        Acquisition key in FIELDS.
    output : Path
        Directory containing the preprocessed datastore.
    method : str
        Name of the decoder to fit.
    """
    ds = istDatastore(resolve_datastore_path(output))
    eligible = check_fields(ds, sample)
    training, validation = FIELDS[sample]
    (output / "fields.json").write_text(
        json.dumps(
            {"eligible": eligible, "training": training, "validation": validation}
        )
    )
    previous = ds.load_chromatic_affine_transforms_zyx_um()
    try:
        ds.save_chromatic_affine_transforms_zyx_um({})
        fit(ds, sample, method)
        (output / f"{method}-chromatic.json").write_text(
            json.dumps(ds.load_chromatic_affine_transforms_zyx_um())
        )
        for area in (3, 2):
            decode_area(ds, method, area)
    finally:
        ds.save_chromatic_affine_transforms_zyx_um(previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=FIELDS)
    parser.add_argument("output", type=Path)
    parser.add_argument("method", choices=("iterative", "cosid"))
    args = parser.parse_args()
    run(args.sample, args.output, args.method)
