"""Fit and decode 4T1 and Zhuang FOVs for a component mean-distance sweep."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ist3d import istDatastore, istDecode
from ist3d.utils.cosine import CosineOptimizationConfig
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


def selected_penalties(path: Path) -> dict[int, CosineOptimizationConfig]:
    """Read the single held-out CoSiD selection for each spot area.

    Parameters
    ----------
    path : Path
        Specimen's validation table written by penalties.py.
    """
    table = pd.read_csv(path, sep="\t")
    selected = table.loc[table.selected == 1]
    if sorted(selected.area) != [2, 3]:
        raise ValueError("Expected one CoSiD penalty pair per spot area.")
    return {
        row.area: CosineOptimizationConfig(
            penalty_l2=row.l2, penalty_entropy=row.entropy
        )
        for row in selected.itertuples()
    }


def run(sample: str, output: Path, method: str) -> None:
    """Fit each selected normalization and decode both component areas.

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
    configs = (
        selected_penalties(output / "penalties.tsv")
        if method == "cosid"
        else {3: None, 2: None}
    )
    previous = ds.load_chromatic_affine_transforms_zyx_um()
    try:
        for area in (3, 2):
            key = f"{method}-{area}px"
            decoder = istDecode(
                ds,
                merfish_bits=ds.num_bits,
                decoder=method,
                decode_run_key=key,
                cosine_config=configs[area],
            )
            if area == 3 or configs[2] != configs[3]:
                ds.save_chromatic_affine_transforms_zyx_um({})
                decoder.optimize_normalization_by_decoding(
                    tile_indices=training, estimate_chromatic_affines=True
                )
            else:
                # Spot area only affects the final decode. Reuse identical fits.
                scale, background, metadata = ds.load_decode_normalization_vectors(
                    f"{method}-3px", method
                )
                ds.save_decode_normalization_vectors(
                    key, method, scale, background, metadata=metadata
                )
            (output / f"{key}-chromatic.json").write_text(
                json.dumps(ds.load_chromatic_affine_transforms_zyx_um())
            )
            decoder.decode_all_tiles(assign_to_cells=False, minimum_pixels=area)
    finally:
        ds.save_chromatic_affine_transforms_zyx_um(previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=FIELDS)
    parser.add_argument("output", type=Path)
    parser.add_argument("method", choices=("iterative", "cosid"))
    args = parser.parse_args()
    run(args.sample, args.output, args.method)
