"""Calibrate single-plane FISHsim readouts for decoding and U-FISH training."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import yaml


def readouts(folder: Path) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Load the bit table, calibrated uint16 images in bit-Y-X order and gain.

    Parameters
    ----------
    folder : Path
        Simulation field containing spot_img.tif.
    """
    config = folder.parent / "config"
    settings = config / "runs" / "paper" / f"{folder.name}.yaml"
    camera = yaml.safe_load(settings.read_text())["camera"]
    bits = pd.read_csv(config / "data_org.tsv", sep="\t").sort_values("bit_number")
    raw = tifffile.imread(folder / "spot_img.tif")
    if raw.ndim != 3 or raw.shape[0] != len(bits):
        raise ValueError("Expected one YX plane per bit in FISHsim order.")

    # Apply the decimal gain exactly, with a wider integer for the product.
    gain = Fraction(str(camera["gain"]))
    counts = raw.astype(np.int32) - camera["bias"]
    counts *= gain.numerator
    counts //= gain.denominator
    return bits, counts.clip(0, 65535).astype(np.uint16), camera["gain"]
