"""Run the pinned Serval CoSiD decoder one plane at a time."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import tifffile
from published_cosine import PublishedCosineOptimizedPixelDecoder
from serval.codebook import Codebook
from serval.decode.pixel import CosineOptimizedPixelDecoder, NearestNeigbourPixelDecoder
from serval.decode.utils import get_imgs_hist, get_init_scaling_factors
from serval.image import ImageStack
from serval.io.merlin import MerlinDataset
from serval.pipeline import SerialDecodingPipeline
from serval.transform import (
    ChromaticCorrectionImageTransform,
    DeconvoleImageTransform,
    FiducialAlignmentImageTransform,
    HighPassImageTransform,
    LowPassImageTransform,
)
from skimage.transform import SimilarityTransform


def read_4t1(source: Path, output: Path, tissue: bool) -> MerlinDataset:
    """Adapt released target names to Serval's MERlin reader.

    Parameters
    ----------
    source : Path
        Extracted 4T1 release.
    output : Path
        Directory for the Serval codebook and spots.
    tissue : bool
        Use the nested tissue TIFF directory.
    """
    name = "codebook.csv" if tissue else "codebook_0_C1E1_codebook.csv"
    book = pd.read_csv(source / name).rename(columns={"gene_name": "name"})
    path = output / "codebook.csv"
    book[["name", *book.filter(regex=r"^RS\d+$").columns]].to_csv(path, index=False)
    images = (
        source / "MERFISH_Tissue_raw_unaligned_images/merlin_data" if tissue else source
    )
    return MerlinDataset(path, source / "dataorganization.csv", images)


def plane(dataset: MerlinDataset, fov: int, z: int) -> ImageStack:
    """Map only the selected interleaved pages in a 4T1 field.

    Parameters
    ----------
    dataset : MerlinDataset
        Serval dataset with readout-to-page mappings.
    fov : int
        Native field index.
    z : int
        Zero-based axial plane.
    """
    org = dataset.data_org
    images = []
    for row in org.df.itertuples():
        path = org.img_dir / f"merFISH_merged_{row.img_idx + 1:02d}_{fov:03d}.tiff"
        images.append(tifffile.memmap(path, mode="r")[row.frame[row.z_idx[z]]])
    return ImageStack(np.stack(images), fov=fov, z=z)


def simulation(source: Path) -> tuple:
    """Reorder the two StatPhysBio readouts per round into codebook order.

    Parameters
    ----------
    source : Path
        Single spacing directory in the simulation release.
    """
    book = Codebook(pd.read_csv(source / "codebook.csv", index_col="gene_id"))
    bits = pd.read_csv(source / "bit_order.csv")[["Red", "Yellow"]].to_numpy(int)
    nz = int(pd.read_csv(source / "scan_metadata.csv").iloc[0]["planes per bit"])
    raw = tifffile.imread(source / "aligned_1.tiff")
    data = raw.reshape(8, 3, nz, *raw.shape[-2:])
    if not np.all(data[:, 2] == data[0, 2]):
        raise ValueError("Expected the aligned simulation fiducials.")
    images = data[:, :2].reshape(16, nz, *raw.shape[-2:])[np.argsort(bits.ravel())]
    return book, images


def fishsim_field(source: Path) -> tuple:
    """Read a single FISHsim field as bits, Z, Y, X.

    Parameters
    ----------
    source : pathlib.Path
        Field containing the simulated TIFF in acquisition bit order.
    """
    config = source.parent / "config"
    bits = pd.read_csv(config / "data_org.tsv", sep="\t").sort_values("bit_number")
    table = pd.read_csv(config / "codebook.tsv", sep="\t", index_col="target")
    raw = tifffile.imread(source / "spot_img.tif")
    if raw.ndim != 3 or raw.shape[0] != len(bits):
        raise ValueError("Expected a single YX plane per FISHsim bit.")
    return Codebook(table[bits.bit_id]), raw[:, None]


def run(sample: str, source: Path, output: Path, published: bool, profile: str) -> None:
    """Fit native transforms and decode one experimental sample or simulation.

    Parameters
    ----------
    sample : str
        Culture, tissue, Zhuang, StatPhysBio simulation or FISHsim.
    source : Path
        Original images and released tables.
    output : Path
        Working directory shared with the ist3d example.
    published : bool
        Use the comparison's corrected objective instead of the upstream solver.
    profile : str
        Simulation profile. Experimental runs use the corresponding paper settings.
    """
    cv2.setNumThreads(1)
    np.random.seed(0)
    random.seed(0)
    simulated = sample in ("simulation", "fishsim")
    if not simulated:
        profile = "culture" if sample == "culture" else "tissue"
    folder = output / ("serval" if published else "serval-upstream")
    if simulated:
        folder /= profile
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    transforms = []
    if simulated:
        book, images = (
            fishsim_field(source) if sample == "fishsim" else simulation(source)
        )
        fields = training = [0]
        nz = images.shape[1]
    else:
        if sample == "zhuang":
            info = json.loads((output / "fields.json").read_text())
            fields, training = info["eligible"], info["training"]
            root = source / "additional_files"
            table = (
                pd.read_csv(root / "codebook.csv").drop(columns="id").set_index("name")
            )
            book = Codebook(table.rename(index={"1-Mar": "March1"}))
            org = (
                pd.read_csv(root / "data_organization_raw.csv", encoding="latin1")
                .set_index("readoutName")
                .loc[table.columns]
            )
            starts = org.frames.str.extract(r"\[(\d+):")[0].to_numpy(int)
            nz = 7
            colors = dict(enumerate(org["color (nm)"].astype(int)))
            rounds = {i: i // 2 for i in range(len(starts))}
            shifts = {
                f: [SimilarityTransform() for _ in range(len(starts) // 2)]
                for f in fields
            }
        else:
            dataset = read_4t1(source, folder, sample == "tissue")
            book, org = dataset.codebook, dataset.data_org
            fields = training = org.fovs
            nz = org.num_z_slices
            colors, rounds = org.bit_to_color_map, org.bit_to_round_map
            shifts = {}
            for f in fields:
                image = ImageStack(dataset.get_fiducial_image_stack(f), fov=f)
                shifts[f] = FiducialAlignmentImageTransform.get_fiducial_transforms(
                    image, sigma=3
                )
        chromatic = ChromaticCorrectionImageTransform(
            colors, min_area=5, filter_outliers=True
        )
        transforms.append(FiducialAlignmentImageTransform(rounds, shifts, chromatic))
    transforms.extend(
        [
            HighPassImageTransform(sigma=2),
            DeconvoleImageTransform(filter_size=9, num_iters=10, sigma=1.2),
            LowPassImageTransform(sigma=1.0),
        ]
    )

    def read(fov: int, z: int) -> ImageStack:
        """Read a raw plane in barcode order.

        Parameters
        ----------
        fov : int
            Zero-based field index.
        z : int
            Zero-based axial index.
        """
        if simulated:
            data = images[:, z]
        elif sample == "zhuang":
            path = source / "mouse1_sample1_raw" / f"aligned_images{fov}.tif"
            data = tifffile.imread(path, key=(starts + z).tolist(), maxworkers=1)
        else:
            return plane(dataset, fov, z)
        return ImageStack(np.ascontiguousarray(data), fov=fov, z=z)

    options = {}
    if profile != "default":
        hist = sum(
            get_imgs_hist(read(f, z), transforms) for f in fields for z in range(nz)
        )
        l2, entropy = {
            "synthetic": (0.001, 0.01),
            "culture": (0.01, 2.0),
            "tissue": (0.002, 1.0),
        }[profile]
        options = {
            "pre_scaling_factors": get_init_scaling_factors(hist),
            "min_area": 2 if profile == "synthetic" else 5,
            "max_area": 12,
            "penalty_l2": l2,
            "penalty_entropy": entropy,
        }
        if profile != "synthetic":
            options["max_size"] = 100000
    cls = (
        PublishedCosineOptimizedPixelDecoder
        if published
        else CosineOptimizedPixelDecoder
    )
    # The FISHsim synthetic benchmark uses a distinct nearest-neighbor cutoff.
    nearest = (
        NearestNeigbourPixelDecoder(book, max_dist=0.5167, min_norm=1)
        if sample == "fishsim"
        else NearestNeigbourPixelDecoder(book)
    )
    decoder = cls(book, nearest, **options)
    pipeline = SerialDecodingPipeline(decoder, transforms)
    rng = np.random.default_rng(0)
    schedule = {
        f: np.concatenate([rng.permutation(nz) for _ in range((10 + nz - 1) // nz)])
        for f in training
    }
    for iteration in range(10):
        if decoder.converged:
            break
        batch = (
            [(0, z) for z in range(nz)]
            if simulated
            else [(f, int(schedule[f][iteration])) for f in training]
        )
        if not simulated:
            offsets = []
            for f, z in batch:
                raw = read(f, z)
                prediction = pipeline.predict([raw])[0]
                local = transforms[0].get_local_update_params(prediction, raw)
                offsets.append({k: np.asarray(v) for k, v in local.items()})
                del raw, prediction, local
            correction = chromatic.get_update_params(offsets)
            if correction.keys() != chromatic.params.keys():
                raise ValueError(
                    "Insufficient cross-channel spots for the Serval chromatic fit. "
                    "Use the full sample for training."
                )
            chromatic.params = correction
            del offsets
        traces = []
        for f, z in batch:
            if not simulated:
                random.seed(f"0:{iteration + 1}:{f}:{z}")
            transformed = pipeline.transform([read(f, z)])[0]
            traces.append(
                [np.asarray(x) for x in decoder.get_local_update_params(transformed)]
            )
            del transformed
        decoder.params = decoder.get_update_params(traces)
        del traces
        print(f"Serval fit iteration {iteration + 1}", flush=True)
    np.savetxt(folder / "scaling.txt", decoder.scaling_factors)
    if profile in ("tissue", "culture"):
        pipeline.img_transforms[-1] = LowPassImageTransform(sigma=0.6)
    for f in fields:
        spots = [
            pipeline.predict([read(f, z)])[0].spots.assign(fov=f, z=z)
            for z in range(nz)
        ]
        pd.concat(spots, ignore_index=True).to_csv(
            folder / f"fov_{f:03d}_spots.csv.gz", index=False
        )
        print(f"Decoded field {f}", flush=True)
    if sample == "simulation":
        (folder / "seconds.txt").write_text(f"{perf_counter() - start}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sample", choices=["culture", "tissue", "zhuang", "simulation", "fishsim"]
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--published",
        action="store_true",
        help="Use the corrected comparison objective.",
    )
    parser.add_argument(
        "--profile",
        choices=["default", "synthetic", "culture"],
        default="synthetic",
        help="Simulation only.",
    )
    args = parser.parse_args()
    run(args.sample, args.source, args.output, args.published, args.profile)
