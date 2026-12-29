"""Convert Zhuang MERFISH MOP data to qi2labdatastore.

Data found here: https://download.brainimagelibrary.org/cf/1c/cf1c1a431ef8d021/

Download the "additional_files", "mouse1_sample1_raw", and
optional deposited codewords for mouse1_sample1.

Contributor: Shepherd.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from natsort import natsorted
from psfmodels import make_psf
from tifffile import TiffFile, imread
from tqdm import tqdm

from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.imageprocessing import estimate_and_apply_illumination

app = typer.Typer(pretty_exceptions_enable=False)


def convert_data(
    root_path: Path,
    channel_names: list[str] | None = None,
    output_path: Path | None = None,
    codebook_path: Path | None = None,
    max_flatfield_images: int = 100,
) -> None:
    """Convert Zhuang images and apply qi2lab channel illumination correction.

    Parameters
    ----------
    root_path : Path
        path to dataset
    channel_names : list[str], default ["alexa488", "cy5", "alexa750"]
        name of dye molecules used in ascending order of wavelength
    output_path : Optional[Path], default None
        path to output datastore. Default of `None` writes
        ``root_path.parents[1] / "qi2labdatastore"``.
    codebook_path : Optional[Path], default None
        path to codebook. Default of `None` uses
        ``root_path / "additional_files" / "codebook.csv"``.
    max_flatfield_images : int, default 100
        Maximum number of distinct tiles randomly sampled per channel from all
        tiles with round-1 fiducial signal, as in the qi2lab CLI. Eligible IDs
        are saved in ``flatfield_tile_ids.json`` in the datastore. Estimated CYX
        flatfields are saved beside an explicit output datastore, or in the
        acquisition directory when using the default location.
    """
    if max_flatfield_images < 1:
        raise ValueError("max_flatfield_images must be at least 1.")

    # codebook
    if channel_names is None:
        channel_names = ["alexa488", "cy5", "alexa750"]
    if codebook_path is None:
        codebook_path = root_path / Path("additional_files") / Path("codebook.csv")
    codebook = pd.read_csv(codebook_path)
    codebook.drop(columns=["id"], inplace=True)
    codebook.rename(columns={"name": "gene_id"}, inplace=True)
    # Identify "RS" columns and rename them to "bitXX"
    rs_columns = [col for col in codebook.columns if col.startswith("RS")]
    bit_mapping = {
        rs_columns[i]: f"bit{str(i + 1).zfill(2)}" for i in range(len(rs_columns))
    }
    codebook.rename(columns=bit_mapping, inplace=True)

    # The BIL stack includes 16 sequential FISH channels outside the codebook.
    aligned = len(rs_columns) == 22
    if aligned:
        metadata = root_path / "additional_files"
        org = pd.read_csv(
            metadata / "data_organization_raw.csv", encoding="latin1"
        ).set_index("readoutName")
        rows = org.loc[[*rs_columns, "polyT"]]
        first_pages = rows.frames.str.extract(r"\[(\d+):")[0].to_numpy(dtype=int)
        colors = rows["color (nm)"].to_numpy(dtype=int)[:-1]
        xy = json.loads((metadata / "microscope.json").read_text())["microns_per_pixel"]
        codebook["gene_id"] = codebook.gene_id.replace({"1-Mar": "March1"})
    else:
        # Stacks exported in acquisition order have alternating 650/750 nm bits.
        colors = np.tile([650, 750], len(rs_columns) // 2)
        xy = 0.108
    pairs = colors.reshape(-1, 2)
    if not np.all(np.sort(pairs, axis=1) == [650, 750]):
        raise ValueError("Each round needs one 650 nm and one 750 nm readout.")
    rounds = np.arange(len(pairs))
    experiment_order = np.column_stack(
        (rounds + 1, 2 * rounds[:, None] + np.argsort(pairs, axis=1) + 1)
    )

    # wavelengths from metadata and paper
    # https://www.nature.com/articles/s41586-021-03705-x
    wavelengths_um = np.zeros((3, 2))
    wavelengths_um[0, :] = [0.488, 0.520]
    wavelengths_um[1, :] = [0.650, 0.690]
    wavelengths_um[2, :] = [0.750, 0.790]

    # voxel size from metadata and paper
    # https://www.nature.com/articles/s41586-021-03705-x
    voxel_zyx_um = [1.5, xy, xy]

    # NA and RI from metadata and paper
    # https://www.nature.com/articles/s41586-021-03705-x
    na = 1.45
    ri = 1.51

    # gain and offset based on camera model (orca flash v3)
    # https://www.hamamatsu.com/content/dam/hamamatsu-photonics/sites/static/sys/en/manual/C13440-20CU_IM_En.pdf
    e_per_ADU = 0.46  # from hamamatsu manual
    offset = 100.0  # from hamamats manual

    # stage positions from metadata
    stage_position_path = (
        root_path
        / Path("additional_files")
        / Path("fov_positions")
        / Path("mouse1_sample1.txt")
    )
    stage_position_df = pd.read_csv(stage_position_path, header=None)
    stage_positions = stage_position_df.values

    # num tiles back on number of stage positions
    num_tiles = stage_positions.shape[0]

    # generate 2D PSFs for each channel from metadata
    psfs = []
    for psf_idx in range(3):
        psf = make_psf(
            z=1,
            nx=51,
            dxy=voxel_zyx_um[1],
            NA=na,
            ni=ri,
            wvl=wavelengths_um[psf_idx, 1],
        )
        psf = psf / np.sum(psf)
        psfs.append(psf)
    psfs = np.asarray(psfs, dtype=np.float32)

    # initialize datastore
    if output_path is None:
        datastore_path = root_path.parents[1] / Path("qi2labdatastore")
    else:
        datastore_path = output_path

    # setup global datastore properties
    datastore = qi2labDataStore(datastore_path)
    datastore.num_rounds = len(rounds)
    datastore.codebook = codebook
    datastore.channels_in_data = channel_names
    datastore.experiment_order = experiment_order
    datastore.num_tiles = num_tiles
    # Required throughout this workflow: Z planes are spaced 1.5 microns apart.
    datastore.microscope_type = "2D"
    datastore.camera_model = "zhuang_orcav3"
    datastore.tile_overlap = 1 - 200 / (2048 * xy) if aligned else 0.2
    datastore.e_per_ADU = e_per_ADU
    datastore.na = na
    datastore.ri = ri
    datastore.binning = 1
    datastore.noise_map = offset * (np.ones((2048, 2048), dtype=np.float32))
    datastore.voxel_size_zyx_um = voxel_zyx_um
    datastore.channel_psfs = psfs

    # Update datastore state to note that calibrations are done
    datastore_state = datastore.datastore_state.copy()
    datastore_state.update({"Calibrations": True, "Corrected": False})
    datastore.datastore_state = datastore_state

    # generate natural sorted list of raw data files
    raw_images_files_path = root_path / Path("mouse1_sample1_raw")
    raw_image_files = natsorted(list(raw_images_files_path.glob("*.tif")))

    if len(raw_image_files) != num_tiles:
        raise ValueError("TIFF count differs from the stage position count.")
    camera = np.eye(4, dtype=np.float32)
    if aligned:
        camera[1, 1] = camera[2, 2] = xy / datastore.voxel_size_zyx_um[-1]

    for tile, path in enumerate(tqdm(raw_image_files, desc="tile")):
        if aligned:
            if path.name != f"aligned_images{tile}.tif":
                raise ValueError(f"Unexpected FOV order at {path}")
            # The distributed images are already oriented. Read only polyT and the panel.
            with TiffFile(path) as tif:
                pages = first_pages[:, None] + np.arange(7)
                raw = tif.asarray(key=pages.ravel().tolist(), maxworkers=4)
                raw = raw.reshape(len(pages), 7, *raw.shape[-2:])
            origin = np.linalg.solve(
                camera[:3, :3], np.r_[0.0, stage_positions[tile, ::-1]]
            )
        else:
            raw = imread(path).swapaxes(-1, -2)
            origin = stage_positions[tile]

        datastore.initialize_tile(tile)
        with datastore.batch_updates():
            for i, volume in enumerate(raw):
                fiducial = i == len(rs_columns)
                channel = 0 if fiducial else 1 + int(colors[i] == 750)
                corrected = (
                    np.maximum(volume.astype(np.float32) - offset, 0) * e_per_ADU
                ).astype(np.uint16)
                selections = (
                    [{"round": r} for r in datastore.round_ids]
                    if fiducial
                    else [{"bit": i}]
                )
                for selection in selections:
                    datastore.save_local_corrected_image(
                        corrected,
                        tile=tile,
                        psf_idx=channel,
                        gain_correction=True,
                        hotpixel_correction=False,
                        shading_correction=False,
                        **selection,
                    )
                    datastore.save_local_wavelengths_um(
                        tuple(wavelengths_um[channel]), tile=tile, **selection
                    )
                    if fiducial:
                        datastore.save_local_stage_position_zyx_um(
                            origin, camera, tile=tile, **selection
                        )
                        if aligned:
                            datastore.save_local_round_transform_zyx_um(
                                np.eye(4, dtype=np.float32), tile=tile, **selection
                            )
        del raw

    with datastore.batch_updates():
        shading = estimate_and_apply_illumination(
            datastore,
            max_flatfield_images,
            output_path=(root_path if output_path is None else datastore_path.parent)
            / "illuminations.ome.tif",
        )
    datastore.channel_shading_maps = shading

    datastore_state = datastore.datastore_state.copy()
    datastore_state.update({"Corrected": True})
    datastore.datastore_state = datastore_state


@app.command()
def main(root_path: Path, output_path: Path | None = None) -> None:
    """Convert the Zhuang experiment using its channel names and codebook.

    Parameters
    ----------
    root_path : Path
        Zhuang acquisition directory containing additional_files and raw images.
    output_path : Path or None, default None
        Destination datastore. The default uses the release's parent data directory.
    """
    root_path = root_path.expanduser().resolve()

    convert_data(
        root_path=root_path,
        output_path=output_path,
        channel_names=["alexa488", "cy5", "alexa750"],
        codebook_path=root_path / Path("additional_files") / Path("codebook.csv"),
    )


if __name__ == "__main__":
    app()
