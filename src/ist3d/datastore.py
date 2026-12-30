"""Read and write ist3d experiment datastores."""

import gzip
import json
import re
from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from tensorstore import TensorStore
from yaozarrs import DimSpec, ZarrGroup, open_group, v06
from yaozarrs.write._common._groups import _write_group_json
from yaozarrs.write.v06 import LabelsBuilder, write_image

from ist3d import __version__
from ist3d.storage import DATASTORE_STATE_PATH, NATIVE_IMAGES, PREDICTOR_IMAGE
from ist3d.storage._scene_update import edit_scene, read_scene
from ist3d.storage.ome import (
    ImageRead,
    add_scene_image,
    initialize_scene,
    publish_acquisition_scene,
    publish_sofima_field,
    read_array,
    update_chromatic_transforms,
)
from ist3d.utils.spacing import round_spacing_um

if TYPE_CHECKING:
    import zarr
    from roifile import ImagejRoi
    from yaozarrs._zarr import ZarrArray


def _acquisition_id(names: list[str], value: int | str) -> str:
    """Select a stored name for a Scene key or file path.

    Parameters
    ----------
    names : list of str
        Tile, round, or bit names in acquisition order.
    value : int or str
        Zero-based index or stored name.
    """
    if isinstance(value, str):
        value = names.index(value)
    return names[value]


class istDatastore:
    """Create or open an ist3d datastore.

    Opening a store reads its state and acquisition metadata. The codebook,
    Scenes, images, PSFs and processing results are loaded on demand.

    Parameters
    ----------
    datastore_path : str or Path
        Datastore root directory. A missing directory is created.

    Attributes
    ----------
    tile_ids : list of str
        Tile names starting at tile0000, empty until the tile count is set.
    round_ids : list of str
        Fiducial round names starting at round001 in experiment order.
    bit_ids : list of str
        Barcode names starting at bit001, excluding nonbarcoded channels.
    """

    def __init__(self, datastore_path: str | Path) -> None:
        """Initialize an ist3d datastore handle.

        Parameters
        ----------
        datastore_path : str | Path
            Datastore root path.
        """
        self._calibration: dict[str, Any] = {}
        self._camera: dict[str, Any] = {}
        self._codebook: pd.DataFrame | None = None
        self._noise_map: np.ndarray | None = None
        self._shading_maps: np.ndarray | None = None
        self._psfs: list[np.ndarray] | None = None
        self.tile_ids: list[str] = []
        self.round_ids: list[str] = []
        self.bit_ids: list[str] = []
        # Workers opening the same datastore through symlinks share Scene locks.
        self._datastore_path = Path(datastore_path).resolve()
        self._tile_scene_path = self._datastore_path / "tiles.ome.zarr"
        self._datastore_state_json_path = self._datastore_path / DATASTORE_STATE_PATH
        acquisition = self._datastore_path / "acquisition"
        self._acquisition_path = acquisition / "acquisition_metadata/acquisition.json"
        self._order_path = acquisition / "experiment_order/experiment_order.parquet"
        self._codebook_path = acquisition / "codebook/codebook.parquet"
        self._camera_path = self._datastore_path / "camera/camera_metadata/camera.json"
        self._flatfield_tile_ids_path = (
            self._datastore_path / "shading/shading_metadata/flatfield_tile_ids.json"
        )
        self._psf_manifest_path = (
            self._datastore_path / "psfs/psf_metadata/manifest.json"
        )

        if not self._datastore_path.exists():
            self._init_datastore()
            return

        self._datastore_state = self._load_from_json(self._datastore_state_json_path)
        if self._datastore_state.get("Version") != __version__:
            raise ValueError(
                f"Expected ist3d datastore version {__version__}. "
                "Please regenerate the datastore from the acquisition data."
            )
        if self._datastore_state["Calibrations"]:
            self._calibration = self._load_from_json(self._acquisition_path)
            self._camera = self._load_from_json(self._camera_path)
            self._index_tiles(self._calibration["num_tiles"])
            self._index_order(pd.read_parquet(self._order_path))

    @property
    def datastore_path(self) -> Path:
        """Resolved path to the experiment datastore."""
        return self._datastore_path

    @property
    def tile_scene_path(self) -> Path:
        """OME-NGFF Scene containing the native tile images and transforms."""
        return self._tile_scene_path

    def fiducial_projection_path(self) -> Path:
        """Return the Scene containing the fiducial projection and labels."""
        return self._datastore_path / "fiducial_projection.ome.zarr"

    def fiducial_projection_image_path(self) -> Path:
        """Return the current projection image directory within its Scene."""
        scene = read_scene(self.fiducial_projection_path())
        return cast("Path", scene.image_path("projection/fiducial"))

    def fused_scene_path(self, fusion_type: str = "fiducial") -> Path:
        """Return the Scene for downsampled volumes or full-data fusion.

        Parameters
        ----------
        fusion_type : str, default "fiducial"
            Use "all_channels" for the full-data fusion. "fiducial", "nucleus"
            and "cell" share the downsampled Scene.

        Returns
        -------
        Path
            Scene path, even before the first fusion.
        """
        name = (
            "fused.ome.zarr"
            if fusion_type == "all_channels"
            else "fiducial_fusion.ome.zarr"
        )
        return self._datastore_path / name

    def fused_image_path(self, fusion_type: str = "fiducial") -> Path | None:
        """Return the OME-Zarr path for a fused image.

        Parameters
        ----------
        fusion_type : str, default "fiducial"
            "fiducial", "nucleus", "cell", or "all_channels". Configured
            segmentation roles select their shared downsampled volume.

        Returns
        -------
        Path or None
            Fused image directory, or None before the image is published.
        """
        if fusion_type in ("cell", "nucleus"):
            fusion_type = self.segmentation_fusion_type(fusion_type)
        scene_path = self.fused_scene_path(fusion_type)
        if not scene_path.exists():
            return None
        return read_scene(scene_path).image_path(f"fused/{fusion_type}")

    def add_fused_image(
        self,
        fusion_type: str,
        image: v06.Image,
        *,
        scene_affine: ArrayLike | None = None,
        missing_z_origin_um: float = 0,
    ) -> Path:
        """Set the fused image grid and return the OME-Zarr output path.

        Parameters
        ----------
        fusion_type : str
            "fiducial", "nucleus", "cell", or "all_channels".
        image : yaozarrs.v06.Image
            Fused image metadata including the output grid.
        scene_affine : array-like or None, default None
            Homogeneous 4x4 image-to-world affine in ZYX micrometers.
        missing_z_origin_um : float, default 0
            World Z coordinate in micrometers for YX images.

        Returns
        -------
        Path
            Image directory for the MVS block writer or TensorStore.
        """
        return add_scene_image(
            self.fused_scene_path(fusion_type),
            f"fused/{fusion_type}",
            image,
            affine_zyx_um=scene_affine,
            missing_z_origin_um=missing_z_origin_um,
        )

    def _local_key(
        self,
        tile: int | str,
        round: int | str | None = None,
        bit: int | str | None = None,
        *,
        channel: int | None = None,
    ) -> str:
        """Return the tile and channel prefix of a native Scene transform.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str or None
            Zero-based round index or identifier for channel selection.
        bit : int or str or None
            Zero-based bit index or identifier in place of a round.
        channel : int or None, default None
            Optical channel in the selected round. None or 0 selects its fiducial.
        """
        tile_id = _acquisition_id(self.tile_ids, tile)
        if bit is not None:
            return f"{tile_id}/{_acquisition_id(self.bit_ids, bit)}"
        r = (
            self.round_ids.index(round)
            if isinstance(round, str)
            else cast("int", round)
        )
        if not channel:
            return f"{tile_id}/{self.round_ids[r]}"

        number = int(self._experiment_order.iloc[r, channel])
        # Zero slots may be empty or contain a nonbarcoded segmentation image.
        channel_id = (
            self.bit_ids[number - 1] if number else self._auxiliary_id(r, channel)
        )
        return f"{tile_id}/{channel_id}"

    def local_image_path(
        self,
        tile: int | str,
        image_name: str,
        *,
        round: int | str | None = None,
        bit: int | str | None = None,
        channel: int | None = None,
    ) -> Path | None:
        """Return a native acquisition OME-Zarr image path.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or stored tile identifier.
        image_name : str
            Logical image name such as corrected_data or decon_data.
        round : int or str or None
            Zero-based round index or identifier for channel selection.
        bit : int or str or None
            Zero-based bit index or identifier in place of a round.
        channel : int or None
            Zero-based optical channel in the round. None selects the fiducial.

        Returns
        -------
        Path or None
            Path recorded by the tile Scene, or None before the image is saved.
        """
        key = self._local_key(tile, round, bit, channel=channel)
        return read_scene(self._tile_scene_path).image_path(f"{key}/{image_name}")

    def load_local_fusion_image(
        self,
        tile: int | str,
        *,
        round: int | str | None = None,
        bit: int | str | None = None,
        channel: int | None = None,
        decon_fiducial: bool = True,
        decon_readout: bool | None = None,
    ) -> "zarr.Array":
        """Open one native image or the full tile for lazy MVS fusion.

        Omit both round and bit to stack the first fiducial and all readouts
        in bit order along a leading channel axis.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str or None
            Zero-based round index or identifier for channel selection.
        bit : int or str or None
            Zero-based bit index or identifier in place of a round.
        channel : int or None
            Zero-based optical channel in the round. None selects the fiducial.
        decon_fiducial : bool, default True
            Prefer saved deconvolved fiducials over corrected pixels.
        decon_readout : bool or None, default None
            True selects deconvolved nonfiducial channels, False
            selects corrected pixels. None follows the readout U-FISH input,
            or selects corrected pixels for a nonbarcoded channel.

        Returns
        -------
        zarr.Array
            Lazy ZYX image or CZYX tile, with YX spatial axes for 2D data.
        """
        from ist3d.storage.mvs import mvs_array

        if round is None and bit is None:
            tile_id = _acquisition_id(self.tile_ids, tile)
            keys = [f"{tile_id}/{name}" for name in (self.round_ids[0], *self.bit_ids)]
        else:
            keys = [self._local_key(tile, round, bit, channel=channel)]

        scene = read_scene(self._tile_scene_path)
        arrays = []
        for key in keys:
            fiducial = "/round" in key
            if (fiducial and decon_fiducial) or (
                "/bit" in key and decon_readout is None
            ):
                path, _ = scene.native_sources(key)
            else:
                name = (
                    "decon_data" if not fiducial and decon_readout else "corrected_data"
                )
                path = scene.image_path(f"{key}/{name}")
            if path is None:
                raise FileNotFoundError(f"Missing fusion input for {key}.")
            arrays.append(self._image_array(path))
        return mvs_array(arrays)

    def local_feature_predictor_spots_path(
        self, tile: int | str, bit: int | str
    ) -> Path:
        """Return the U-FISH localization table path.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        bit : int or str
            Zero-based readout bit index or identifier.
        """
        key = self._local_key(tile, bit=bit)
        return self._datastore_path / "ufish/localizations" / f"{key}.parquet"

    def load_local_image_metadata(
        self,
        tile: int | str,
        *,
        round: int | str | None = None,
        bit: int | str | None = None,
        image_names: Sequence[str] = NATIVE_IMAGES,
        channel: int | None = None,
    ) -> dict[str, Any]:
        """Load Scene and image metadata for one acquisition channel.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str or None
            Zero-based round index or identifier for channel selection.
        bit : int or str or None
            Zero-based bit index or identifier in place of a round.
        image_names : sequence of str
            Merge products in order, with corrected pixels taking precedence
            by default. An empty sequence reads only Scene metadata.
        channel : int or None
            Zero-based optical channel in the round. None selects the fiducial.

        Returns
        -------
        dict[str, Any]
            Merged image metadata, with Scene entity values taking precedence.
        """
        key = self._local_key(tile, round, bit, channel=channel)
        scene = read_scene(self._tile_scene_path)
        merged: dict[str, Any] = {}
        for name in image_names:
            path = scene.image_path(f"{key}/{name}")
            if path is not None:
                merged.update(self.load_image_metadata(path))
        # An empty optical slot has no acquisition metadata.
        metadata = scene.attrs["ist3d"]["entity_metadata"].get(key, {})
        merged.update(deepcopy(metadata))
        return merged

    @property
    def datastore_state(self) -> dict[str, str | bool]:
        """Copy of the datastore version and processing completion flags."""
        return self._datastore_state.copy()

    @datastore_state.setter
    def datastore_state(self, value: Mapping[str, bool]) -> None:
        """Update processing flags while preserving the datastore version.

        Parameters
        ----------
        value : Mapping[str, bool]
            Processing flags to update.
        """
        state = {**self._datastore_state, **value}
        self._save_to_json(state, self._datastore_state_json_path)
        self._datastore_state = state

    def cellpose_pixel_rois_path(self) -> Path:
        """Return the projection-pixel ImageJ ROI archive path."""
        return self._datastore_path / "cell_boundaries/pixel_rois.zip"

    def cellpose_global_rois_path(self) -> Path:
        """Return the global-coordinate ImageJ ROI archive path."""
        return self._datastore_path / "cell_boundaries/cell_rois.zip"

    def cellpose_outlines_path(self) -> Path:
        """Return the Cellpose outlines JSON path."""
        return self._datastore_path / "cell_boundaries/outlines/cell_outlines.json"

    def fused_tiff_path(self) -> Path:
        """Return the optional full-fusion TIFF export directory."""
        return self._datastore_path / "fused_tiff"

    def fiducial_projection_tiff_path(self) -> Path:
        """Return the optional fiducial maximum projection OME-TIFF path."""
        return (
            self._datastore_path
            / "fiducial_projection_tiff/fiducial_max_projection.ome.tiff"
        )

    def save_calibrated_tiff(
        self,
        image: np.ndarray | TensorStore,
        path: Path,
        pixel_size_um: float | None = None,
        *,
        tile_shape_yx: tuple[int, int] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Write a calibrated OME-TIFF, streaming fused channels one tile at a time.

        Parameters
        ----------
        image : numpy.ndarray or tensorstore.TensorStore
            YX projection, CYX flatfields or one lazy ZYX fusion channel.
        path : Path
            Output OME-TIFF path.
        pixel_size_um : float or None, default None
            Lateral pixel size in micrometers. None uses the native camera grid.
        tile_shape_yx : tuple of int or None, default None
            Tile dimensions in pixels. Defaults to 1024 by 1024 for a lazy
            volume and strips for an in-memory image.
        metadata : mapping or None
            Additional OME fields such as channel name and plane positions.
        """
        from tifffile import imwrite

        if pixel_size_um is None:
            pixel_size_um = float(self.voxel_size_zyx_um[-1])
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels_per_cm = 1e4 / pixel_size_um
        if isinstance(image, TensorStore):
            axes = "ZYX"
            dtype = np.dtype(image.dtype.numpy_dtype)
            depth, height, width = image.shape
            tile_shape_yx = tile_shape_yx or (1024, 1024)
            dy, dx = tile_shape_yx
            # tifffile pads partial tiles at the image edges.
            data = (
                image[z, y : min(y + dy, height), x : min(x + dx, width)]
                .read()
                .result()
                for z in range(depth)
                for y in range(0, height, dy)
                for x in range(0, width, dx)
            )
        else:
            axes = "YX" if image.ndim == 2 else "CYX"
            dtype = image.dtype
            data = image
        imwrite(
            path,
            data,
            shape=image.shape,
            dtype=dtype,
            bigtiff=True,
            tile=tile_shape_yx,
            resolution=(pixels_per_cm, pixels_per_cm),
            compression="zlib",
            compressionargs={"level": 8},
            predictor=True,
            photometric="minisblack",
            resolutionunit="CENTIMETER",
            metadata={
                **(metadata or {}),
                "axes": axes,
                "SignificantBits": dtype.itemsize * 8,
                "PhysicalSizeX": pixel_size_um,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": pixel_size_um,
                "PhysicalSizeYUnit": "µm",
            },
        )

    def _set_calibration_attribute(self, key: str, value: object) -> None:
        """Set a camera or acquisition field and persist changes after setup.

        Parameters
        ----------
        key : str
            Calibration metadata key.
        value : object
            Acquisition or camera setting to serialize, including NumPy values.
        """
        if key in {"camera_model", "e_per_ADU"}:
            attributes, path = self._camera, self._camera_path
        else:
            attributes, path = self._calibration, self._acquisition_path
        value = self._to_json_compatible(value)
        if self._datastore_state["Calibrations"]:
            self._save_to_json({**attributes, key: value}, path)
        attributes[key] = value

    def save_chromatic_affine_transforms_zyx_um(
        self,
        calibration: Mapping[str, Any],
    ) -> None:
        """
        Save chromatic calibration and update applicable Scene transforms.

        Parameters
        ----------
        calibration : Mapping[str, Any]
            Calibration metadata containing one 4x4 ``affine_zyx_um`` matrix
            per channel. Each affine maps that channel's physical Z, Y, X
            coordinates onto the lowest-wavelength reference channel.
        """
        calibration = dict(calibration)
        if "voxel_size_zyx_um" in calibration:
            calibration["voxel_size_zyx_um"] = round_spacing_um(
                calibration["voxel_size_zyx_um"]
            ).tolist()
        with edit_scene(self._tile_scene_path) as scene:
            scene.attrs["ist3d"]["chromatic_calibration"] = self._to_json_compatible(
                calibration
            )
            update_chromatic_transforms(scene)

    def load_chromatic_affine_transforms_zyx_um(self) -> dict[str, Any]:
        """
        Load chromatic affine calibration metadata.

        Returns
        -------
        dict[str, Any]
            Stored calibration metadata. Returns an empty dictionary when no
            chromatic calibration is present.
        """
        state = read_scene(self._tile_scene_path).attrs["ist3d"]
        # Return an editable calibration without exposing the cached Scene.
        return deepcopy(state.get("chromatic_calibration", {}))

    def load_chromatic_affine_transform_zyx_um(
        self,
        channel_name: str | None = None,
        channel_index: int | None = None,
        wavelength_um: float | None = None,
    ) -> np.ndarray:
        """
        Load one chromatic affine transform with identity fallback.

        Parameters
        ----------
        channel_name : str or None, default=None
            Channel name from the calibration metadata.
        channel_index : int or None, default=None
            Channel index from the calibration metadata.
        wavelength_um : float or None, default=None
            Channel wavelength in microns. Used only when channel name/index do
            not find a match.

        Returns
        -------
        numpy.ndarray
            4x4 affine matrix in physical Z, Y, X microns. Identity is returned
            if the calibration or requested channel is absent.
        """
        from ist3d.utils.decode_warping import select_chromatic_affine

        affine = select_chromatic_affine(
            self.load_chromatic_affine_transforms_zyx_um(),
            channel_name=channel_name,
            channel_index=channel_index,
            wavelength_um=wavelength_um,
        )
        return np.eye(4, dtype=np.float32) if affine is None else affine

    @property
    def microscope_type(self) -> str | None:
        """Acquisition type."""
        return self._calibration.get("microscope_type")

    @microscope_type.setter
    def microscope_type(self, value: str) -> None:
        """Set the microscope type.

        Parameters
        ----------
        value : str
            New microscope type.
        """
        self._set_calibration_attribute("microscope_type", value)

    @property
    def camera_model(self) -> str | None:
        """Acquisition camera model."""
        return self._camera.get("camera_model")

    @camera_model.setter
    def camera_model(self, value: str) -> None:
        """Set the camera model.

        Parameters
        ----------
        value : str
            New camera model.
        """
        self._set_calibration_attribute("camera_model", value)

    @property
    def num_rounds(self) -> int:
        """Number of acquired rounds, including nonbarcoded rounds."""
        return len(self.round_ids)

    @property
    def num_bits(self) -> int:
        """Number of barcode bits in the experiment order."""
        return len(self.bit_ids)

    @property
    def num_tiles(self) -> int:
        """Number of acquired tiles."""
        return len(self.tile_ids)

    @num_tiles.setter
    def num_tiles(self, value: int) -> None:
        """Set the number of tiles.

        Parameters
        ----------
        value : int
            New number of tiles.
        """
        self._set_calibration_attribute("num_tiles", value)
        self._index_tiles(value)

    @property
    def channels_in_data(self) -> list[str | int] | None:
        """Optical channels in acquisition order."""
        return self._calibration.get("channels_in_data")

    @channels_in_data.setter
    def channels_in_data(self, value: Collection[str | int]) -> None:
        """Set the channels in the data.

        Parameters
        ----------
        value : Collection[str | int]
            Channel names or indices in acquisition order.
        """
        self._set_calibration_attribute("channels_in_data", list(value))

    @property
    def tile_overlap(self) -> float | None:
        """Nominal fractional tile overlap."""
        return self._calibration.get("tile_overlap")

    @tile_overlap.setter
    def tile_overlap(self, value: float) -> None:
        """Set the tile overlap.

        Parameters
        ----------
        value : float
            New tile overlap.
        """
        self._set_calibration_attribute("tile_overlap", value)

    @property
    def binning(self) -> int | None:
        """Camera binning factor."""
        return self._calibration.get("binning")

    @binning.setter
    def binning(self, value: int) -> None:
        """Set the camera binning.

        Parameters
        ----------
        value : int
            New camera binning.
        """
        self._set_calibration_attribute("binning", value)

    @property
    def e_per_ADU(self) -> float | None:
        """Camera conversion gain in electrons per ADU."""
        return self._camera.get("e_per_ADU")

    @e_per_ADU.setter
    def e_per_ADU(self, value: float) -> None:
        """Set the camera conversion (e- per ADU).

        Parameters
        ----------
        value : float
            New camera conversion (e- per ADU).
        """
        self._set_calibration_attribute("e_per_ADU", value)

    @property
    def na(self) -> float | None:
        """Objective numerical aperture."""
        return self._calibration.get("na")

    @na.setter
    def na(self, value: float) -> None:
        """Set detection objective numerical aperture (NA).

        Parameters
        ----------
        value : float
            New detection objective numerical aperture (NA).
        """
        self._set_calibration_attribute("na", value)

    @property
    def ri(self) -> float | None:
        """Immersion refractive index."""
        return self._calibration.get("ri")

    @ri.setter
    def ri(self, value: float) -> None:
        """Set detection objective refractive index (RI).

        Parameters
        ----------
        value : float
            New detection objective refractive index (RI).
        """
        self._set_calibration_attribute("ri", value)

    @property
    def noise_map(self) -> np.ndarray | None:
        """Camera noise in YX or CYX order, or None before calibration."""
        if self._noise_map is None:
            path = self._datastore_path / "camera/camera_noise.ome.zarr"
            if path.exists():
                self._noise_map = np.asarray(self._image_array(path).to_tensorstore())
        return self._noise_map

    @noise_map.setter
    def noise_map(self, value: ArrayLike) -> None:
        """Set the camera noise image.

        Parameters
        ----------
        value : ArrayLike
            Camera noise pixels in YX or CYX order. Float64 is stored as float32.
        """
        pixels = np.asarray(value)
        self._write_calibration_image(
            self._datastore_path / "camera/camera_noise.ome.zarr",
            pixels.astype(np.float32) if pixels.dtype == np.float64 else pixels,
            "camera_noise",
        )
        self._noise_map = pixels

    @property
    def flatfield_rounds(self) -> list[tuple[list[int], list[int]]]:
        """Zero-based fitting and correction rounds for each optical channel.

        Fit the fiducial on round zero and each readout on distinct bits.
        Dedicated stains share the channel flatfield and supply the fit when
        the channel has no readouts.
        """
        rounds = [([0], list(range(self.num_rounds)))]
        stains = self.auxiliary_channels
        for channel in range(1, self._experiment_order.shape[1]):
            bits = self._experiment_order.iloc[:, channel].astype(int)
            readouts = np.flatnonzero((bits > 0) & ~bits.duplicated()).tolist()
            auxiliary = [r for r, c in stains if c == channel]
            rounds.append((readouts or auxiliary, readouts + auxiliary))
        return rounds

    @property
    def flatfield_tile_ids(self) -> list[str]:
        """Tile IDs with first-round fiducial signal, before subsampling."""
        return json.loads(self._flatfield_tile_ids_path.read_text(encoding="utf-8"))

    @flatfield_tile_ids.setter
    def flatfield_tile_ids(self, value: Sequence[int | str]) -> None:
        """Save the tiles eligible for flatfield estimation.

        Parameters
        ----------
        value : sequence of int or str
            Zero-based tile indices or stored tile identifiers.
        """
        names = [_acquisition_id(self.tile_ids, tile) for tile in value]
        self._save_to_json(names, self._flatfield_tile_ids_path)

    @property
    def channel_shading_maps(self) -> np.ndarray | None:
        """Shading maps in CYX order, or None before calibration."""
        if self._shading_maps is None:
            path = self._datastore_path / "shading/shading_maps.ome.zarr"
            if path.exists():
                self._shading_maps = np.asarray(
                    self._image_array(path).to_tensorstore()
                )
        return self._shading_maps

    @channel_shading_maps.setter
    def channel_shading_maps(self, value: ArrayLike) -> None:
        """Set the channel shading images.

        Parameters
        ----------
        value : ArrayLike
            Flat fields in CYX order, or one YX map for a single channel.
        """
        shading_maps = np.asarray(value, dtype=np.float32)
        if shading_maps.ndim == 2:
            shading_maps = np.expand_dims(shading_maps, axis=0)
        self._write_calibration_image(
            self._datastore_path / "shading/shading_maps.ome.zarr",
            shading_maps,
            "channel_shading",
        )
        self._shading_maps = shading_maps

    @property
    def channel_psfs(self) -> list[np.ndarray] | None:
        """Float32 PSFs in channel order, or None before calibration."""
        if self._psfs is None:
            manifest = self._load_from_json(self._psf_manifest_path)
            if not manifest:
                return None
            root = self._datastore_path / "psfs/images"
            self._psfs = [
                np.asarray(
                    self._image_array(
                        root / f"{manifest[key]['id']}.ome.zarr"
                    ).to_tensorstore()
                )
                for key in sorted(manifest, key=int)
            ]
        return self._psfs

    @channel_psfs.setter
    def channel_psfs(self, value: Sequence[ArrayLike] | np.ndarray) -> None:
        """Save channel PSFs on the acquisition pixel grid.

        Parameters
        ----------
        value : sequence of array-like or numpy.ndarray
            One YX or ZYX PSF per channel, in acquisition order. A stacked
            array has channels on its first axis.
        """
        psf_list = [np.asarray(psf, dtype=np.float32) for psf in value]
        psf_root_path = self._datastore_path / "psfs/images"
        psf_manifest: dict[str, dict[str, str]] = {}

        for psf_idx, psf_array in enumerate(psf_list):
            psf_id = f"psf_{psf_idx:03d}"
            self._write_calibration_image(
                psf_root_path / f"{psf_id}.ome.zarr", psf_array, "psf", psf_idx=psf_idx
            )
            psf_manifest[str(psf_idx)] = {"id": psf_id}

        self._save_to_json(psf_manifest, self._psf_manifest_path)
        self._psfs = psf_list

    @property
    def experiment_order(self) -> pd.DataFrame | None:
        """One-based round and bit order by optical channel."""
        return getattr(self, "_experiment_order", None)

    @experiment_order.setter
    def experiment_order(self, value: ArrayLike | pd.DataFrame) -> None:
        """Set the round and bit order.

        Parameters
        ----------
        value : ArrayLike or pandas.DataFrame
            One row per round. The first column gives the round number.
            Other columns give one-based bit numbers or zero for unused slots.
        """
        order = pd.DataFrame(value, dtype="int64")
        order.columns = list(map(str, self._calibration["channels_in_data"]))
        self._order_path.parent.mkdir(parents=True, exist_ok=True)
        order.to_parquet(self._order_path, engine="pyarrow", index=False)
        self._index_order(order)

    def _index_tiles(self, count: int) -> None:
        """Index tiles from zero.

        Parameters
        ----------
        count : int
            Number of acquired tiles.
        """
        self.tile_ids = [f"tile{i:04d}" for i in range(count)]

    def _index_order(self, order: pd.DataFrame) -> None:
        """Index rounds and barcode bits from the one-based acquisition table.

        Parameters
        ----------
        order : pandas.DataFrame
            Round numbers followed by bit numbers, with zero for nonbarcoded slots.
        """
        self._experiment_order = order
        num_bits = int(order.to_numpy()[:, 1:].max())
        self.round_ids = [f"round{i + 1:03d}" for i in range(len(order))]
        self.bit_ids = [f"bit{i + 1:03d}" for i in range(num_bits)]

    @property
    def segmentation_sources(self) -> dict[str, tuple[int, int]]:
        """Segmentation roles mapped to zero-based round and optical channel."""
        return {
            role: (int(r), int(c))
            for role, (r, c) in self._calibration.get(
                "segmentation_sources", {}
            ).items()
        }

    @segmentation_sources.setter
    def segmentation_sources(self, value: Mapping[str, Sequence[int]]) -> None:
        """Set optional nuclear and cell sources before initializing the Scene.

        Parameters
        ----------
        value : Mapping of str to sequence of int
            Each "nucleus" or "cell" entry contains the zero-based
            acquisition round and optical channel. Channel zero reuses the
            fiducial, a positive bit slot reuses its readout, and a zero bit
            slot declares an acquired nonbarcoded image.
        """
        self._set_calibration_attribute("segmentation_sources", value)

    @property
    def auxiliary_channels(self) -> list[tuple[int, int]]:
        """Acquired nonbarcoded round/channel pairs designated for segmentation."""
        return sorted(
            {
                (r, c)
                for r, c in self.segmentation_sources.values()
                if c > 0 and int(self._experiment_order.iloc[r, c]) == 0
            }
        )

    @staticmethod
    def _auxiliary_id(round_idx: int, channel: int) -> str:
        """Name a nonbarcoded optical-channel slot.

        Parameters
        ----------
        round_idx : int
            Zero-based acquisition round index.
        channel : int
            Zero-based optical channel index.
        """
        return f"channel{round_idx + 1:03d}_{channel:03d}"

    @property
    def codebook(self) -> pd.DataFrame | None:
        """Gene identifiers and binary MERFISH codewords."""
        if self._codebook is None and self._datastore_state["Calibrations"]:
            self._codebook = pd.read_parquet(self._codebook_path)
        return self._codebook

    @codebook.setter
    def codebook(self, value: pd.DataFrame) -> None:
        """Set the codebook.

        Parameters
        ----------
        value : pd.DataFrame
            New codebook.
        """
        self._codebook_path.parent.mkdir(parents=True, exist_ok=True)
        columns = ["gene_id", *(f"bit{i:02d}" for i in range(1, value.shape[1]))]
        codebook = value.set_axis(columns, axis="columns")
        codebook.to_parquet(self._codebook_path, engine="pyarrow", index=False)
        self._codebook = codebook

    @property
    def voxel_size_zyx_um(self) -> list[float]:
        """Calibrated Z step and Y, X pixel sizes in micrometers."""
        return self._calibration["voxel_size_zyx_um"].copy()

    @voxel_size_zyx_um.setter
    def voxel_size_zyx_um(self, value: ArrayLike) -> None:
        """Set the Z step and square pixel size in micrometers.

        Parameters
        ----------
        value : ArrayLike
            Z, Y, X spacing with the same pixel size for Y and X.
        """
        self._set_calibration_attribute("voxel_size_zyx_um", round_spacing_um(value))

    def _decode_path(
        self,
        product: Literal["tiles", "global_filtered", "normalization", "optimization"],
        decode_run_key: str | None = None,
    ) -> Path:
        """Resolve a default or named product below the codewords directory.

        Parameters
        ----------
        product : str
            Tile tables, filtered spots, normalization JSON, or optimization directory.
        decode_run_key : str or None
            Name below runs, or None for the default output.
        """
        root = self._datastore_path / "codewords" / product
        if decode_run_key is None:
            if product in {"tiles", "global_filtered"}:
                return root
            decode_run_key = "default"
        else:
            if decode_run_key in {".", ".."} or not re.fullmatch(
                r"[A-Za-z0-9_.-]+", decode_run_key
            ):
                raise ValueError("decode_run_key must be a single run name.")
            root = root / "runs"
        return root / (
            f"{decode_run_key}.json" if product == "normalization" else decode_run_key
        )

    def decoded_temporary_dir(
        self,
        decode_run_key: str | None = None,
        iteration: int | None = None,
    ) -> Path:
        """Locate intermediate decoded spots for one run or iteration.

        Parameters
        ----------
        decode_run_key : str or None, default None
            Optional decoded-output run key.
        iteration : int or None, default None
            Zero-based optimization iteration. None selects the run directory.
        """
        root = self._decode_path("optimization", decode_run_key)
        return root if iteration is None else root / f"iteration_{int(iteration):03d}"

    @staticmethod
    def _normalization_fields(kind: str) -> tuple[str, str, type]:
        """Return the paired JSON keys and precision used by each decoder.

        Parameters
        ----------
        kind : str
            Global or iterative normalization, or CoSiD divisors.
        """
        if kind == "cosid":
            return "histogram_divisors", "cosine_divisors", np.float64
        return f"{kind}_normalization_vector", f"{kind}_background_vector", np.float32

    def load_decode_normalization_vectors(
        self,
        decode_run_key: str | None,
        kind: Literal["global", "iterative", "cosid"],
    ) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any] | None]:
        """Read the normalization vectors and their provenance.

        Parameters
        ----------
        decode_run_key : str or None
            Optional decoded-output run key. None reads the default vectors.
        kind : {'global', 'iterative', 'cosid'}
            ist3d-iterative global or iterative normalization, or CoSiD divisors.

        Returns
        -------
        tuple
            ist3d-iterative foreground and background vectors, or CoSiD histogram and
            learned divisors, followed by their metadata. Missing entries are None.
        """
        norm_key, background_key, dtype = self._normalization_fields(kind)
        run_attrs = self._load_from_json(
            self._decode_path("normalization", decode_run_key)
        )
        if norm_key not in run_attrs:
            return None, None, None
        return (
            np.asarray(run_attrs[norm_key], dtype=dtype),
            np.asarray(run_attrs[background_key], dtype=dtype),
            run_attrs.get(f"{kind}_metadata"),
        )

    def save_decode_normalization_vectors(
        self,
        decode_run_key: str | None,
        kind: Literal["global", "iterative", "cosid"],
        normalization_vector: ArrayLike,
        background_vector: ArrayLike,
        decode_mode: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Save default or run-scoped normalization and background vectors.

        Parameters
        ----------
        decode_run_key : str or None
            Optional decoded-output run key. None writes the default vectors.
        kind : {'global', 'iterative', 'cosid'}
            ist3d-iterative global or iterative normalization, or CoSiD divisors.
        normalization_vector : ArrayLike
            ist3d-iterative foreground normalization or CoSiD histogram divisors.
        background_vector : ArrayLike
            ist3d-iterative background normalization or learned CoSiD divisors.
        decode_mode : str or None, default None
            Decode mode metadata.
        metadata : Mapping[str, Any] or None, default None
            Additional provenance for these normalization vectors.
        """
        from filelock import FileLock

        norm_key, background_key, dtype = self._normalization_fields(kind)
        path = self._decode_path("normalization", decode_run_key)
        # Workers can update different normalization kinds in the same file.
        with FileLock(str(path.with_name(f".{path.name}.lock"))):
            attrs = self._load_from_json(path)
            attrs[norm_key] = np.asarray(normalization_vector, dtype=dtype).tolist()
            attrs[background_key] = np.asarray(background_vector, dtype=dtype).tolist()
            if decode_mode is not None:
                attrs["decode_mode"] = decode_mode
            if metadata is not None or kind == "cosid":
                attrs[f"{kind}_metadata"] = self._to_json_compatible(metadata)
            self._save_to_json(attrs, path)

    def _init_datastore(self) -> None:
        """Create directory structure and initialize datastore state."""
        self._datastore_path.mkdir(parents=True, exist_ok=False)
        initialize_scene(self._tile_scene_path)
        (self._datastore_path / "cell_boundaries").mkdir()

        self._datastore_state = {
            "Version": __version__,
            "Initialized": True,
            "Calibrations": False,
            "Corrected": False,
            "LocalRegistered": False,
            "GlobalRegistered": False,
            "Fused": False,
            "SegmentedCells": False,
            "DecodedSpots": False,
            "FilteredSpots": False,
        }

        self._save_to_json(self._datastore_state, self._datastore_state_json_path)

    @staticmethod
    def _default_chunks(
        shape: tuple[int, ...], *, fused: bool = False
    ) -> tuple[int, ...]:
        """Limit spatial chunks to the image extent and separate leading axes.

        Parameters
        ----------
        shape : tuple of int
            Image shape in stored axis order, ending in YX.
        fused : bool, default False
            Use 2048-pixel XY chunks for fused planes.
        """
        limits = (2048, 2048) if fused and len(shape) == 2 else (1, 1, 16, 512, 512)
        return tuple(map(min, shape, limits[-len(shape) :]))

    @staticmethod
    def _image_model(
        shape: tuple[int, ...],
        spacing: Sequence[float] | np.ndarray | None = None,
        origin: Sequence[float] | np.ndarray | None = None,
        *,
        axes: str | None = None,
    ) -> v06.Image:
        """Describe a single resolution on the acquisition or fusion grid.

        Parameters
        ----------
        shape : tuple of int
            Pixel counts in stored axis order.
        spacing : sequence of float, numpy.ndarray or None
            Spatial spacing in ZYX micrometers, or unit spacing if omitted.
        origin : sequence of float, numpy.ndarray or None
            Spatial origin in ZYX micrometers, or zero if omitted.
        axes : str or None
            Camera axes YX or CYX. Other products use the trailing TCZYX axes.
        """
        names = axes or "tczyx"[-len(shape) :]
        dims = []
        for i, (axis, size) in enumerate(zip(names, shape, strict=True), -len(shape)):
            if axis in "zyx":
                dim = DimSpec(
                    name=axis,
                    size=size,
                    unit="micrometer",
                    scale=spacing[i] if spacing is not None else 1.0,
                    translation=float(origin[i]) if origin is not None else 0.0,
                )
            else:
                dim = DimSpec(
                    name=axis, size=size, unit="second" if axis == "t" else None
                )
            dims.append(dim)
        return v06.Image(multiscales=[v06.Multiscale.from_dims(dims)])

    @staticmethod
    def load_image_metadata(image_path: Path | str | ZarrGroup) -> dict[str, Any]:
        """Load extra attributes through yaozarrs.

        Parameters
        ----------
        image_path : Path, str or yaozarrs.ZarrGroup
            Image store path or open image group.

        Returns
        -------
        dict[str, Any]
            Extra attributes stored on the image root.
        """
        attrs = dict(open_group(image_path).attrs)
        attrs.pop("ome", None)
        return attrs

    @staticmethod
    def _to_json_compatible(value: object) -> Any:
        """Convert NumPy scalars and containers to JSON-compatible values.

        Parameters
        ----------
        value : object
            Metadata scalar, array, or nested collection for a Scene or JSON file.
        """
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Mapping):
            return {
                str(k): istDatastore._to_json_compatible(v) for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [istDatastore._to_json_compatible(v) for v in value]
        return value

    def _save_core_image(
        self,
        image: ArrayLike,
        key: str,
        name: str,
        attributes: dict[str, Any],
        *,
        chunks: Sequence[int] | None = None,
        shards: Sequence[int] | None = None,
    ) -> None:
        """Publish a native image with its existing acquisition coordinates.

        Parameters
        ----------
        image : ArrayLike
            Native YX or ZYX image.
        key : str
            Tile and acquisition channel in the Scene.
        name : str
            Image product name.
        attributes : dict
            Image-specific metadata.
        chunks, shards : sequence of int or None
            Inner chunk and outer shard shapes. By default images are unsharded.
        """
        pixels = np.asarray(image)
        if pixels.dtype == np.float64:
            pixels = pixels.astype(np.float32)
        scene = read_scene(self._tile_scene_path)
        # Derived images inherit camera corrections and the PSF association.
        if name != "corrected_data":
            corrected = scene.image_path(f"{key}/corrected_data")
            if corrected is not None:
                attributes = {**self.load_image_metadata(corrected), **attributes}

        model = self._image_model(pixels.shape, self.voxel_size_zyx_um)
        selection = f"{key}/{name}"
        # YX images add a Z axis. Replacing pixels on the same axes needs no Scene edit.
        link_type = (
            v06.ProjectAxisTransformation
            if pixels.ndim == 2
            else v06.IdentityTransformation
        )
        if isinstance(scene.transforms.get(selection), link_type):
            path = cast("Path", scene.image_path(selection))
        else:
            metadata = scene.attrs["ist3d"]["entity_metadata"][key]
            if "round_linker" in metadata:
                tile, channel = key.split("/")
                round_id = self.round_ids[metadata["round_linker"] - 1]
                frame = f"{tile}/{round_id}/{channel}/chromatic"
            else:
                frame = f"{key}/stage"
            path = add_scene_image(
                self._tile_scene_path,
                selection,
                model,
                target=scene.transforms[frame].input,
            )
        write_image(
            path,
            model,
            pixels,
            writer="tensorstore",
            overwrite=True,
            chunks=self._default_chunks(pixels.shape)
            if chunks is None
            else tuple(chunks),
            shards=tuple(shards) if shards is not None else None,
            extra_attributes=attributes,
        )

    @staticmethod
    def _load_from_json(path: Path) -> dict[str, Any]:
        """Read metadata, defaulting to an empty mapping before the first write.

        Parameters
        ----------
        path : Path
            Datastore metadata file.
        """
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    @staticmethod
    def _save_to_json(data: dict[str, Any] | list[str], path: Path) -> None:
        """Save datastore metadata.

        Parameters
        ----------
        data : dict[str, Any] or list of str
            Metadata fields or tile identifiers to serialize.
        path : Path
            Destination JSON file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=4), encoding="utf-8")

    @staticmethod
    def _image_array(image_path: Path | str | ZarrGroup) -> "ZarrArray":
        """Open the full-resolution array named by the NGFF image metadata.

        Parameters
        ----------
        image_path : Path, str or yaozarrs.ZarrGroup
            Image store path or open image group.

        Returns
        -------
        yaozarrs._zarr.ZarrArray
            Array metadata and lazy access to the stored pixels.
        """
        group = open_group(image_path)
        image = cast("v06.Image", group.ome_metadata(strict=True))
        dataset = image.multiscales[0].datasets[0]
        return cast("ZarrArray", group[dataset.path])

    def _write_calibration_image(
        self, path: Path, pixels: np.ndarray, kind: str, *, psf_idx: int | None = None
    ) -> None:
        """Write a standalone calibration with its optical channel association.

        Parameters
        ----------
        path : Path
            Calibration image store.
        pixels : numpy.ndarray
            Camera map in YX or CYX order, or a spatial PSF.
        kind : str
            Calibration type stored with the image.
        psf_idx : int or None
            Zero-based PSF index. Camera maps use their channel order instead.
        """
        attrs: dict[str, Any] = {"calibration_type": kind}
        if psf_idx is None:
            axes = "cyx" if pixels.ndim == 3 else "yx"
            image = self._image_model(pixels.shape, axes=axes)
            attrs["channel_indices"] = (
                list(range(pixels.shape[0])) if pixels.ndim == 3 else None
            )
        else:
            image = self._image_model(pixels.shape, self.voxel_size_zyx_um)
            attrs["psf_idx"] = psf_idx
        write_image(
            path,
            image,
            pixels,
            writer="tensorstore",
            overwrite=True,
            chunks=self._default_chunks(pixels.shape),
            extra_attributes=attrs,
        )

    def initialize_acquisition(self) -> None:
        """Connect all tiles, rounds, and channels in the acquisition Scene.

        Call once after setting the calibrations, experiment order, tile count,
        and optional segmentation sources. This saves the initial acquisition
        and camera settings together. Later changes are saved immediately.
        """
        self._save_to_json(self._calibration, self._acquisition_path)
        if self._camera:
            self._save_to_json(self._camera, self._camera_path)
        rows = self._experiment_order.to_numpy(dtype=int).tolist()
        order = dict(zip(self.round_ids, rows, strict=True))
        auxiliary: dict[str, list[str]] = {}
        for r, c in self.auxiliary_channels:
            auxiliary.setdefault(self.round_ids[r], []).append(self._auxiliary_id(r, c))
        with edit_scene(self._tile_scene_path) as scene:
            publish_acquisition_scene(
                scene, self.tile_ids, self.bit_ids, order, auxiliary
            )
        self.datastore_state = {"Calibrations": True}

    def load_local_bit_linker(
        self,
        tile: int | str,
        round: int | str,
    ) -> list[int]:
        """Load the bit assignment for each optical channel in a round.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str
            Zero-based round index or identifier.

        Returns
        -------
        bit_linker : list of int
            One-based bits in channel order. Zero indicates no readout bit.
        """
        key = self._local_key(tile, round)
        scene = read_scene(self._tile_scene_path)
        return scene.attrs["ist3d"]["entity_metadata"][key]["bit_linker"].copy()

    def save_local_bit_linker(
        self,
        bit_linker: Sequence[int],
        tile: int | str,
        round: int | str,
    ) -> None:
        """Save the bit assignment for each optical channel in a round.

        Parameters
        ----------
        bit_linker : Sequence[int]
            One-based bits in channel order. Zero indicates no readout bit.
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str
            Zero-based round index or identifier.
        """
        key = self._local_key(tile, round)
        with edit_scene(self._tile_scene_path) as scene:
            metadata = scene.attrs["ist3d"]["entity_metadata"][key]
            metadata["bit_linker"] = list(map(int, bit_linker))

    def load_local_round_linker(
        self,
        tile: int | str,
        bit: int | str,
    ) -> int:
        """Load the fiducial round linked to a readout bit.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        bit : int or str
            Zero-based bit index or identifier.

        Returns
        -------
        round_linker : int
            One-based fiducial round number linked to this readout.
        """
        key = self._local_key(tile, bit=bit)
        scene = read_scene(self._tile_scene_path)
        return scene.attrs["ist3d"]["entity_metadata"][key]["round_linker"]

    def save_local_round_linker(
        self,
        round_linker: int,
        tile: int | str,
        bit: int | str,
    ) -> None:
        """Move a readout and its chromatic transform to another fiducial round.

        Parameters
        ----------
        round_linker : int
            One-based fiducial round number linked to this readout.
        tile : int or str
            Zero-based tile index or identifier.
        bit : int or str
            Zero-based bit index or identifier.
        """
        previous = self.load_local_round_linker(tile, bit)
        if previous == round_linker:
            return

        key = self._local_key(tile, bit=bit)
        tile_id, bit_id = key.split("/")
        source = f"{tile_id}/{self.round_ids[previous - 1]}/{bit_id}"
        target = f"{tile_id}/{self.round_ids[round_linker - 1]}"
        with edit_scene(self._tile_scene_path) as scene:
            native = scene.systems.pop(f"{source}/native")
            native.name = f"{target}/{bit_id}/native"
            scene.systems[native.name] = native

            chromatic = scene.transforms.pop(f"{source}/chromatic")
            chromatic.name = f"{target}/{bit_id}/chromatic"
            chromatic.input = v06.CoordinateSystemRef(name=native.name)
            chromatic.output = scene.transforms[f"{target}/local"].input
            scene.transforms[chromatic.name] = chromatic
            for name in NATIVE_IMAGES:
                link = scene.transforms.get(f"{key}/{name}")
                if link is not None:
                    link.output = chromatic.input
            scene.attrs["ist3d"]["entity_metadata"][key]["round_linker"] = int(
                round_linker
            )

    def load_local_stage_position_zyx_um(
        self,
        tile: int | str,
        round: int | str,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Load the measured stage translation and camera orientation.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str
            Zero-based round index or identifier.

        Returns
        -------
        tuple of numpy.ndarray or None
            ZYX translation in micrometers and the 4x4 camera affine applied
            after translation. Both are absent until the position is recorded.
        """
        transforms = read_scene(self._tile_scene_path).transforms
        prefix = self._local_key(tile, round)
        stage = transforms[f"{prefix}/stage"]
        camera = transforms[f"{prefix}/camera"]
        if not isinstance(stage, v06.TranslationTransformation) or not isinstance(
            camera, v06.AffineTransformation
        ):
            return None
        affine = np.eye(4, dtype=np.float32)
        affine[:3] = camera.affine
        return np.asarray(stage.translation, dtype=np.float32), affine

    def save_local_stage_position_zyx_um(
        self,
        stage_zyx_um: ArrayLike,
        affine_zyx_px: ArrayLike,
        tile: int | str,
        round: int | str,
    ) -> None:
        """Store the stage translation and camera orientation for one round.

        Parameters
        ----------
        stage_zyx_um : ArrayLike
            Tile stage position in Z, Y, X microns. Two-coordinate Y, X input
            is accepted and stored as Z, Y, X with Z=0.
        affine_zyx_px : ArrayLike
            4x4 homogeneous camera affine in Z, Y, X order, applied after
            the stage translation.
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str
            Zero-based round index or identifier.
        """
        stage = np.asarray(stage_zyx_um, dtype=np.float32).tolist()
        if len(stage) == 2:
            stage.insert(0, 0.0)
        camera = np.asarray(affine_zyx_px, dtype=np.float32)
        prefix = self._local_key(tile, round)
        with edit_scene(self._tile_scene_path) as scene:
            scene.set_transform(
                f"{prefix}/stage", v06.TranslationTransformation(translation=stage)
            )
            scene.set_transform(
                f"{prefix}/camera", v06.AffineTransformation(affine=camera[:3].tolist())
            )

    def load_local_wavelengths_um(
        self,
        tile: int | str,
        round: int | str | None = None,
        bit: int | str | None = None,
        *,
        channel: int | None = None,
    ) -> tuple[float, float] | None:
        """Load wavelengths for one acquisition channel.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str or None
            Zero-based round index or identifier.
        bit : int or str or None
            Zero-based bit index or identifier.
        channel : int or None
            Zero-based optical channel in the round. None selects the fiducial.

        Returns
        -------
        wavelengths_um : tuple[float, float] or None
            Excitation and emission wavelengths in micrometers, if recorded.
        """
        key = self._local_key(tile, round, bit, channel=channel)
        scene = read_scene(self._tile_scene_path)
        metadata = scene.attrs["ist3d"]["entity_metadata"].get(key, {})
        if "emission_um" not in metadata:
            return None
        return metadata["excitation_um"], metadata["emission_um"]

    def save_local_wavelengths_um(
        self,
        wavelengths_um: tuple[float, float],
        tile: int | str,
        round: int | str | None = None,
        bit: int | str | None = None,
        *,
        channel: int | None = None,
    ) -> None:
        """Save wavelengths for one acquisition channel.

        Parameters
        ----------
        wavelengths_um : tuple of float
            Excitation and emission wavelengths in micrometers.
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str or None
            Zero-based round index or identifier.
        bit : int or str or None
            Zero-based bit index or identifier.
        channel : int or None
            Zero-based optical channel in the round. None selects the fiducial.
        """
        key = self._local_key(tile, round, bit, channel=channel)
        excitation, emission = map(float, wavelengths_um)
        with edit_scene(self._tile_scene_path) as scene:
            state = scene.attrs["ist3d"]
            metadata = state["entity_metadata"][key]
            metadata.update(excitation_um=excitation, emission_um=emission)
            if "round_linker" in metadata and "chromatic_calibration" in state:
                # A bit can occur in multiple rounds of the same tile.
                tile_id, channel_id = key.split("/")
                names = (
                    f"{tile_id}/{r}/{channel_id}/chromatic" for r in self.round_ids
                )
                update_chromatic_transforms(
                    scene, (n for n in names if n in scene.transforms)
                )

    def _read_native_image(
        self, image: Path | ZarrGroup | None, return_future: bool | None
    ) -> ImageRead | None:
        """Read a native image when available.

        Parameters
        ----------
        image : Path, yaozarrs.ZarrGroup or None
            Native image path, open group or missing product.
        return_future : bool or None
            True for a future, False for pixels, or None for a lazy TensorStore.
        """
        return (
            None
            if image is None
            else read_array(self._image_array(image), return_future)
        )

    def load_local_corrected_image(
        self,
        tile: int | str,
        round: int | str | None = None,
        bit: int | str | None = None,
        return_future: bool | None = True,
        *,
        channel: int | None = None,
    ) -> ImageRead | None:
        """Load a corrected acquisition image in its native grid.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str or None
            Zero-based round index or identifier.
        bit : int or str or None
            Zero-based bit index or identifier.
        return_future : bool or None, default True
            True returns a future, False a NumPy array and None a lazy TensorStore.
        channel : int or None
            Zero-based optical channel in the round. None selects the fiducial.

        Returns
        -------
        corrected_image : numpy.ndarray or tensorstore.Future or tensorstore.TensorStore or None
            Corrected native ZYX image.
        """
        path = self.local_image_path(
            tile, "corrected_data", round=round, bit=bit, channel=channel
        )
        return self._read_native_image(path, return_future)

    def save_local_corrected_image(
        self,
        image: ArrayLike,
        tile: int | str,
        gain_correction: bool = True,
        hotpixel_correction: bool = True,
        shading_correction: bool = False,
        psf_idx: int = 0,
        round: int | str | None = None,
        bit: int | str | None = None,
        *,
        channel: int | None = None,
        chunks: Sequence[int] | None = None,
        shards: Sequence[int] | None = None,
    ) -> None:
        """Store corrected pixels and the applied acquisition corrections.

        Parameters
        ----------
        image : ArrayLike
            Corrected native pixels in ZYX order.
        tile : int or str
            Zero-based tile index or identifier.
        gain_correction : bool, default True
            Whether camera gain correction was applied.
        hotpixel_correction : bool, default True
            Whether hot pixels were corrected.
        shading_correction : bool, default False
            Whether illumination shading was corrected.
        psf_idx : int, default 0
            Zero-based index into the channel PSFs.
        round : int or str or None
            Zero-based round index or identifier.
        bit : int or str or None
            Zero-based bit index or identifier.
        channel : int or None
            Zero-based optical channel in the round. None selects the fiducial.
        chunks, shards : Sequence[int] or None
            Inner chunk and outer shard shapes in pixel order. Defaults to
            library chunks without sharding.

        """
        key = self._local_key(tile, round, bit, channel=channel)
        attributes = {
            "gain_correction": bool(gain_correction),
            "hotpixel_correction": bool(hotpixel_correction),
            "shading_correction": bool(shading_correction),
            "psf_idx": int(psf_idx),
        }
        self._save_core_image(
            image,
            key,
            "corrected_data",
            attributes,
            chunks=chunks,
            shards=shards,
        )

    def save_local_shaded_image(
        self, image: np.ndarray, tile: int | str, round: int | str, channel: int
    ) -> None:
        """Store flatfield-corrected pixels in the existing native image.

        Parameters
        ----------
        image : numpy.ndarray
            Shading-corrected pixels in native ZYX order.
        tile : int or str
            Zero-based tile index or tile ID.
        round : int or str
            Zero-based acquisition round or round ID.
        channel : int
            Optical channel index, with zero for the fiducial.
        """
        path = cast(
            "Path",
            self.local_image_path(tile, "corrected_data", round=round, channel=channel),
        )
        group = open_group(path)
        # write_image recreates the array. Keep its chunks, shards and camera metadata.
        self._image_array(group).to_tensorstore().write(image).result()
        _write_group_json(path, {**group.attrs, "shading_correction": True})

    def load_local_round_transform_zyx_um(
        self,
        tile: int | str,
        round: int | str,
    ) -> np.ndarray | None:
        """Load the local fiducial round transform for one tile.

        Parameters
        ----------
        tile : int | str
            Zero-based tile index or identifier.
        round : int | str
            Zero-based fiducial round index or identifier.

        Returns
        -------
        numpy.ndarray or None
            Homogeneous 4x4 affine transform in physical Z, Y, X microns. The
            transform maps first-round reference coordinates to coordinates in
            the requested moving round. Returns None when the transform is not
            present.
        """
        name = f"{self._local_key(tile, round)}/local"
        transform = read_scene(self._tile_scene_path).transforms[name]
        # A pending edge is an NGFF identity. A fitted identity is an affine.
        if not isinstance(transform, v06.AffineTransformation):
            return None
        # The Scene maps moving to reference. Sampling requires the inverse.
        forward = np.eye(4, dtype=np.float32)
        forward[:3] = transform.affine
        return np.linalg.inv(forward)

    def save_local_round_transform_zyx_um(
        self,
        transform_zyx_um: ArrayLike,
        tile: int | str,
        round: int | str,
    ) -> None:
        """
        Save the local round transform as a moving-to-reference Scene edge.

        Parameters
        ----------
        transform_zyx_um : ArrayLike
            Homogeneous 4x4 affine transform in physical Z, Y, X microns. The
            transform maps first-round reference coordinates to coordinates in
            the requested moving round.
        tile : int | str
            Zero-based tile index or identifier.
        round : int | str
            Zero-based fiducial round index or identifier.
        """
        matrix = np.asarray(transform_zyx_um, dtype=np.float32)
        name = f"{self._local_key(tile, round)}/local"
        with edit_scene(self._tile_scene_path) as scene:
            scene.set_transform(
                name,
                v06.AffineTransformation(affine=np.linalg.inv(matrix)[:3].tolist()),
            )

    def load_local_sofima_flow_field(
        self,
        *,
        tile: int | str,
        round: int | str,
        return_future: bool | None = True,
    ) -> tuple[ImageRead, dict[str, Any]] | None:
        """
        Load the SOFIMA flow field for one local fiducial round.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str
            Zero-based moving round index or identifier.
        return_future : bool or None, default True
            True returns a future, False a NumPy array and None a lazy TensorStore.

        Returns
        -------
        tuple[numpy.ndarray or tensorstore.Future or tensorstore.TensorStore, dict] or None
            SOFIMA flow field and metadata attributes. The map channels are X,
            Y, Z and spatial axes are Z, Y, X. ``map_stride_zyx_px`` is stored
            in Z, Y, X order. ``map_box_start_xyz_px`` is stored in X, Y, Z
            order and gives the reference-grid coordinate of the first flow
            sample. SOFIMA places this sample at the first patch center.
        """
        name = f"{self._local_key(tile, round)}/deformable"
        transform = read_scene(self._tile_scene_path).transforms[name]
        if not isinstance(transform, v06.DisplacementsTransformation):
            return None

        field = open_group(self._tile_scene_path / transform.path)
        lattice = cast("v06.Image", field.ome_metadata(strict=True)).multiscales[0]
        dataset = lattice.datasets[0]
        array = cast("ZarrArray", field[dataset.path])

        # The stored lattice is DZYX. SOFIMA takes ZYX stride and XYZ origin.
        scale = cast("v06.ScaleTransformation", dataset.scale_transform)
        shift = dataset.translation_transform
        metadata = self.load_image_metadata(field)
        spatial, components = lattice.coordinateSystems
        metadata["flow_spatial_order"] = "".join(axis.name for axis in spatial.axes[1:])
        metadata["flow_channel_order"] = "".join(
            axis.name for axis in components.axes[1:]
        )
        metadata["map_stride_zyx_px"] = scale.scale[1:]
        # yaozarrs omits the translation for a lattice starting at the origin.
        metadata["map_box_start_xyz_px"] = (
            shift.translation[:0:-1] if shift else [0, 0, 0]
        )
        return read_array(array, return_future), metadata

    def save_local_sofima_flow_field(
        self,
        sofima_flow_field_xyz_px: ArrayLike,
        *,
        tile: int | str,
        round: int | str,
        map_stride_zyx_px: Sequence[float],
        map_box_start_xyz_px: Sequence[float],
        map_box_size_xyz_px: Sequence[float],
        reference_shape_zyx_px: Sequence[int],
        moving_shape_zyx_px: Sequence[int],
        sofima_status: str = "ok",
        valid_flow_vectors: int | None = None,
    ) -> None:
        """
        Save the SOFIMA field relative to the first fiducial round of this tile.

        The saved OME-Zarr image stores the raw float32 SOFIMA map exactly as
        used in memory. The package convention is channel-first ``(3, z, y,
        x)`` with channels ``X, Y, Z`` and spatial axes ``Z, Y, X``. Flow
        values are relative displacements in reference-image pixels from a
        reference coordinate to the affine-initialized moving coordinate.
        ``map_box_start_xyz_px`` is the reference coordinate of the first flow
        sample in ``X, Y, Z`` order. SOFIMA patch-correlation vectors are
        patch-centered, so this is normally half the patch size.

        Parameters
        ----------
        sofima_flow_field_xyz_px : ArrayLike
            Relative SOFIMA flow field with channels X, Y, Z and spatial axes
            Z, Y, X.
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str
            Zero-based moving round index or identifier.
        map_stride_zyx_px : Sequence[float]
            Flow-field stride in reference pixels in Z, Y, X order.
        map_box_start_xyz_px : Sequence[float]
            Reference pixel coordinate of the first flow sample in X, Y, Z
            order.
        map_box_size_xyz_px : Sequence[float]
            Flow-field sample-lattice extent in X, Y, Z order, measured from
            ``map_box_start_xyz_px`` through the last stored map sample.
        reference_shape_zyx_px : Sequence[int]
            Reference image shape in Z, Y, X order.
        moving_shape_zyx_px : Sequence[int]
            Moving native image shape in Z, Y, X order.
        sofima_status : str, default="ok"
            Status reported by the SOFIMA estimator.
        valid_flow_vectors : int or None, default=None
            Number of valid local vectors before missing-vector fill.

        """
        attributes = {
            "registration_backend": "sofima",
            "map_box_size_xyz_px": np.asarray(
                map_box_size_xyz_px, dtype=np.float32
            ).tolist(),
            "reference_shape_zyx_px": np.asarray(
                reference_shape_zyx_px, dtype=np.int64
            ).tolist(),
            "moving_shape_zyx_px": np.asarray(
                moving_shape_zyx_px, dtype=np.int64
            ).tolist(),
            "sofima_status": str(sofima_status),
        }
        if valid_flow_vectors is not None:
            attributes["valid_flow_vectors"] = int(valid_flow_vectors)

        publish_sofima_field(
            self._tile_scene_path,
            f"{self._local_key(tile, round)}/deformable",
            sofima_flow_field_xyz_px,
            spacing_zyx_um=self._calibration["voxel_size_zyx_um"],
            stride_zyx_px=map_stride_zyx_px,
            start_xyz_px=map_box_start_xyz_px,
            extra_attributes=attributes,
        )

    def load_local_deconvolved_image(
        self,
        tile: int | str,
        *,
        round: int | str | None = None,
        bit: int | str | None = None,
        channel: int | None = None,
        return_future: bool | None = True,
    ) -> ImageRead | None:
        """Load a native-frame deconvolved acquisition image.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str or None
            Zero-based round index or identifier for channel selection.
        bit : int or str or None
            Zero-based bit index or identifier in place of a round.
        channel : int or None
            Zero-based optical channel in the round. None selects the fiducial.
        return_future : bool or None, default True
            True returns a future, False a NumPy array and None a lazy TensorStore.

        Returns
        -------
        numpy.ndarray or tensorstore.Future or tensorstore.TensorStore or None
            Deconvolved ZYX pixels, or None if unavailable.
        """
        path = self.local_image_path(
            tile, "decon_data", round=round, bit=bit, channel=channel
        )
        return self._read_native_image(path, return_future)

    def save_local_deconvolved_image(
        self,
        image: ArrayLike,
        tile: int | str,
        *,
        round: int | str | None = None,
        bit: int | str | None = None,
        channel: int | None = None,
        chunks: Sequence[int] | None = None,
        shards: Sequence[int] | None = None,
    ) -> None:
        """Save native-frame RLGC pixels.

        Parameters
        ----------
        image : ArrayLike
            Deconvolved ZYX image.
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str or None
            Zero-based round index or identifier for channel selection.
        bit : int or str or None
            Zero-based bit index or identifier in place of a round.
        channel : int or None
            Zero-based optical channel in the round. None selects the fiducial.
        chunks, shards : sequence of int or None
            Inner chunk and outer shard shapes. By default images are unsharded.
        """
        key = self._local_key(tile, round, bit, channel=channel)
        self._save_core_image(
            image, key, "decon_data", {}, chunks=chunks, shards=shards
        )

    def load_local_fiducial_image(
        self,
        tile: int | str,
        round: int | str,
        return_future: bool | None = True,
    ) -> ImageRead | None:
        """Load the best available native-frame fiducial image.

        Use the deconvolution when available, otherwise the corrected image.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        round : int or str
            Zero-based round index or identifier.
        return_future : bool or None, default True
            True returns a future, False a NumPy array and None a lazy TensorStore.

        Returns
        -------
        numpy.ndarray or tensorstore.Future or tensorstore.TensorStore or None
            Native ZYX pixels, or None if neither product exists.
        """
        scene = read_scene(self._tile_scene_path)
        path, _ = scene.native_sources(self._local_key(tile, round))
        return self._read_native_image(path, return_future)

    def load_local_readout_image(
        self,
        tile: int | str,
        bit: int | str,
        return_future: bool | None = True,
    ) -> ImageRead | None:
        """Load the best available native-frame readout bit image.

        When recorded, use the image supplied to the feature predictor.
        Otherwise prefer deconvolved data and fall back to corrected data.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        bit : int or str
            Zero-based bit index or identifier.
        return_future : bool or None, default True
            True returns a future, False a NumPy array and None a lazy TensorStore.

        Returns
        -------
        numpy.ndarray or tensorstore.Future or tensorstore.TensorStore or None
            The feature predictor input, or the best available readout image.
        """
        scene = read_scene(self._tile_scene_path)
        path, _ = scene.native_sources(self._local_key(tile, bit=bit))
        return self._read_native_image(path, return_future)

    def load_local_decode_images(
        self, tile: int | str, bit: int | str, return_future: bool | None = True
    ) -> tuple[ImageRead | None, ImageRead | None]:
        """Read the U-FISH input and prediction on the same native grid.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        bit : int or str
            Zero-based bit index or identifier.
        return_future : bool or None, default True
            True returns futures, False NumPy arrays and None lazy TensorStores.
        """
        scene = read_scene(self._tile_scene_path)
        source, prediction = scene.native_sources(self._local_key(tile, bit=bit))
        return (
            self._read_native_image(source, return_future),
            self._read_native_image(prediction, return_future),
        )

    def load_local_feature_predictor_image(
        self,
        tile: int | str,
        bit: int | str,
        return_future: bool | None = True,
    ) -> ImageRead | None:
        """Load the feature prediction image for one readout.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        bit : int or str
            Zero-based bit index or identifier.
        return_future : bool or None, default True
            True returns a future, False a NumPy array and None a lazy TensorStore.

        Returns
        -------
        feature_predictor_image : numpy.ndarray or tensorstore.Future or tensorstore.TensorStore or None
            Prediction image on the native readout grid.
        """
        path = self.local_image_path(tile, PREDICTOR_IMAGE, bit=bit)
        return self._read_native_image(path, return_future)

    def save_local_feature_predictor_image(
        self,
        feature_predictor_image: ArrayLike,
        tile: int | str,
        bit: int | str,
        *,
        chunks: Sequence[int] | None = None,
        shards: Sequence[int] | None = None,
        source_image: Literal["corrected_data", "decon_data"] | None = None,
    ) -> None:
        """Save the feature prediction image and the input used for decoding.

        Parameters
        ----------
        feature_predictor_image : ArrayLike
            Prediction image on the native readout grid.
        tile : int or str
            Zero-based tile index or identifier.
        bit : int or str
            Zero-based bit index or identifier.
        chunks, shards : Sequence[int] or None
            Inner chunk and outer shard shapes in pixel order. Defaults to
            library chunks without sharding.
        source_image : str or None
            Predictor input, either ``corrected_data`` or ``decon_data``.
            None leaves the input unspecified for manually supplied predictions.

        """
        key = self._local_key(tile, bit=bit)
        self._save_core_image(
            feature_predictor_image,
            key,
            PREDICTOR_IMAGE,
            {"source_image": source_image} if source_image else {},
            chunks=chunks,
            shards=shards,
        )

    def load_local_feature_predictor_spots(
        self,
        tile: int | str,
        bit: int | str,
    ) -> pd.DataFrame | None:
        """Load the predicted spots and features for one readout.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        bit : int or str
            Zero-based bit index or identifier.

        Returns
        -------
        feature_predictor_localizations : pandas.DataFrame or None
            Per-spot measurements for this tile and bit, or None if absent.
        """
        path = self.local_feature_predictor_spots_path(tile, bit)
        return pd.read_parquet(path) if path.exists() else None

    def save_local_feature_predictor_spots(
        self,
        spot_df: pd.DataFrame,
        tile: int | str,
        bit: int | str,
    ) -> None:
        """Save the predicted spots and features for one readout.

        Parameters
        ----------
        spot_df : pd.DataFrame
            Per-spot measurements for this tile and bit.
        tile : int or str
            Zero-based tile index or identifier.
        bit : int or str
            Zero-based bit index or identifier.
        """
        path = self.local_feature_predictor_spots_path(tile, bit)
        path.parent.mkdir(parents=True, exist_ok=True)
        spot_df.to_parquet(path, index=False)

    def load_global_coord_xforms_um(
        self,
        tile: int | str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[None, None, None]:
        """Load the tile's world correction and decoder grid.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.

        Returns
        -------
        affine_zyx_um : numpy.ndarray or None
            Homogeneous 4x4 correction after stage and camera mapping.
        origin_zyx_um : numpy.ndarray or None
            Native grid origin in ZYX micrometers before camera mapping.
        spacing_zyx_um : numpy.ndarray or None
            Native voxel spacing in ZYX micrometers. All three results are
            None until global registration is complete for this tile.
        """
        tile_id = _acquisition_id(self.tile_ids, tile)
        transforms = read_scene(self._tile_scene_path).transforms
        affine = transforms[f"{tile_id}/global"]
        origin = transforms[f"{tile_id}/decoder_origin"]
        spacing = transforms[f"{tile_id}/decoder_spacing"]
        if not (
            isinstance(affine, v06.AffineTransformation)
            and isinstance(origin, v06.TranslationTransformation)
            and isinstance(spacing, v06.ScaleTransformation)
        ):
            return None, None, None
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3] = affine.affine
        return (
            matrix,
            np.asarray(origin.translation, dtype=np.float32),
            np.asarray(spacing.scale),
        )

    def save_global_coord_xforms_um(
        self,
        affine_zyx_um: ArrayLike,
        origin_zyx_um: ArrayLike,
        spacing_zyx_um: ArrayLike,
        tile: int | str,
    ) -> None:
        """Save global registration transform for one tile.

        Parameters
        ----------
        affine_zyx_um : ArrayLike
            Final 4x4 registration correction in physical Z, Y, X coordinates,
            applied after the separately stored camera-to-stage transform.
        origin_zyx_um : ArrayLike
            Native image origin in Z, Y, X micrometers, before camera mapping.
        spacing_zyx_um : ArrayLike
            Native Z, Y, X voxel spacing in micrometers.
        tile : int or str
            Zero-based tile index or identifier.
        """
        tile_id = _acquisition_id(self.tile_ids, tile)

        matrix = np.asarray(affine_zyx_um, dtype=np.float32)
        origin = np.asarray(origin_zyx_um, dtype=np.float32)
        spacing = round_spacing_um(spacing_zyx_um)
        with edit_scene(self._tile_scene_path) as scene:
            scene.set_transform(
                f"{tile_id}/global",
                v06.AffineTransformation(affine=matrix[:3].tolist()),
            )
            scene.set_transform(
                f"{tile_id}/decoder_origin",
                v06.TranslationTransformation(translation=origin.tolist()),
            )
            scene.set_transform(
                f"{tile_id}/decoder_spacing",
                v06.ScaleTransformation(scale=spacing.tolist()),
            )

    def save_global_fiducial_projection(
        self,
        projection: ArrayLike,
        affine_zyx_um: ArrayLike,
        origin_zyx_um: ArrayLike,
        spacing_zyx_um: ArrayLike,
    ) -> None:
        """Write the fused YX projection in its own NGFF 0.6 Scene.

        The projection has no measured Z. Its world link uses pixel Z=10
        on the original 3D grid, matching the ROI coordinate calculation.

        Replacing the projection also clears the Cellpose labels and outlines.

        Parameters
        ----------
        projection : ArrayLike
            Two-dimensional YX projection pixels.
        affine_zyx_um : ArrayLike
            Homogeneous 4-by-4 affine for the original fused grid.
        origin_zyx_um : ArrayLike
            Original fused-grid origin in ZYX micrometers.
        spacing_zyx_um : ArrayLike
            Original fused-grid spacing in ZYX micrometers.
        """
        pixels = np.asarray(projection)
        affine = np.asarray(affine_zyx_um, dtype=np.float32)
        origin = np.asarray(origin_zyx_um, dtype=np.float32)
        spacing = round_spacing_um(spacing_zyx_um)
        image = self._image_model(pixels.shape, spacing, origin)
        attrs = {
            "affine_zyx_um": affine.tolist(),
            "origin_zyx_um": origin.tolist(),
            "spacing_zyx_um": spacing.tolist(),
        }
        path = add_scene_image(
            self.fiducial_projection_path(),
            "projection/fiducial",
            image,
            affine_zyx_um=affine,
            missing_z_origin_um=float(origin[0] + 10 * spacing[0]),
        )
        write_image(
            path,
            image,
            pixels,
            writer="tensorstore",
            overwrite=True,
            extra_attributes=attrs,
        )
        # Labels live under the projection. The associated ROIs live outside it.
        self.cellpose_pixel_rois_path().unlink(missing_ok=True)
        self.cellpose_global_rois_path().unlink(missing_ok=True)
        self.cellpose_outlines_path().unlink(missing_ok=True)
        self.datastore_state = {"SegmentedCells": False}

    def load_global_fiducial_projection(
        self, return_future: bool | None = True
    ) -> tuple[ImageRead, np.ndarray, np.ndarray, np.ndarray] | None:
        """Read the projection and its original fused 3D ROI coordinate metadata.

        Parameters
        ----------
        return_future : bool or None, default True
            True returns a TensorStore read future, False a NumPy array, and
            None a sliceable TensorStore handle.

        Returns
        -------
        tuple or None
            YX pixels, affine, and ZYX origin and spacing in micrometers.
            None if the projection is absent.
        """
        path = self.fiducial_projection_path()
        if not path.exists():
            return None
        group = open_group(self.fiducial_projection_image_path())
        attrs = self.load_image_metadata(group)
        return (
            read_array(self._image_array(group), return_future),
            np.asarray(attrs["affine_zyx_um"], dtype=np.float32),
            np.asarray(attrs["origin_zyx_um"], dtype=np.float32),
            np.asarray(attrs["spacing_zyx_um"]),
        )

    def segmentation_fusion_type(self, role: str) -> str:
        """Return the fused product for a segmentation role without duplication.

        Parameters
        ----------
        role : {'nucleus', 'cell'}
            Segmentation role. Roles that share a stain use the cell volume.
        """
        sources = self.segmentation_sources
        source = sources.get(role)
        if source == (0, 0):
            return "fiducial"
        return "cell" if source and source == sources.get("cell") else role

    def load_global_fused_image(
        self,
        fusion_type: str = "fiducial",
        return_future: bool | None = True,
    ) -> tuple[ImageRead, dict[str, Any]] | None:
        """Load a library-produced fused image and its metadata through the datastore.

        ``return_future=None`` provides a lazy TensorStore for consumers such as
        the fused viewer and TIFF export. ``all_channels`` selects the
        full-resolution fusion.

        Parameters
        ----------
        fusion_type : str, default "fiducial"
            "fiducial", "nucleus", "cell", or "all_channels".
        return_future : bool or None, default True
            True returns a TensorStore read future, False a NumPy array, and
            None a sliceable TensorStore handle.

        Returns
        -------
        tuple or None
            Fused image and image metadata, or None when unavailable.
        """
        image_path = self.fused_image_path(fusion_type)
        if image_path is None:
            return None
        group = open_group(image_path)
        return read_array(
            self._image_array(group), return_future
        ), self.load_image_metadata(group)

    def save_global_fused_image(
        self,
        fused_image: ArrayLike,
        affine_zyx_um: ArrayLike,
        origin_zyx_um: ArrayLike,
        spacing_zyx_um: ArrayLike,
        fusion_type: str = "fiducial",
    ) -> None:
        """Publish a fused image on the supplied world grid.

        Parameters
        ----------
        fused_image : ArrayLike
            Fused pixels in YX, ZYX, CZYX, or TCZYX order, stored as uint16.
        affine_zyx_um : ArrayLike
            Homogeneous 4x4 fused-to-world transform in ZYX micrometers.
        origin_zyx_um : ArrayLike
            Fused grid origin in ZYX micrometers.
        spacing_zyx_um : ArrayLike
            Caller-selected fused voxel spacing in Z, Y, X microns.
        fusion_type : str, default "fiducial"
            "fiducial", "nucleus", "cell", or "all_channels".

        """
        pixels = np.asarray(fused_image, dtype=np.uint16)
        origin = np.asarray(origin_zyx_um, dtype=np.float32)
        spacing = round_spacing_um(spacing_zyx_um)
        model = self._image_model(pixels.shape, spacing, origin)
        path = self.add_fused_image(
            fusion_type,
            model,
            scene_affine=affine_zyx_um,
            missing_z_origin_um=float(origin[0]),
        )
        write_image(
            path,
            model,
            pixels,
            writer="tensorstore",
            overwrite=True,
            chunks=self._default_chunks(pixels.shape, fused=True),
            extra_attributes={
                "affine_zyx_um": np.asarray(affine_zyx_um, dtype=np.float32).tolist(),
                "origin_zyx_um": origin.tolist(),
                "spacing_zyx_um": spacing.tolist(),
            },
        )

    def load_local_decoded_spots(
        self,
        tile: int | str,
        decode_run_key: str | None = None,
    ) -> pd.DataFrame | None:
        """Load decoded spots and features for one tile.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.
        decode_run_key : str or None, default None
            Optional decoded-output run key.

        Returns
        -------
        tile_features : pandas.DataFrame or None
            Decoded spots and features for one tile.
        """
        tile_id = _acquisition_id(self.tile_ids, tile)

        path = self._decode_path("tiles", decode_run_key) / f"{tile_id}.parquet"
        return pd.read_parquet(path) if path.exists() else None

    def save_local_decoded_spots(
        self,
        features_df: pd.DataFrame,
        tile: int | str,
        decode_run_key: str | None = None,
    ) -> None:
        """Save decoded spots and features for one tile.

        Parameters
        ----------
        features_df : pd.DataFrame
            Decoded spots and features for one tile.
        tile : int or str
            Zero-based tile index or identifier.
        decode_run_key : str or None, default None
            Optional decoded-output run key.
        """
        tile_id = _acquisition_id(self.tile_ids, tile)

        root = self._decode_path("tiles", decode_run_key)
        root.mkdir(parents=True, exist_ok=True)
        features_df.to_parquet(
            root / f"{tile_id}.parquet", engine="pyarrow", index=False
        )

    def load_global_filtered_decoded_spots(
        self,
        decode_run_key: str | None = None,
        gene_ids: Collection[str] | None = None,
        columns: Collection[str] | None = None,
    ) -> pd.DataFrame | None:
        """Load all decoded and filtered spots.

        Parameters
        ----------
        decode_run_key : str or None, default None
            Optional decoded-output run key.
        gene_ids : Collection[str] or None, default None
            Optional gene ids to load.
        columns : Collection[str] or None, default None
            Optional columns to load.

        Returns
        -------
        all_tiles_filtered : pandas.DataFrame or None
            All decoded and filtered spots.
        """
        import pyarrow.compute as pc

        path = (
            self._decode_path("global_filtered", decode_run_key)
            / "decoded_features.parquet"
        )
        if not path.exists():
            return None
        filters = None
        if gene_ids is not None:
            # An empty Arrow value set has null type and cannot match a string column.
            ids = [str(gene) for gene in gene_ids]
            filters = pc.field("gene_id").isin(ids) if ids else pc.scalar(False)
        return pd.read_parquet(
            path,
            engine="pyarrow",
            columns=None if columns is None else list(columns),
            filters=filters,
        )

    def save_global_filtered_decoded_spots(
        self,
        filtered_decoded_df: pd.DataFrame,
        decode_run_key: str | None = None,
    ) -> None:
        """Save all decoded and filtered spots.

        Parameters
        ----------
        filtered_decoded_df : pd.DataFrame
            All decoded and filtered spots.
        decode_run_key : str or None, default None
            Optional decoded-output run key.
        """
        root = self._decode_path("global_filtered", decode_run_key)
        root.mkdir(parents=True, exist_ok=True)
        filtered_decoded_df.to_parquet(
            root / "decoded_features.parquet", engine="pyarrow", index=False
        )
        filtered_decoded_df.to_csv(root / "decoded_features.csv.gz", index=False)

    def load_global_cellpose_outlines(self) -> dict[int, np.ndarray] | None:
        """Load Cellpose projection outlines from GeoJSON.

        Returns
        -------
        dict of int to numpy.ndarray or None
            Global XY vertices by cell ID, or None if the file is absent.
        """
        path = self.cellpose_outlines_path()
        if not path.is_file():
            return None
        with path.open(encoding="utf-8") as file:
            return {
                feature["properties"]["cell_id"]: np.asarray(
                    feature["geometry"]["coordinates"][0]
                )
                for feature in json.load(file)["features"]
            }

    def load_global_cellpose_roi_zip(self) -> dict[int, np.ndarray] | None:
        """Load global Cellpose outlines from an ImageJ ROI zip.

        Returns
        -------
        dict of int to numpy.ndarray or None
            Global XY vertices keyed by one-based ROI index. An existing empty
            archive represents an empty segmentation.
        """
        from roifile import roiread

        path = self.cellpose_global_rois_path()
        if not path.is_file():
            return None
        rois = cast("list[ImagejRoi]", roiread(path))
        return {
            idx: np.asarray(roi.coordinates(), dtype=float)
            for idx, roi in enumerate(rois, start=1)
        }

    def load_global_cellpose_boundaries(self) -> dict[int, np.ndarray] | None:
        """Use global XY outlines from GeoJSON only when the ROI archive is absent."""
        outlines = self.load_global_cellpose_roi_zip()
        return self.load_global_cellpose_outlines() if outlines is None else outlines

    def _proseg_3d_root(self, run_name: str | None = None) -> Path:
        """Locate one Proseg 3D run.

        Parameters
        ----------
        run_name : str or None
            Run subdirectory. None or "default" selects the top-level output.
        """
        root = self._datastore_path / "proseg/3D"
        return root if run_name in (None, "default") else root / run_name

    def list_proseg_3d_runs(self) -> list[str]:
        """List available Proseg 3D output runs.

        Returns
        -------
        proseg_runs : list[str]
            Available Proseg 3D run names. The direct ``proseg/3D`` output is
            named ``"default"``.
        """
        root = self._proseg_3d_root()
        return sorted(
            "default" if run == root else run.name
            for run in (root, *root.glob("*/"))
            if (run / "transcript_metadata_3D.csv.gz").is_file()
            and (run / "cell_polygons_3D.geojson.gz").is_file()
        )

    def load_proseg_transcripts_3d(
        self,
        run_name: str | None = None,
    ) -> pd.DataFrame | None:
        """Load Proseg 3D transcript metadata.

        Parameters
        ----------
        run_name : str or None, default None
            Proseg run name. ``None`` or ``"default"`` selects ``proseg/3D``.

        Returns
        -------
        transcripts : pandas.DataFrame or None
            Proseg transcript metadata.
        """
        path = self._proseg_3d_root(run_name) / "transcript_metadata_3D.csv.gz"
        return pd.read_csv(path) if path.is_file() else None

    def load_proseg_cell_polygons_3d(
        self,
        run_name: str | None = None,
    ) -> dict[int | str, np.ndarray] | None:
        """Load Proseg 3D refined cell polygons.

        Parameters
        ----------
        run_name : str or None, default None
            Proseg run name. ``None`` or ``"default"`` selects ``proseg/3D``.

        Returns
        -------
        polygons : dict[int | str, np.ndarray] or None
            XY vertices of the ring with the most points for each cell.
        """
        path = self._proseg_3d_root(run_name) / "cell_polygons_3D.geojson.gz"
        if not path.is_file():
            return None
        with gzip.open(path, "rt", encoding="utf-8") as file:
            geojson = json.load(file)

        polygons: dict[int | str, np.ndarray] = {}
        for idx, feature in enumerate(geojson.get("features", [])):
            properties = feature.get("properties", {})
            cell_id = properties.get("cell", idx)
            geometry = feature.get("geometry", {})
            coordinates = geometry.get("coordinates", [])
            rings: list[np.ndarray] = []
            if geometry.get("type") == "Polygon":
                rings.extend(np.asarray(ring, dtype=float) for ring in coordinates)
            elif geometry.get("type") == "MultiPolygon":
                for polygon in coordinates:
                    rings.extend(np.asarray(ring, dtype=float) for ring in polygon)
            if rings:
                polygons[cell_id] = max(rings, key=len)

        return polygons

    def baysor_3d_available(self) -> bool:
        """Return whether Baysor 3D molecules and cell boundaries are present."""
        baysor_root = self._datastore_path / "baysor/3D"
        return (baysor_root / "molecules.parquet").is_file() and (
            baysor_root / "cell_boundaries_3d.parquet"
        ).is_file()

    def load_baysor_molecules_3d(self) -> pd.DataFrame | None:
        """
        Load Baysor 3D molecule assignments.

        Returns
        -------
        pandas.DataFrame or None
            Baysor molecule table, if present.
        """
        path = self._datastore_path / "baysor/3D/molecules.parquet"
        return pd.read_parquet(path) if path.is_file() else None

    def load_baysor_cell_boundaries_3d(self) -> pd.DataFrame | None:
        """
        Load Baysor 3D cell boundary polygons.

        Returns
        -------
        pandas.DataFrame or None
            Baysor cell boundary table, if present.
        """
        path = self._datastore_path / "baysor/3D/cell_boundaries_3d.parquet"
        return pd.read_parquet(path) if path.is_file() else None

    def load_global_cellpose_segmentation_image(
        self,
        return_future: bool | None = True,
    ) -> ImageRead | None:
        """Load Cellpose labels on the fiducial YX projection grid.

        Parameters
        ----------
        return_future : bool or None, default True
            True returns a future, False a NumPy array and None a lazy TensorStore.

        Returns
        -------
        numpy.ndarray or tensorstore.Future or tensorstore.TensorStore or None
            Integer YX labels, or None before segmentation.
        """
        if not self.fiducial_projection_path().exists():
            return None
        labels = self.fiducial_projection_image_path() / "labels"
        if not labels.exists():
            return None
        group = cast("v06.LabelsGroup", open_group(labels).ome_metadata(strict=True))
        return read_array(self._image_array(labels / group.labels[0]), return_future)

    def save_global_cellpose_segmentation_image(
        self, cellpose_image: ArrayLike
    ) -> None:
        """Store Cellpose labels with the fiducial projection's NGFF coordinates.

        Parameters
        ----------
        cellpose_image : ArrayLike
            Integer labels on the projection's YX pixel grid.
        """
        image = self.fiducial_projection_image_path()
        projection = cast("v06.Image", open_group(image).ome_metadata(strict=True))
        model = v06.LabelImage(
            multiscales=projection.multiscales,
            image_label=v06.ImageLabel(source=v06.LabelSource()),
        )
        labels = LabelsBuilder(image / "labels", writer="tensorstore", overwrite=True)
        labels.write_label("cellpose", model, np.asarray(cellpose_image))
