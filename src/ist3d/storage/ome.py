"""Create OME-NGFF Scenes through yaozarrs."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import numpy as np
from tensorstore import Future, TensorStore
from yaozarrs import open_group, v06
from yaozarrs.write.v06 import write_image, write_scene

from ist3d import __version__
from ist3d.storage._scene_update import SceneState, read_scene, update_scene

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

    from numpy.typing import ArrayLike
    from yaozarrs._zarr import ZarrArray


# The datastore exposes eager, asynchronous and lazy reads of the same pixels.
type ImageRead = np.ndarray | Future[np.ndarray] | TensorStore


class ConcurrentSceneUpdateError(RuntimeError):
    """A Scene product or transform changed after a worker read it."""


def read_array(array: ZarrArray, return_future: bool | None) -> ImageRead:
    """Read an image or displacement array through yaozarrs and TensorStore.

    Parameters
    ----------
    array : yaozarrs._zarr.ZarrArray
        NGFF dataset in stored axis order.
    return_future : bool or None
        True starts an asynchronous read, False waits for the NumPy array,
        and None returns the lazy TensorStore handle.
    """
    store = array.to_tensorstore()
    if return_future is None:
        return store
    future = store.read()
    return future if return_future else future.result()


def initialize_scene(path: Path) -> None:
    """Create an empty Scene before acquisition coordinates are known.

    The world identity keeps the Scene valid until acquisition is configured.
    The writer refuses existing destinations so it cannot replace a live Scene.

    Parameters
    ----------
    path : Path
        Destination for the new Scene.
    """
    system = v06.CoordinateSystem(
        name="world",
        axes=[v06.SpaceAxis(name=axis, unit="micrometer") for axis in "zyx"],
    )
    reference = v06.CoordinateSystemRef(name=system.name)
    scene = v06.Scene(
        scene=v06.SceneDef(
            coordinateSystems=[system],
            coordinateTransformations=[
                v06.IdentityTransformation(input=reference, output=reference)
            ],
        )
    )
    write_scene(
        path,
        scene,
        {},
        extra_attributes={"ist3d": {"schema_version": __version__}},
        writer="tensorstore",
        overwrite=False,
    )


def publish_acquisition_scene(
    path: Path,
    tile_ids: Sequence[str],
    bit_ids: Sequence[str],
    experiment_order: Mapping[str, list[int]],
    auxiliary_by_round: Mapping[str, Sequence[str]],
) -> None:
    """Replace a newly initialized Scene with its pending acquisition graph.

    Parameters
    ----------
    path : Path
        Existing initialized Scene path.
    tile_ids : Sequence[str]
        Stored tile identifiers.
    bit_ids : Sequence[str]
        Bit identifiers in barcode order.
    experiment_order : Mapping[str, list[int]]
        Round identifiers mapped to rows of one-based round and bit numbers.
        Zero marks a channel without a readout bit.
    auxiliary_by_round : Mapping of str to sequence of str
        Nonbarcoded optical-channel identifiers with native round relationships.
    """
    axes = [v06.SpaceAxis(name=axis, unit="micrometer") for axis in "zyx"]
    systems: dict[str, v06.CoordinateSystem] = {}
    transforms: dict[str, v06.IdentityTransformation] = {}

    def add_system(name: str) -> str:
        """Add a shared frame for the acquisition transform graph.

        Parameters
        ----------
        name : str
            Unique coordinate system name within the acquisition Scene.
        """
        systems[name] = v06.CoordinateSystem(name=name, axes=axes)
        return name

    def add_identity(name: str, source: str, target: str) -> None:
        """Reserve a relationship until its registration is calculated.

        Parameters
        ----------
        name : str
            Registration step in the Scene.
        source : str
            Input coordinate system name.
        target : str
            Output coordinate system name.
        """
        transforms[name] = v06.IdentityTransformation(
            name=name,
            input=v06.CoordinateSystemRef(name=source),
            output=v06.CoordinateSystemRef(name=target),
        )

    reference_round = next(iter(experiment_order))
    metadata = {}
    round_links: dict[str, str] = {}
    for tile in tile_ids:
        reference = add_system(f"{tile}/reference")
        stage = add_system(f"{tile}/{reference_round}/after_stage")
        camera = add_system(f"{tile}/{reference_round}/after_camera")
        add_identity(f"{tile}/{reference_round}/stage", reference, stage)
        add_identity(f"{tile}/{reference_round}/camera", stage, camera)
        add_identity(f"{tile}/global", camera, "world")
        # The decoder starts at its own grid origin before camera rotation.
        pixel_grid = f"{tile}/decoder_pixels"
        systems[pixel_grid] = v06.CoordinateSystem(
            name=pixel_grid, axes=[v06.SpaceAxis(name=axis) for axis in "zyx"]
        )
        scaled_grid = add_system(f"{tile}/decoder_scaled")
        add_identity(f"{tile}/decoder_spacing", pixel_grid, scaled_grid)
        add_identity(f"{tile}/decoder_origin", scaled_grid, stage)

        for round_id, row in experiment_order.items():
            # Keep zero slots for camera channel lookup, including auxiliary stains.
            metadata[f"fiducial/{tile}/{round_id}"] = {"bit_linker": row[1:]}
            bits = [bit_ids[n - 1] for n in row[1:] if n > 0]
            for bit in bits:
                round_links.setdefault(f"{tile}/{bit}", round_id)
            prefix = f"{tile}/{round_id}"
            deformed = add_system(f"{prefix}/deformed")
            moving = add_system(f"{prefix}/moving")
            add_identity(f"{prefix}/deformable", reference, deformed)
            add_identity(f"{prefix}/local", moving, deformed)
            if round_id != reference_round:
                measured_stage = add_system(f"{prefix}/after_stage")
                measured_camera = add_system(f"{prefix}/after_camera")
                add_identity(f"{prefix}/stage", moving, measured_stage)
                add_identity(f"{prefix}/camera", measured_stage, measured_camera)
            for bit in [*bits, *auxiliary_by_round.get(round_id, ())]:
                native = add_system(f"{prefix}/{bit}/native")
                add_identity(f"{prefix}/{bit}/chromatic", native, moving)

    def update(scene: SceneState) -> None:
        """Set up the acquisition before writing the first image.

        Parameters
        ----------
        scene : SceneState
            Tile Scene with the world coordinate system.
        """
        attrs = scene.attrs["ist3d"]
        if "round_links" not in attrs:
            scene.systems.update(systems)
            scene.transforms.update(transforms)
            attrs.update(entity_metadata=metadata, round_links=round_links)

    update_scene(path, update)


def publish_transforms(
    path: Path, replacements: Mapping[str, v06.CoordinateTransformation]
) -> None:
    """Publish related registration transforms in their existing Scene frames.

    Parameters
    ----------
    path : Path
        Acquisition Scene path.
    replacements : mapping of str to yaozarrs.v06.CoordinateTransformation
        New transform values keyed by their names in the acquisition Scene.
    """
    transforms = read_scene(path).transforms
    previous = {name: transforms[name] for name in replacements}

    def update(scene: SceneState) -> None:
        """Keep each transform's acquisition frames.

        Parameters
        ----------
        scene : SceneState
            Tile Scene being edited.
        """
        for name, transform in replacements.items():
            old = previous[name]
            if scene.transforms[name] != old:
                raise ConcurrentSceneUpdateError(f"Transform {name!r} has changed.")
            scene.transforms[name] = transform.model_copy(
                update={"name": name, "input": old.input, "output": old.output}
            )

    update_scene(path, update)


def update_chromatic_metadata(
    path: Path,
    *,
    calibration: Mapping[str, Any] | None = None,
    wavelength: tuple[str, str, tuple[float, float]] | None = None,
) -> None:
    """Update wavelength links and optimizer transforms together.

    Parameters
    ----------
    path : Path
        Acquisition Scene path.
    calibration : Mapping[str, Any] or None
        Updated optimizer chromatic calibration, if supplied.
    wavelength : tuple or None
        Tile identifier, bit identifier, and excitation/emission wavelengths
        in micrometers, if updating a readout link.
    """
    from ist3d.utils.decode_warping import optimizer_chromatic_affine

    def update(scene: SceneState) -> None:
        """Apply the optimizer estimate to all affected readouts.

        Parameters
        ----------
        scene : SceneState
            Tile Scene being edited.
        """
        state = scene.attrs["ist3d"]
        wavelengths = state.setdefault("readout_wavelengths_um", {})
        if wavelength is not None:
            tile, bit, values = wavelength
            wavelengths[f"{tile}/{bit}"] = list(values)
        if calibration is not None:
            state["chromatic_calibration"] = dict(calibration)
        current_calibration = state.get("chromatic_calibration", {})
        for name, transform in scene.transforms.items():
            if not name.endswith("/chromatic"):
                continue
            tile, _, bit, _ = name.split("/")
            if (
                wavelength is not None
                and calibration is None
                and (tile, bit) != wavelength[:2]
            ):
                continue
            pair = wavelengths.get(f"{tile}/{bit}")
            matrix = (
                optimizer_chromatic_affine(current_calibration, pair[1])
                if pair
                else None
            )
            if matrix is None:
                scene.transforms[name] = v06.IdentityTransformation(
                    name=name, input=transform.input, output=transform.output
                )
            else:
                scene.transforms[name] = v06.AffineTransformation(
                    name=name,
                    input=transform.input,
                    output=transform.output,
                    affine=matrix[:3].tolist(),
                )

    update_scene(path, update)


def publish_sofima_field(
    path: Path,
    transform_name: str,
    field_xyz_px: ArrayLike,
    *,
    spacing_zyx_um: Sequence[float],
    stride_zyx_px: Sequence[float],
    start_xyz_px: Sequence[float],
    extra_attributes: dict[str, Any],
) -> None:
    """Store the existing XYZ-pixel field using NGFF displacement models.

    Parameters
    ----------
    path : Path
        Acquisition Scene path.
    transform_name : str
        Name of the round's deformable transform in the Scene.
    field_xyz_px : ArrayLike
        Displacement field with XYZ pixel components and ZYX spatial axes.
    spacing_zyx_um : Sequence[float]
        Image pixel spacing in ZYX micrometers.
    stride_zyx_px : Sequence[float]
        Field lattice stride in ZYX pixels.
    start_xyz_px : Sequence[float]
        Field lattice origin in XYZ pixels.
    extra_attributes : dict[str, Any]
        Registration and lattice metadata stored with the field image.
    """
    field = np.asarray(field_xyz_px, dtype=np.float32)
    spacing = np.asarray(spacing_zyx_um, dtype=np.float64)
    stride = np.asarray(stride_zyx_px, dtype=np.float64)
    start = np.asarray(start_xyz_px, dtype=np.float64)

    group = read_scene(path)
    previous = group.transforms[transform_name]
    to_pixels_name = f"{transform_name}/to_pixels"
    to_physical_name = f"{transform_name}/to_physical"
    input_pixels = f"{transform_name}/input_xyz_px"
    output_pixels = f"{transform_name}/output_xyz_px"
    if isinstance(previous, v06.IdentityTransformation):
        physical_input, physical_output = previous.input, previous.output
    else:
        physical_input = group.transforms[to_pixels_name].input
        physical_output = group.transforms[to_physical_name].output

    # Axis 0 holds XYZ displacement components. Reverse only the ZYX grid
    # axes when mapping the stored lattice to SOFIMA pixel coordinates.
    system = v06.CoordinateSystem(
        name="intrinsic",
        axes=[
            v06.Axis(name="d", type="displacement", discrete=True),
            *[v06.SpaceAxis(name=axis) for axis in "zyx"],
        ],
    )
    xyz_system = v06.CoordinateSystem(
        name="xyz_lattice",
        axes=[
            v06.Axis(name="d", type="displacement", discrete=True),
            *[v06.SpaceAxis(name=axis) for axis in "xyz"],
        ],
    )
    dataset_path = "field"
    image = v06.Image(
        multiscales=[
            v06.Multiscale(
                coordinateSystems=[system, xyz_system],
                coordinateTransformations=[
                    v06.MapAxisTransformation(
                        input=v06.CoordinateSystemRef(name=system.name),
                        output=v06.CoordinateSystemRef(name=xyz_system.name),
                        mapAxis=[0, 3, 2, 1],
                    )
                ],
                datasets=[
                    v06.Dataset(
                        path=dataset_path,
                        coordinateTransformations=[
                            v06.SequenceTransformation(
                                input=v06.CoordinateSystemRef(path=dataset_path),
                                output=v06.CoordinateSystemRef(name=system.name),
                                transformations=[
                                    v06.ScaleTransformation(
                                        scale=[1, *stride.tolist()]
                                    ),
                                    v06.TranslationTransformation(
                                        translation=[0, *start[::-1].tolist()]
                                    ),
                                ],
                            )
                        ],
                    )
                ],
            )
        ]
    )
    from yaozarrs.write._common._groups import _ensure_parent_groups

    round_name = transform_name.removesuffix("/deformable").replace("/", "_")
    relative_path = f"coordinateTransformations/field_{round_name}_{uuid4().hex}"
    _ensure_parent_groups(path, relative_path)
    write_image(
        path / relative_path,
        image,
        field,
        writer="tensorstore",
        extra_attributes=extra_attributes,
    )
    spacing_xyz = spacing[::-1]
    to_pixels = v06.SequenceTransformation(
        name=to_pixels_name,
        input=physical_input,
        output=v06.CoordinateSystemRef(name=input_pixels),
        transformations=[
            v06.MapAxisTransformation(mapAxis=[2, 1, 0]),
            v06.ScaleTransformation(scale=(1 / spacing_xyz).tolist()),
        ],
    )
    deformation = v06.DisplacementsTransformation(
        name=transform_name,
        input=v06.CoordinateSystemRef(name=input_pixels),
        output=v06.CoordinateSystemRef(name=output_pixels),
        path=relative_path,
    )
    to_physical = v06.SequenceTransformation(
        name=to_physical_name,
        input=v06.CoordinateSystemRef(name=output_pixels),
        output=physical_output,
        transformations=[
            v06.ScaleTransformation(scale=spacing_xyz.tolist()),
            v06.MapAxisTransformation(mapAxis=[2, 1, 0]),
        ],
    )

    def update(scene: SceneState) -> None:
        """Connect the XYZ pixel lattice to the round's physical frames.

        Parameters
        ----------
        scene : SceneState
            Tile Scene being edited.
        """
        if scene.transforms[transform_name] != previous:
            raise ConcurrentSceneUpdateError(
                f"Transform {transform_name!r} has changed."
            )
        for name in (input_pixels, output_pixels):
            scene.systems[name] = v06.CoordinateSystem(
                name=name, axes=[v06.SpaceAxis(name=axis) for axis in "xyz"]
            )
        scene.transforms[to_pixels_name] = to_pixels
        scene.transforms[transform_name] = deformation
        scene.transforms[to_physical_name] = to_physical

    update_scene(path, update)


@contextmanager
def scene_image(
    path: Path,
    selection: str,
    frame: str,
    image: v06.Image,
    *,
    affine_zyx_um: ArrayLike | None = None,
    missing_z_origin_um: float = 0,
) -> Generator[Path]:
    """Link a completed image to its frame in an existing Scene.

    Parameters
    ----------
    path : Path
        Scene directory.
    selection : str
        Image name in the Scene, such as tile0000/bit001/corrected_data.
    frame : str
        Target coordinate system in the Scene.
    image : yaozarrs.v06.Image
        Intrinsic coordinates of the image being written.
    affine_zyx_um : ArrayLike or None, default None
        Homogeneous 4x4 image-to-Scene affine in ZYX micrometers.
    missing_z_origin_um : float, default 0
        Z coordinate in micrometers for a YX projection.

    Yields
    ------
    Path
        New image directory for yaozarrs or the MVS block writer.
    """
    previous = read_scene(path).transforms.get(selection)
    # Lazy readers may still be using the previous pixels during a replacement.
    relative_path = f"image_{selection.replace('/', '_')}_{uuid4().hex}.ome.zarr"
    yield path / relative_path

    intrinsic = image.multiscales[0].intrinsic_coordinate_system
    source = v06.CoordinateSystemRef(name=intrinsic.name, path=relative_path)
    target = v06.CoordinateSystemRef(name=frame)
    axes = [axis.name for axis in intrinsic.axes]
    dropped = [index for index, axis in enumerate(axes) if axis in ("t", "c")]
    # All acquisition and world frames are ZYX, including for YX projections.
    created = [0] if "z" not in axes else None
    steps: list[v06.CoordinateTransformation] = []
    if dropped or created:
        steps.append(
            v06.ProjectAxisTransformation(
                droppedInputs=dropped or None, createdOutputs=created
            )
        )
    if created and missing_z_origin_um:
        steps.append(
            v06.TranslationTransformation(
                translation=[float(missing_z_origin_um), 0, 0]
            )
        )
    if affine_zyx_um is not None:
        affine = np.asarray(affine_zyx_um, dtype=np.float32)
        # NGFF omits the homogeneous row of the stored 4x4 affine.
        steps.append(v06.AffineTransformation(affine=affine[:3].tolist()))
    if not steps:
        link = v06.IdentityTransformation()
    elif len(steps) == 1:
        link = steps[0]
    else:
        link = v06.SequenceTransformation(transformations=steps)
    link = link.model_copy(
        update={"name": selection, "input": source, "output": target}
    )

    def update(scene: SceneState) -> None:
        """Switch the link after all image levels have been written.

        Parameters
        ----------
        scene : SceneState
            Destination Scene being edited.
        """
        if scene.transforms.get(selection) != previous:
            raise ConcurrentSceneUpdateError(f"Image {selection!r} has changed.")
        # A new fiducial grid replaces the stains in this downsampled Scene.
        if selection == "fused/fiducial":
            scene.transforms.clear()
        scene.transforms[selection] = link

    update_scene(path, update)


def projection_label_names(path: Path) -> list[str]:
    """Read published label names, or an empty list before the first segmentation.

    Parameters
    ----------
    path : Path
        Labels group of the fiducial projection image.
    """
    if not path.exists():
        return []
    labels = cast("v06.LabelsGroup", open_group(path).ome_metadata(strict=True))
    return labels.labels


def publish_projection_labels(path: Path, labels: ArrayLike) -> None:
    """Stage labels before publication because yaozarrs lists them before writing.

    Parameters
    ----------
    path : Path
        Fiducial projection Scene path.
    labels : ArrayLike
        Integer YX labels on the projection grid.
    """
    from tempfile import TemporaryDirectory

    from yaozarrs.write._common._groups import _update_zarr3_group
    from yaozarrs.write.v06 import LabelsBuilder

    from ist3d.storage._scene_update import _scene_lock

    image_path = cast("Path", read_scene(path).image_path("projection/fiducial"))
    target = image_path / "labels"
    previous_labels = projection_label_names(target)
    projection = cast("v06.Image", open_group(image_path).ome_metadata(strict=True))
    label_model = v06.LabelImage(
        multiscales=projection.multiscales,
        image_label=v06.ImageLabel(source=v06.LabelSource()),
    )
    name = f"cellpose_{uuid4().hex}.ome.zarr"
    with TemporaryDirectory(prefix=f".{path.name}.labels-", dir=path.parent) as temp:
        staged_labels = Path(temp) / "labels"
        builder = LabelsBuilder(staged_labels, writer="tensorstore")
        builder.write_label(name, label_model, np.asarray(labels))

        with _scene_lock(path.resolve()):
            if read_scene(path).image_path("projection/fiducial") != image_path:
                raise ConcurrentSceneUpdateError("The fiducial projection has changed.")
            current_labels = projection_label_names(target)
            if current_labels != previous_labels:
                raise ConcurrentSceneUpdateError("The projection labels have changed.")
            if not target.exists():
                staged_labels.rename(target)
            else:
                names = [
                    item for item in current_labels if not item.startswith("cellpose_")
                ]
                names.append(name)
                (staged_labels / name).rename(target / name)
                _update_zarr3_group(target, v06.LabelsGroup(labels=names))
