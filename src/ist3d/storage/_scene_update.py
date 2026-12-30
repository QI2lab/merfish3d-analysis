"""Coordinate workers editing an existing yaozarrs Scene."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from filelock import FileLock
from yaozarrs import open_group, v06
from yaozarrs.write._common._groups import _write_group_json

from ist3d import __version__

if TYPE_CHECKING:
    from collections.abc import Generator
    from os import stat_result
    from pathlib import Path


@dataclass
class SceneState:
    """Index the NGFF models by name for lookup and replacement.

    Parameters
    ----------
    path : Path
        Directory containing the Scene and its images.
    systems : dict
        Scene coordinate systems, with world first.
    transforms : dict
        Named transforms and image links in the Scene.
    attrs : dict
        Root attributes outside the OME metadata.
    info : os.stat_result
        File identity and timestamp of the indexed root metadata.
    """

    path: Path
    systems: dict[str, v06.CoordinateSystem]
    transforms: dict[str, v06.CoordinateTransformation]
    attrs: dict[str, Any]
    info: stat_result

    def image_path(self, name: str) -> Path | None:
        """Resolve the image referenced by a named Scene transform.

        Parameters
        ----------
        name : str
            Product name, such as tile0000/bit001/corrected_data.
        """
        link = self.transforms.get(name)
        if link and link.input and link.input.path:
            return self.path / link.input.path
        return None


# Keep up to four Scenes per process, enough for all products in one IST run.
_scenes: dict[Path, SceneState] = {}


def read_scene(path: Path) -> SceneState:
    """Reuse the indexed Scene until another worker replaces its metadata.

    Parameters
    ----------
    path : Path
        Local Scene directory.
    """
    path = path.resolve()
    info = (path / "zarr.json").stat()
    state = _scenes.get(path)
    if (
        state is not None
        and state.info.st_ino == info.st_ino
        and state.info.st_mtime_ns == info.st_mtime_ns
    ):
        return state

    group = open_group(path)
    scene = cast("v06.Scene", group.ome_metadata(strict=True)).scene
    attrs = dict(group.attrs)
    del attrs["ome"]
    if attrs.get("ist3d", {}).get("schema_version") != __version__:
        raise ValueError(
            f"Expected ist3d Scene schema {__version__} at {path}. "
            "Please regenerate the datastore from the acquisition data."
        )
    if state is None and len(_scenes) >= 4:
        _scenes.pop(next(iter(_scenes)))

    # Only a new, empty Scene has an unnamed world identity.
    state = SceneState(
        path,
        {s.name: s for s in scene.coordinateSystems or ()},
        {t.name: t for t in scene.coordinateTransformations if t.name is not None},
        attrs,
        info,
    )
    _scenes[path] = state
    return state


@contextmanager
def edit_scene(path: Path) -> Generator[SceneState]:
    """Edit a Scene, writing its root once when the outermost edit ends.

    Parameters
    ----------
    path : Path
        Scene directory shared by workers writing different tiles.
    """
    # SceneBuilder creates a new hierarchy. Workers need to update just the root.
    path = path.resolve()
    lock_path = path.parent / f".{path.name}.metadata.lock"
    # Nested datastore calls share the same lock and write the root once.
    with FileLock(str(lock_path), is_singleton=True) as lock:
        state = read_scene(path)
        yield state
        if lock.lock_counter > 1:
            return
        _scenes.pop(path, None)
        scene = v06.Scene(
            scene=v06.SceneDef(
                coordinateSystems=list(state.systems.values()),
                coordinateTransformations=list(state.transforms.values()),
            )
        )
        ome = scene.model_dump(mode="json", exclude_none=True)
        _write_group_json(path, {"ome": ome, **state.attrs})
        # This worker already has the models for the new root.
        state.info = (path / "zarr.json").stat()
        _scenes[path] = state
