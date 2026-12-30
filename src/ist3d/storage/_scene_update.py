"""Coordinate workers editing an existing yaozarrs Scene."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

from filelock import FileLock
from yaozarrs import open_group, v06
from yaozarrs.write._common._groups import _write_group_json

from ist3d import __version__

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def _scene_lock(path: Path) -> FileLock:
    """Serialize independent writers to the same Scene.

    Parameters
    ----------
    path : Path
        Resolved Scene directory.
    """
    return FileLock(str(path.parent / f".{path.name}.metadata.lock"))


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
    """

    path: Path
    systems: dict[str, v06.CoordinateSystem]
    transforms: dict[str, v06.CoordinateTransformation]
    attrs: dict[str, Any]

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


@lru_cache(maxsize=2)
def _load_scene(path: Path, inode: int, modified: int) -> SceneState:
    """Read each published Scene once with yaozarrs.

    Parameters
    ----------
    path : Path
        Resolved Scene directory.
    inode : int
        File identity of the atomically replaced root metadata.
    modified : int
        Modification time in nanoseconds, in case the inode is reused.
    """
    group = open_group(path)
    scene = cast("v06.Scene", group.ome_metadata(strict=True)).scene
    attrs = dict(group.attrs)
    del attrs["ome"]
    if attrs.get("ist3d", {}).get("schema_version") != __version__:
        raise ValueError(
            f"Expected ist3d Scene schema {__version__} at {path}. "
            "Please regenerate the datastore from the acquisition data."
        )
    # Only a new, empty Scene has an unnamed world identity.
    return SceneState(
        path,
        {s.name: s for s in scene.coordinateSystems or ()},
        {t.name: t for t in scene.coordinateTransformations if t.name is not None},
        attrs,
    )


def read_scene(path: Path) -> SceneState:
    """Read the Scene, reusing its models until the root metadata changes.

    Parameters
    ----------
    path : Path
        Local Scene directory.
    """
    path = path.resolve()
    info = (path / "zarr.json").stat()
    return _load_scene(path, info.st_ino, info.st_mtime_ns)


@contextmanager
def edit_scene(path: Path) -> Generator[SceneState]:
    """Edit the NGFF metadata of an existing Scene.

    Parameters
    ----------
    path : Path
        Scene directory shared by workers writing different tiles.
    """
    # SceneBuilder creates a new hierarchy. Workers need to update just the root.
    with _scene_lock(path.resolve()):
        current = read_scene(path)
        state = SceneState(
            path,
            current.systems.copy(),
            current.transforms.copy(),
            deepcopy(current.attrs),
        )
        yield state
        scene = v06.Scene(
            scene=v06.SceneDef(
                coordinateSystems=list(state.systems.values()),
                coordinateTransformations=list(state.transforms.values()),
            )
        )
        ome = scene.model_dump(mode="json", exclude_none=True)
        _write_group_json(path, {"ome": ome, **state.attrs}, indent=2)
