"""Coordinate workers editing an existing yaozarrs Scene."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from filelock import FileLock
from yaozarrs import open_group, v06
from yaozarrs.write._common._groups import _write_group_json

from ist3d import __version__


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
    pending : list of callable, optional
        Metadata edits to replay when this worker finishes its batch.
    """

    path: Path
    systems: dict[str, v06.CoordinateSystem]
    transforms: dict[str, v06.CoordinateTransformation]
    attrs: dict[str, Any]
    pending: list[SceneUpdate] = field(default_factory=list)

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

    def copy(self) -> SceneState:
        """Share immutable NGFF models and isolate edits to acquisition metadata."""
        return SceneState(
            self.path, self.systems.copy(), self.transforms.copy(), deepcopy(self.attrs)
        )


type SceneUpdate = Callable[[SceneState], None]
_BATCHES = ContextVar[dict[Path, SceneState]]("scene_batches")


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
    """Read the cached Scene or this worker's pending edits.

    Parameters
    ----------
    path : Path
        Local Scene directory.
    """
    path = path.resolve()
    batch = _BATCHES.get({}).get(path)
    if batch is not None:
        return batch
    info = (path / "zarr.json").stat()
    return _load_scene(path, info.st_ino, info.st_mtime_ns)


@contextmanager
def batch_scene_updates(path: Path) -> Generator[None]:
    """Publish a worker's related changes together after the pixels are written.

    Parameters
    ----------
    path : Path
        Local Scene directory. Nested batches share the pending edits.
    """
    path = path.resolve()
    active = _BATCHES.get({})
    if path in active:
        yield
        return

    batch = read_scene(path).copy()
    token = _BATCHES.set({**active, path: batch})
    try:
        yield
    finally:
        _BATCHES.reset(token)

    # Replay against the latest root so other workers can write during processing.
    if batch.pending:
        update_scene(path, *batch.pending)


def update_scene(path: Path, *updates: SceneUpdate) -> None:
    """Edit a Scene without recreating the hierarchy with SceneBuilder.

    Parameters
    ----------
    path : Path
        Local Scene directory.
    *updates : callable
        Metadata edits applied in order to a private copy of the Scene.
    """
    path = path.resolve()
    batch = _BATCHES.get({}).get(path)
    if batch is not None:
        for update in updates:
            update(batch)
            batch.pending.append(update)
        return

    with _scene_lock(path):
        state = read_scene(path).copy()
        for update in updates:
            update(state)
        scene = v06.Scene(
            scene=v06.SceneDef(
                coordinateSystems=list(state.systems.values()),
                coordinateTransformations=list(state.transforms.values()),
            )
        )
        # yaozarrs replaces zarr.json atomically, including the acquisition attributes.
        ome = scene.model_dump(mode="json", exclude_none=True)
        _write_group_json(path, {"ome": ome, **state.attrs}, indent=2)
