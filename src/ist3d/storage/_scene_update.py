"""Coordinate workers updating the same local yaozarrs Scene."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from filelock import FileLock
from yaozarrs import open_group, v06, validate_ome_object
from yaozarrs.write._common._groups import _write_group_json

from ist3d import __version__

if TYPE_CHECKING:
    from os import PathLike


def _scene_lock(path: Path) -> FileLock:
    """Serialize independent workers updating the same Scene.

    Parameters
    ----------
    path : pathlib.Path
        Canonical local Scene path whose metadata updates must be serialized.
    """
    return FileLock(str(path.parent / f".{path.name}.metadata.lock"))


def _sync_path(path: Path) -> None:
    """Flush local metadata after a write or rename by yaozarrs or ist3d.

    Parameters
    ----------
    path : pathlib.Path
        Group metadata file or directory containing a new entry.
    """
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class SceneState:
    """In-memory Scene metadata for a single published or pending revision.

    Parameters
    ----------
    metadata : yaozarrs.v06.Scene
        Scene coordinate systems and transformations.
    attrs : dict
        Read-only root attributes outside the reserved OME metadata.
    """

    metadata: v06.Scene
    attrs: dict[str, Any]

    @cached_property
    def transforms(self) -> dict[str, v06.CoordinateTransformation]:
        """Index named coordinate transforms in this immutable Scene revision."""
        return {
            transform.name: transform
            for transform in self.metadata.scene.coordinateTransformations
            if transform.name is not None
        }


SceneUpdate = Callable[[v06.SceneDef, dict[str, Any]], v06.SceneDef]


@lru_cache(maxsize=2)
def _load_scene(path: Path, revision: tuple[int, int, int, int]) -> SceneState:
    """Read the Scene with yaozarrs once per published revision.

    Parameters
    ----------
    path : pathlib.Path
        Canonical Scene path.
    revision : tuple of int
        Root file identity, size and timestamps used as the cache key.
    """
    group = open_group(path)
    metadata = cast("v06.Scene", group.ome_metadata(strict=True))
    attributes = dict(group.attrs)
    attributes.pop("ome", None)
    if attributes.get("ist3d", {}).get("schema_version") != __version__:
        raise ValueError(
            f"Expected ist3d Scene schema {__version__} at {path}. "
            "Please regenerate the datastore from the acquisition data."
        )
    return SceneState(metadata, attributes)


def _revision(path: Path) -> tuple[int, int, int, int]:
    """Identify a published root metadata revision.

    Parameters
    ----------
    path : pathlib.Path
        Canonical Scene path.
    """
    info = (path / "zarr.json").stat()
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _apply_update(state: SceneState, update: SceneUpdate) -> SceneState:
    """Apply one metadata-only operation to a Scene snapshot.

    Parameters
    ----------
    state : SceneState
        Current root metadata and extra attributes.
    update : callable
        Metadata operation to apply without writing pixels or files.
    """
    # Keep cached snapshots immutable. Updates replace nested values as needed.
    attrs = dict(state.attrs)
    attrs["ist3d"] = dict(attrs["ist3d"])
    definition = update(state.metadata.scene, attrs["ist3d"])
    return SceneState(state.metadata.model_copy(update={"scene": definition}), attrs)


@dataclass
class _SceneBatch:
    """Pending Scene changes, replayed against the current root at publication.

    Parameters
    ----------
    state : SceneState
        Private, uncommitted metadata view.
    updates : list of callable
        Ordered metadata operations, without pixel data.
    """

    state: SceneState
    updates: list[SceneUpdate] = field(default_factory=list)


_BATCHES: ContextVar[dict[Path, _SceneBatch] | None] = ContextVar(
    "scene_batches", default=None
)


def read_scene(dest: str | PathLike) -> SceneState:
    """Return the current revision or this worker's pending metadata view.

    Parameters
    ----------
    dest : str or os.PathLike
        Existing local Scene directory.

    Notes
    -----
    The snapshot is read-only. Atomic root replacement invalidates cached
    metadata, including updates made in other processes.
    """
    path = Path(dest).resolve(strict=True)
    batches = _BATCHES.get()
    if batches is not None and path in batches:
        return batches[path].state
    # Another worker can replace zarr.json while yaozarrs reads the Scene.
    while True:
        revision = _revision(path)
        state = _load_scene(path, revision)
        if revision == _revision(path):
            return state


@contextmanager
def batch_scene_updates(dest: str | PathLike) -> Generator[None]:
    """Publish related Scene changes in one validated atomic metadata update.

    Parameters
    ----------
    dest : str or os.PathLike
        Existing Scene directory.

    Notes
    -----
    Completed image writes retain their native immutable revision paths. Only
    metadata publication is deferred. Other workers continue to see the last
    committed Scene. Replaying updates preserves concurrent changes to
    other products and checks the expected image and transform revisions. The lock
    is not held during GPU processing or array writes.
    """
    path = Path(dest).resolve(strict=True)
    active = _BATCHES.get() or {}
    if path in active:
        yield
        return
    batch = _SceneBatch(read_scene(path))
    token = _BATCHES.set({**active, path: batch})
    try:
        yield
    finally:
        _BATCHES.reset(token)

    if not batch.updates:
        return

    def replay(scene: v06.SceneDef, state: dict[str, Any]) -> v06.SceneDef:
        """Apply queued changes to the latest published Scene.

        Parameters
        ----------
        scene : yaozarrs.v06.SceneDef
            Committed coordinate systems and transforms.
        state : dict
            Private copy of the ist3d attributes.
        """
        for update in batch.updates:
            scene = update(scene, state)
        return scene

    update_scene(path, replay)


def update_scene(
    dest: str | PathLike,
    update: SceneUpdate,
) -> None:
    """Atomically update metadata because yaozarrs cannot resume a Scene writer.

    Parameters
    ----------
    dest : str or PathLike
        Local Scene directory. Different symlink paths to the same Scene use the
        same interprocess lock.
    update : callable
        Return the updated Scene definition and edit the supplied ist3d
        attributes. Replace nested values to preserve earlier snapshots.
        Batched operations may be replayed against a newer root.

    Notes
    -----
    The high-level Scene writer creates a hierarchy. The yaozarrs group
    writer replaces just the root metadata, including the ist3d attributes.
    """
    path = Path(dest).resolve(strict=True)
    batches = _BATCHES.get()
    if batches is not None and path in batches:
        batch = batches[path]
        batch.state = _apply_update(batch.state, update)
        batch.updates.append(update)
        return

    with _scene_lock(path):
        state = _apply_update(read_scene(path), update)
        # Batched model_copy edits bypass validation. Validate the final Scene once.
        ome = state.metadata.model_dump(mode="json", exclude_none=True)
        validate_ome_object(ome, v06.Scene, strict=True)
        _write_group_json(path, {"ome": ome, **state.attrs}, indent=2)
        _sync_path(path / "zarr.json")
        _sync_path(path)
