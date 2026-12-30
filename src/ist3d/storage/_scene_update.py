"""Fill yaozarrs' gap for atomic updates to an existing local Scene."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from filelock import FileLock
from yaozarrs import ZarrGroup, open_group, v06, validate_zarr_store
from yaozarrs.write._common._groups import _create_zarr3_group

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
        Root attributes other than the reserved OME metadata; read-only.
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


def _load_scene(path: Path | ZarrGroup) -> SceneState:
    """Read a native Scene and its non-OME attributes through yaozarrs.

    Parameters
    ----------
    path : pathlib.Path or yaozarrs.ZarrGroup
        Canonical Scene path or an open Scene group.
    """
    group = open_group(path)
    metadata = group.ome_metadata(strict=True)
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


@lru_cache(maxsize=2)
def _cached_scene(path: Path, revision: tuple[int, int, int, int]) -> SceneState:
    """Reuse parsed metadata until its atomic root file is replaced.

    Parameters
    ----------
    path : pathlib.Path
        Canonical Scene path.
    revision : tuple of int
        File identity and modification times forming the cache key.
    """
    return _load_scene(path)


def _apply_update(state: SceneState, update: SceneUpdate) -> SceneState:
    """Apply one metadata-only operation to a Scene snapshot.

    Parameters
    ----------
    state : SceneState
        Current root metadata and extra attributes.
    update : callable
        Pure metadata update; does not write pixels or other files.
    """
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


def read_scene(dest: str | PathLike | ZarrGroup) -> SceneState:
    """Return the current revision or this worker's pending metadata view.

    Parameters
    ----------
    dest : str, os.PathLike or yaozarrs.ZarrGroup
        Existing local Scene directory or an already opened snapshot.

    Notes
    -----
    The snapshot is read-only. Atomic root replacement invalidates cached
    metadata, including updates made in other processes.
    """
    if isinstance(dest, ZarrGroup):
        return _load_scene(dest)
    path = Path(dest).resolve(strict=True)
    batches = _BATCHES.get()
    if batches is not None and path in batches:
        return batches[path].state
    while True:
        revision = _revision(path)
        state = _cached_scene(path, revision)
        if revision == _revision(path):
            return state


@contextmanager
def batch_scene_updates(dest: str | PathLike) -> Iterator[None]:
    """Publish related Scene changes in one validated atomic metadata update.

    Parameters
    ----------
    dest : str or os.PathLike
        Existing Scene directory.

    Notes
    -----
    Completed image writes retain their native immutable revision paths. Only
    metadata publication is deferred. Other workers continue to see the last
    committed Scene; the final replay preserves concurrent disjoint changes
    and checks the native expected product and transform revisions. The lock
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
    Validation runs against a staged root linked to existing child groups. Child
    groups referenced by a committed Scene must be immutable while readers use
    them. This operation does not create arrays or write image data. It supports
    local POSIX filesystems only; the caller must ensure that file locking,
    symlinks and atomic rename have the expected semantics on that filesystem.
    """
    path = Path(dest).resolve(strict=True)
    batches = _BATCHES.get()
    if batches is not None and path in batches:
        batch = batches[path]
        batch.state = _apply_update(batch.state, update)
        batch.updates.append(update)
        return

    with _scene_lock(path):
        state = _apply_update(_load_scene(path), update)
        with TemporaryDirectory(
            prefix=f".{path.name}.validate-", dir=path.parent
        ) as temp:
            candidate = Path(temp) / path.name
            _create_zarr3_group(candidate, state.metadata, extra_attributes=state.attrs)
            for child in path.iterdir():
                if child.name != "zarr.json":
                    (candidate / child.name).symlink_to(child.resolve())
            candidate_metadata = candidate / "zarr.json"
            _sync_path(candidate_metadata)
            validate_zarr_store(candidate, strict=True)
            os.replace(candidate_metadata, path / "zarr.json")
            _sync_path(path)
