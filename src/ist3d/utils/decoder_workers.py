"""Persistent GPU workers for cosine normalization and decoding."""

import tempfile
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from ist3d.utils.cosine import (
    DEFAULT_DECODE_DISTANCE_THRESHOLD,
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
)
from ist3d.utils.decode_warping import optimizer_calibration_is_applicable
from ist3d.utils.rlgc import _gpu_memory_budget

if TYPE_CHECKING:
    import multiprocessing as mp

    from ist3d.PixelDecoder import PixelDecoder

Stage = Literal["histograms", "chromatic", "training", "decode"]


@dataclass(frozen=True)
class DecodeStage:
    """One stage of a decoding session.

    Parameters
    ----------
    stage : Stage
        Operation performed on the assigned tiles.
    tiles : tuple[int, ...]
        Zero-based tile indices.
    generation : int
        Warp generation, incremented whenever chromatic transforms change.
    prescaling : numpy.ndarray or None
        Fixed histogram divisors.
    divisors : numpy.ndarray or None
        Current cosine divisors.
    iteration : int
        Zero-based fit iteration used for reproducible sampling.
    magnitude_threshold : float
        Final decoding magnitude cutoff.
    distance_threshold : float
        Final unit-codeword distance cutoff.
    minimum_pixels : int
        Final connected-component size.
    output_dir : pathlib.Path or None
        Temporary array exchange directory for a remote GPU.
    """

    stage: Stage
    tiles: tuple[int, ...]
    generation: int
    prescaling: np.ndarray | None
    divisors: np.ndarray | None
    iteration: int = 0
    magnitude_threshold: float = DEFAULT_DECODE_MAGNITUDE_THRESHOLD
    distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD
    minimum_pixels: int = 1
    output_dir: Path | None = None


def _worker_loop(connection: Connection, datastore_path: Path, options: dict) -> None:
    """Execute successive stages using one CUDA context.

    Parameters
    ----------
    connection : multiprocessing.connection.Connection
        Parent command and acknowledgement channel.
    datastore_path : pathlib.Path
        Preprocessed acquisition.
    options : dict
        Native PixelDecoder constructor arguments.
    """
    import cupy as cp

    from ist3d.PixelDecoder import PixelDecoder
    from ist3d.qi2labDataStore import qi2labDataStore

    decoder = None
    try:
        cp.cuda.Device(0).use()
        decoder = PixelDecoder(
            qi2labDataStore(datastore_path, validate=False), decoder="cosid", **options
        )
        with _gpu_memory_budget(0):
            while (request := connection.recv()) is not None:
                decoder._execute_worker_stage(request)
                connection.send(None)
    except EOFError:
        pass
    except BaseException:
        connection.send(traceback.format_exc())
    finally:
        if decoder is not None:
            decoder._cleanup()
        connection.close()


class DecodeWorkerSession:
    """Own one native decoder per GPU for a fit and decode workflow.

    GPU zero uses the caller's CUDA context. Additional GPUs run dedicated
    spawned workers. Only cross-process results use temporary host arrays.

    Parameters
    ----------
    decoder : PixelDecoder
        Caller-owned decoder and GPU-zero worker.
    """

    def __init__(self, decoder: "PixelDecoder") -> None:
        """Initialize a shared decoding session.

        Parameters
        ----------
        decoder : PixelDecoder
            Caller-owned decoder on the first GPU.
        """
        self._decoder = decoder
        self._workers: dict[int, tuple[mp.Process, Connection]] = {}
        self._generation = 0
        self._closed = False
        self._affinity: dict[int, int] = {}
        self._chromatic_state = self._load_chromatic_state()

    def _connection(self, gpu_id: int) -> Connection:
        """Return the command channel for a persistent remote GPU.

        Parameters
        ----------
        gpu_id : int
            Logical CUDA device index in the caller's environment.
        """
        if gpu_id not in self._workers:
            from ist3d.PixelDecoder import (
                _SPAWN_CONTEXT,
                _start_gpu_worker_process,
            )

            parent, child = _SPAWN_CONTEXT.Pipe()
            options = {
                "merfish_bits": self._decoder._n_merfish_bits,
                "num_gpus": 1,
                "verbose": max(self._decoder._verbose - 1, 0),
                "z_range": self._decoder._z_range if self._decoder._z_crop else None,
                "decode_mode": self._decoder._decode_mode,
                "decode_run_key": self._decoder._decode_run_key,
                "ufish_threshold": self._decoder._ufish_threshold,
                "cosine_config": self._decoder._cosine_config,
                "chromatic_affine_config": self._decoder._chromatic_affine_config,
            }
            try:
                process = _start_gpu_worker_process(
                    target=_worker_loop,
                    args=(child, self._decoder._datastore_path, options),
                    physical_gpu_id=gpu_id,
                )
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self._workers[gpu_id] = process, parent
        return self._workers[gpu_id][1]

    def _load_chromatic_state(self) -> dict:
        """Read only the physical channel relationships used by decoding."""
        calibration = self._decoder._datastore.load_chromatic_affine_transforms_zyx_um()
        if not optimizer_calibration_is_applicable(calibration):
            return {}
        channels = calibration.get("channels", {})
        if not isinstance(channels, Mapping):
            return {}
        return {
            key: {
                name: channel.get(name)
                for name in (
                    "channel_index",
                    "channel_name",
                    "wavelength_um",
                    "affine_zyx_um",
                )
            }
            for key, channel in channels.items()
            if isinstance(channel, Mapping)
        }

    def invalidate_warps(self) -> None:
        """Discard cached images following a physical transform change."""
        self._generation += 1
        self._chromatic_state = self._load_chromatic_state()
        self._decoder._invalidate_tile_cache()

    def ensure_current_warps(self) -> None:
        """Invalidate cached images if the datastore calibration was updated."""
        if self._load_chromatic_state() != self._chromatic_state:
            self.invalidate_warps()

    def run(
        self,
        tiles: list[int],
        stage: Stage,
        *,
        iteration: int = 0,
        magnitude_threshold: float = DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
        distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
        minimum_pixels: int = 1,
    ) -> dict:
        """Execute a stage with consistent tile-to-GPU affinity.

        Parameters
        ----------
        tiles : list[int]
            Tiles in reduction order.
        stage : Stage
            Native operation to perform.
        iteration : int, default 0
            Fit iteration for training sampling.
        magnitude_threshold : float, default 0.75
            Final decoding magnitude cutoff.
        distance_threshold : float, default 0.5176
            Final unit-codeword distance cutoff.
        minimum_pixels : int, default 1
            Final component size.
        """
        if self._closed:
            raise RuntimeError("The decoding worker session is closed.")
        self.ensure_current_warps()
        decoder = self._decoder
        # Retain the existing ceiling-division allocation and keep each tile
        # on its assigned GPU for subsequent normalization and decoding passes.
        unassigned = [tile for tile in tiles if tile not in self._affinity]
        chunk_size = (len(unassigned) + decoder._num_gpus - 1) // decoder._num_gpus
        for index, tile in enumerate(unassigned):
            self._affinity[tile] = index // chunk_size
        groups = {
            gpu: tuple(tile for tile in tiles if self._affinity[tile] == gpu)
            for gpu in range(decoder._num_gpus)
        }
        remote = [gpu for gpu, indices in groups.items() if gpu and indices]

        def request(gpu: int, directory: Path | None) -> DecodeStage:
            """Build the native command for one assigned GPU.

            Parameters
            ----------
            gpu : int
                Logical device index.
            directory : pathlib.Path or None
                Remote array exchange directory.
            """
            return DecodeStage(
                stage,
                groups[gpu],
                self._generation,
                getattr(decoder, "_histogram_divisors", None),
                getattr(decoder, "_cosine_divisors", None),
                iteration,
                magnitude_threshold,
                distance_threshold,
                minimum_pixels,
                directory,
            )

        try:
            if not remote:
                return decoder._execute_worker_stage(request(0, None))
            with tempfile.TemporaryDirectory(prefix="ist3d-decode-") as temp:
                directory = Path(temp)
                for gpu in remote:
                    self._connection(gpu).send(request(gpu, directory))
                results = (
                    decoder._execute_worker_stage(request(0, None)) if groups[0] else {}
                )
                for gpu in remote:
                    connection = self._connection(gpu)
                    try:
                        error = connection.recv()
                    except EOFError as exc:
                        raise RuntimeError(f"GPU {gpu} failed during {stage}.") from exc
                    if error is not None:
                        raise RuntimeError(f"GPU {gpu} failed during {stage}:\n{error}")
                if stage != "decode":
                    for gpu in remote:
                        for tile in groups[gpu]:
                            with np.load(directory / f"tile_{tile:03d}.npz") as data:
                                if stage == "histograms":
                                    results[tile] = [data[key] for key in data.files]
                                elif stage == "training":
                                    results[tile] = (
                                        data["traces"],
                                        data["assignments"],
                                        str(data["signature"]),
                                    )
                                else:
                                    results[tile] = {
                                        float(key): data[key] for key in data.files
                                    }
                return {tile: results[tile] for tile in tiles if tile in results}
        except BaseException:
            self.close(abort=True)
            raise

    def close(self, abort: bool = False) -> None:
        """Release workers, caches, and device memory.

        Parameters
        ----------
        abort : bool, default False
            Terminate outstanding workers after a failed stage.
        """
        if self._closed:
            return
        self._closed = True
        try:
            for process, connection in self._workers.values():
                if process.is_alive():
                    if abort:
                        process.terminate()
                    else:
                        try:
                            connection.send(None)
                        except (BrokenPipeError, EOFError, OSError):
                            process.terminate()
                connection.close()
            processes = [process for process, _ in self._workers.values()]
            if abort:
                for process in processes:
                    process.join()
            else:
                from ist3d.PixelDecoder import _join_gpu_workers

                _join_gpu_workers(processes, "Decode session")
        finally:
            self._workers.clear()
            self._decoder._cleanup()
