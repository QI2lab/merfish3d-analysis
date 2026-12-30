"""Datastore access helpers for the viewer."""

from dataclasses import dataclass
from itertools import compress
from pathlib import Path

from ist3d import istDatastore
from ist3d.utils.dataio import resolve_datastore_path


@dataclass(frozen=True)
class ViewerDatastoreOptions:
    """Datastore-derived options needed by the viewer controller.

    Parameters
    ----------
    components : dict[str, bool]
        Datastore component names mapped to availability flags.
    tile_ids : tuple[str, ...]
        Available datastore tile identifiers.
    round_ids : tuple[str, ...]
        Available fiducial round identifiers.
    bit_ids : tuple[str, ...]
        Available readout bit identifiers.
    proseg_runs : tuple[str, ...]
        Available Proseg run names.
    baysor_available : bool
        Whether Baysor outputs are available.
    transcript_gene_to_bits : dict[str, list[str]]
        Codebook gene identifiers mapped to their active datastore bit IDs.
    """

    components: dict[str, bool]
    tile_ids: tuple[str, ...]
    round_ids: tuple[str, ...]
    bit_ids: tuple[str, ...]
    proseg_runs: tuple[str, ...]
    baysor_available: bool
    transcript_gene_to_bits: dict[str, list[str]]


@dataclass(frozen=True)
class ViewerDatastoreLoadResult:
    """Opened datastore and controller options for one path.

    Parameters
    ----------
    datastore_path : Path
        Resolved datastore directory.
    datastore : istDatastore
        Opened datastore used by the viewer.
    options : ViewerDatastoreOptions
        Selector options derived from the opened datastore.
    """

    datastore_path: Path
    datastore: istDatastore
    options: ViewerDatastoreOptions


def component_summary(datastore: istDatastore) -> dict[str, bool]:
    """
    Return datastore component availability from existing datastore state.

    Parameters
    ----------
    datastore : istDatastore
        Source datastore.

    Returns
    -------
    dict[str, bool]
        Component names mapped to availability flags.
    """
    state = datastore.datastore_state
    return {
        "Calibrations": bool(state.get("Calibrations", False)),
        "Corrected": bool(state.get("Corrected", False)),
        "LocalRegistered": bool(state.get("LocalRegistered", False)),
        "GlobalRegistered": bool(state.get("GlobalRegistered", False)),
        "Fused": bool(state.get("Fused", False)),
        "SegmentedCells": bool(state.get("SegmentedCells", False)),
        "Transcripts": bool(state.get("DecodedSpots", False))
        or bool(state.get("FilteredSpots", False)),
    }


def codebook_gene_bits(datastore: istDatastore) -> dict[str, list[str]]:
    """
    Map codebook genes to existing datastore bit IDs.

    Parameters
    ----------
    datastore : istDatastore
        Source datastore.

    Returns
    -------
    dict[str, list[str]]
        Gene names mapped to active bit identifiers.
    """
    codebook = datastore.codebook
    if codebook is None:
        return {}

    bit_ids = datastore.bit_ids or []
    try:
        active = codebook.iloc[:, 1:].to_numpy(dtype=int)
    except (TypeError, ValueError):
        return {}
    return {
        str(gene): list(compress(bit_ids, row))
        for gene, row in zip(codebook["gene_id"], active, strict=True)
    }


def viewer_datastore_options(datastore: istDatastore) -> ViewerDatastoreOptions:
    """
    Return datastore-derived selector options for the viewer controller.

    Parameters
    ----------
    datastore : istDatastore
        Source datastore.

    Returns
    -------
    ViewerDatastoreOptions
        Immutable selector metadata for the controller.
    """
    return ViewerDatastoreOptions(
        components=component_summary(datastore),
        tile_ids=tuple(str(tile) for tile in datastore.tile_ids or ()),
        round_ids=tuple(str(round_id) for round_id in datastore.round_ids or ()),
        bit_ids=tuple(str(bit_id) for bit_id in datastore.bit_ids or ()),
        proseg_runs=tuple(datastore.list_proseg_3d_runs()),
        baysor_available=bool(datastore.baysor_3d_available()),
        transcript_gene_to_bits=codebook_gene_bits(datastore),
    )


def load_datastore_for_viewer(path: Path) -> ViewerDatastoreLoadResult:
    """
    Open a datastore and collect viewer selector metadata.

    Parameters
    ----------
    path : Path
        Experiment root or ist3d datastore directory.

    Returns
    -------
    ViewerDatastoreLoadResult
        Open datastore and controller selector metadata.
    """
    datastore_path = resolve_datastore_path(path)
    datastore = istDatastore(datastore_path, validate=False)
    return ViewerDatastoreLoadResult(
        datastore_path=datastore_path,
        datastore=datastore,
        options=viewer_datastore_options(datastore),
    )
