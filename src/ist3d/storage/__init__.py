"""Storage boundaries used by the datastore."""

import json
from pathlib import Path

from ist3d import __version__

DEFAULT_DATASTORE_DIR = "qi2labdatastore"
DATASTORE_STATE_PATH = "datastore_state/state.json"


def read_datastore_state(path: Path) -> dict:
    """Read the processing state and require the current ist3d version.

    Parameters
    ----------
    path : Path
        Path to the datastore's state.json file.

    Returns
    -------
    dict
        Datastore version and processing flags.
    """
    with path.open() as stream:
        state = json.load(stream)
    if not isinstance(state, dict) or state.get("Version") != __version__:
        raise ValueError(
            f"Expected ist3d datastore version {__version__} in {path}. "
            "Please regenerate the datastore from the acquisition data."
        )
    return state
