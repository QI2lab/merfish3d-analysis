"""Find current ist3d datastores without creating directories."""

import json

import pytest
from ist3d.qi2labDataStore import qi2labDataStore

from ist3d.utils.dataio import resolve_datastore_path


@pytest.mark.integration
def test_existing_datastore_accepts_experiment_or_direct_path(image_datastore):
    """Existing datastore accepts experiment or direct path.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Synthetic acquisition datastore.
    """
    datastore_path = image_datastore.datastore_path
    assert resolve_datastore_path(datastore_path.parent) == datastore_path
    assert resolve_datastore_path(datastore_path) == datastore_path
    assert not (datastore_path / "qi2labdatastore").exists()


@pytest.mark.integration
def test_custom_datastore_name_is_identified_by_metadata(tmp_path):
    """Custom datastore name is identified by metadata.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    datastore = qi2labDataStore(tmp_path / "custom_datastore")
    assert resolve_datastore_path(datastore.datastore_path) == datastore.datastore_path
    with pytest.raises(FileNotFoundError):
        resolve_datastore_path(tmp_path)


@pytest.mark.integration
@pytest.mark.parametrize("version", [0.6, "0.15.0"])
def test_incompatible_store_requires_regeneration(tmp_path, version):
    """Reject other datastore versions during discovery and direct access.

    Parameters
    ----------
    tmp_path : Path
        Temporary experiment directory.
    version : float or str
        Incompatible version recorded in the processing state.
    """
    path = tmp_path / "qi2labdatastore"
    datastore = qi2labDataStore(path)
    state_path = path / "datastore_state/state.json"
    state_path.write_text(json.dumps({**datastore.datastore_state, "Version": version}))

    for root in (tmp_path, path):
        with pytest.raises(ValueError, match="regenerate"):
            resolve_datastore_path(root)
    for validate in (True, False):
        with pytest.raises(ValueError, match="regenerate"):
            qi2labDataStore(path, validate=validate)
    assert json.loads(state_path.read_text())["Version"] == version


@pytest.mark.integration
def test_missing_datastore_is_rejected_without_creating_directories(tmp_path):
    """Missing datastore is rejected without creating directories.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    with pytest.raises(FileNotFoundError, match="datastore"):
        resolve_datastore_path(tmp_path / "missing")
    assert list(tmp_path.iterdir()) == []
