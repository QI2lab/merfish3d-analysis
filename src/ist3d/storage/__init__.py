"""File names and metadata keys shared by ist3d datastores."""

DEFAULT_DATASTORE_DIR = "istdatastore"
DATASTORE_STATE_PATH = "datastore_state/state.json"

PREDICTOR_IMAGE = "feature_predictor_data"

# Each fusion type selects an entry in the Scene's ist3d.products metadata.
FUSED_PRODUCT_KEYS = {
    "fiducial": "fused/fiducial",
    "nucleus": "fused/nucleus",
    "cell": "fused/cell",
    "all_channels": "fused/full_dataset",
}
