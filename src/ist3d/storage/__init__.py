"""File names and metadata keys shared by ist3d datastores."""

DEFAULT_DATASTORE_DIR = "istdatastore"
DATASTORE_STATE_PATH = "datastore_state/state.json"

# The spot table records the revision of its prediction image. PyArrow uses
# bytes for Parquet metadata keys.
PREDICTOR_IMAGE = "feature_predictor_data"
PREDICTOR_REVISION_KEY = b"ist3d.feature_predictor_revision"

# Each fusion type selects an entry in the Scene's ist3d.products metadata.
FUSED_PRODUCT_KEYS = {
    "fiducial": "fused/fiducial",
    "nucleus": "fused/nucleus",
    "cell": "fused/cell",
    "all_channels": "fused/full_dataset",
}
