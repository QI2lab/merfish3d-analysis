"""Storage defaults for ist3d datastores."""

DEFAULT_DATASTORE_DIR = "istdatastore"
DATASTORE_STATE_PATH = "datastore_state/state.json"

# yaozarrs clips each chunk to the stored image dimensions.
IMAGE_CHUNKS_TCZYX = (1, 1, 16, 512, 512)
PREDICTOR_IMAGE = "feature_predictor_data"
NATIVE_IMAGES = (PREDICTOR_IMAGE, "decon_data", "corrected_data")
