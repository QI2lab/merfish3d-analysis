See docs/examples/zhuang_lab_mouse_brain.md for the ist3d workflow.

The images have 1.5 µm axial spacing. The example skips deconvolution and
SOFIMA, predicts spots with U-FISH on corrected readouts, and uses 2D
component extraction. Global registration and chromatic estimation retain Z.
Cellpose operates on the maximum-Z projection of the fused fiducial image.

The commands below use ist3d-cosid. For ist3d-iterative, change the decoder
option to --decoder iterative in step 04.

uv run python examples/zhuang_lab/00a_test_image_orientation.py /path/to/zhuang-data --n-tiles 2
uv run python examples/zhuang_lab/01_convert_to_qi2lab.py /path/to/zhuang-data/mop/mouse_sample1_raw
uv run python examples/zhuang_lab/02_register_and_deconvolve.py /path/to/zhuang-data
uv run python examples/zhuang_lab/03_cellpose_segmentation.py /path/to/zhuang-data
uv run python examples/zhuang_lab/04_pixel_decode.py /path/to/zhuang-data --decoder cosid
uv run python examples/zhuang_lab/05_calculate_f1_score.py /path/to/zhuang-data

Optional one-tile workflow:

uv run python examples/zhuang_lab/05_one_tile_F1.py /path/to/zhuang-data
