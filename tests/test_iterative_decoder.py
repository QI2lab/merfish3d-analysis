from math import sqrt

import numpy as np
import pandas as pd
import pytest

from ist3d.PixelDecoder import PixelDecoder


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_codebook_single_bit_errors_are_normalized_per_codeword(cuda, image_datastore):
    """Codebook single bit errors are normalized per codeword.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    image_datastore.codebook = pd.DataFrame(
        [["A", 1, 1, 1, 1, 0, 0], ["B", 1, 1, 0, 0, 1, 1], ["C", 0, 0, 1, 1, 1, 1]],
        columns=["gene_id", "bit1", "bit2", "bit3", "bit4", "bit5", "bit6"],
    )
    decoder = PixelDecoder(image_datastore, merfish_bits=6, num_gpus=1, verbose=0)
    # Each original has four on bits. Flipping one bit leaves three or five.
    expected = (decoder._codebook_matrix / 2).tolist()
    for bit in range(6):
        for codeword in decoder._codebook_matrix.tolist():
            codeword[bit] = 1 - codeword[bit]
            expected.append([value / sqrt(sum(codeword)) for value in codeword])

    observed = decoder._normalize_codebook(include_errors=True)

    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(observed, axis=1), 1, atol=1e-7)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("normalization", ["none", "global", "iterative"])
@pytest.mark.parametrize("filter_type", [None, "lp"])
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_decode_pixels_matches_known_codewords_magnitudes_and_rejections(
    cuda, image_datastore, normalization, filter_type
):
    """Decode pixels matches known codewords magnitudes and rejections.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    normalization : str
        Pixel normalization method.
    filter_type : str or None
        Optional low-pass filter selection.
    """
    image_datastore.codebook = pd.DataFrame(
        [["A", 1, 1, 1, 1, 0, 0], ["B", 1, 1, 0, 0, 1, 1], ["C", 0, 0, 1, 1, 1, 1]],
        columns=["gene_id", "bit1", "bit2", "bit3", "bit4", "bit5", "bit6"],
    )
    decoder = PixelDecoder(
        image_datastore, merfish_bits=6, num_gpus=1, verbose=0, excluded_gene_ids=["C"]
    )
    decoder._filter_type = filter_type
    decoder._pixel_assignment_threshold = 0.5
    a, b, c = decoder._codebook_matrix
    traces = np.stack(
        [
            a * 0.5,
            b * 0.8,
            c,
            np.zeros(6),
            a * 0.49,
            a,
            [1, 0, 0, 0, 0, 0],
            a * 0.75,
            b * 0.5,
            a * 0.8,
            b * 0.75,
            c * 0.8,
        ],
        axis=1,
    ).astype(np.float32)
    background = np.array([10, 20, 30, 40, 50, 60], dtype=np.float32)
    scale = np.array([2, 4, 8, 16, 32, 64], dtype=np.float32)
    decoder._global_normalization_loaded = normalization != "none"
    decoder._iterative_normalization_loaded = normalization == "iterative"
    decoder._global_background_vector = background
    decoder._global_normalization_vector = scale
    decoder._iterative_background_vector = background
    decoder._iterative_normalization_vector = scale
    if normalization == "iterative":
        # Iterative vectors must take precedence over stale global vectors.
        decoder._global_background_vector = background + 1000
    pixels = (
        traces
        if normalization == "none"
        else background[:, None] + scale[:, None] * traces
    )
    if filter_type == "lp":
        decoder._image_data_lp = pixels.reshape(6, 2, 2, 3)
    else:
        decoder._image_data = pixels.reshape(6, 2, 2, 3)

    decoder._decode_pixels(magnitude_threshold=(1.0, 1.8))

    np.testing.assert_array_equal(
        decoder._decoded_image,
        [[[0, 1, -1], [-1, -1, -1]], [[-1, 0, 1], [0, 1, -1]]],
    )
    np.testing.assert_allclose(
        decoder._magnitude_image.ravel(),
        [1, 1.6, 2, -1, 0.98, 2, 1, 1.5, 1, 1.6, 1.5, 1.6],
        rtol=0,
        atol=0.001,
    )
    np.testing.assert_allclose(
        decoder._distance_image.ravel(),
        [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
        rtol=0,
        atol=0.001,
    )
    np.testing.assert_allclose(
        decoder._scaled_pixel_images.reshape(6, -1), traces, rtol=0, atol=0.001
    )


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_iterative_normalization_saves_and_keeps_memory_consistent(
    cuda, image_datastore, empty
):
    """Iterative normalization saves and keeps memory consistent.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    empty : bool
        Supply no valid decoded training features.
    """
    image_datastore.codebook = pd.DataFrame(
        {
            "gene_id": ["A", "B"],
            **{
                f"bit{index + 1:02}": values
                for index, values in enumerate(
                    [[1, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 1]]
                )
            },
        }
    )
    decoder = PixelDecoder(
        image_datastore,
        merfish_bits=6,
        num_gpus=1,
        verbose=0,
        decode_mode="3d",
        normalization_features="all",
    )
    decoder._iterative_background_vector = None
    decoder._iterative_normalization_vector = None
    decoder._global_background_vector = cuda.asarray(
        [1, 2, 3, 4, 5, 6], dtype=cuda.float32
    )
    decoder._global_normalization_vector = cuda.asarray(
        [10, 20, 30, 40, 50, 60], dtype=cuda.float32
    )
    decoder._iterative_normalization_loaded = False
    decoder._df_barcodes_loaded = pd.DataFrame(
        [
            ["A", 1, 2, 3, 4, 20, 30, 40, 50, 5, 6],
            ["B", 3, 4, 5, 6, 1, 2, 60, 70, 80, 90],
        ],
        columns=["gene_id", "on_bit_1", "on_bit_2", "on_bit_3", "on_bit_4"]
        + [f"bit{i:02d}_mean_intensity" for i in range(1, 7)],
    )
    if empty:
        decoder._df_barcodes_loaded = decoder._df_barcodes_loaded.iloc[:0]

    decoder._iterative_normalization_vectors()

    normalization, background, _ = image_datastore.load_decode_normalization_vectors(
        None, "iterative"
    )
    # Per-bit on/off medians, with no off-bit samples for bits 3 and 4.
    expected_norm = [10, 20, 30, 40, 50, 60] if empty else [20, 30, 50, 60, 80, 90]
    expected_background = [1, 2, 3, 4, 5, 6] if empty else [1, 2, 0, 0, 5, 6]
    np.testing.assert_array_equal(normalization, expected_norm)
    np.testing.assert_array_equal(background, expected_background)
    np.testing.assert_array_equal(
        cuda.asnumpy(decoder._iterative_normalization_vector), expected_norm
    )
    np.testing.assert_array_equal(
        cuda.asnumpy(decoder._iterative_background_vector), expected_background
    )
    assert decoder._iterative_normalization_loaded
