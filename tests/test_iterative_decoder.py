import numpy as np
import pandas as pd
import pytest

from ist3d import istDecode


@pytest.mark.unit
@pytest.mark.gpu
def test_global_normalization_pools_per_tile_intensity_tails(image_datastore, cuda):
    """Pool pixels beyond each tile's own cutoff across host and GPU memory.

    Parameters
    ----------
    image_datastore : istDatastore
        Four-bit acquisition for the iterative decoder.
    cuda : module
        CuPy with an available CUDA device.
    """
    decoder = istDecode(image_datastore, merfish_bits=4)
    dim = np.arange(1, 11, dtype=np.float32).reshape(1, 2, 5)
    images = [dim, dim[:0], cuda.asarray(dim + 100)]
    background = decoder._normalization_tail_median(images, 10)
    scale = decoder._normalization_tail_median(images, 90, background=background)
    # The lower tails contain 1 and 101. Only 110 survives the upper cutoff
    # after subtracting the pooled background and clipping at zero.
    assert float(background) == 51
    assert float(scale) == 59


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("normalization", ["none", "global", "iterative"])
@pytest.mark.parametrize("image_datastore", ["three_genes"], indirect=True)
def test_decode_pixels_matches_known_codewords_magnitudes_and_rejections(
    cuda, image_datastore, normalization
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
    """
    decoder = istDecode(
        image_datastore, merfish_bits=6, num_gpus=1, verbose=0, excluded_gene_ids=["C"]
    )
    a, b, c = image_datastore.codebook.iloc[:, 1:].to_numpy()
    traces = np.stack(
        [
            a * 0.5,
            b * 0.8,
            c,
            np.zeros(6),
            a * 0.49,
            a,
            [1, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            b * 0.5,
            a * 0.8,
            b * 0.75,
            c * 0.8,
        ],
        axis=1,
    ).astype(np.float32)
    background = np.array([10, 20, 30, 40, 50, 60], dtype=np.float32)
    scale = np.array([2, 4, 8, 16, 32, 64], dtype=np.float32)
    if normalization != "none":
        image_datastore.save_decode_normalization_vectors(
            None, normalization, scale, background
        )
    decoder._prepare_normalization_state(normalization)
    pixels = (
        traces
        if normalization == "none"
        else background[:, None] + scale[:, None] * traces
    )
    scaled, magnitude, distance, indices = decoder._decode_plane(
        pixels.reshape(6, 4, 3), (1.0, 1.8), 0.5177
    )

    np.testing.assert_array_equal(
        cuda.asnumpy(indices).ravel(),
        [0, 1, -1, -1, -1, -1, -1, 0, 1, 0, 1, -1],
    )
    np.testing.assert_allclose(
        cuda.asnumpy(magnitude).ravel(),
        [1, 1.6, 2, 0, 0.98, 2, 1, np.sqrt(3), 1, 1.6, 1.5, 1.6],
        rtol=0,
        atol=0.001,
    )
    np.testing.assert_allclose(
        cuda.asnumpy(distance).ravel(),
        [0, 0, 0, 1, 0, 0, 1, np.sqrt(2 - np.sqrt(3)), 0, 0, 0, 0],
        rtol=0,
        atol=0.001,
    )
    np.testing.assert_allclose(
        cuda.asnumpy(scaled).reshape(6, -1), traces, rtol=0, atol=0.001
    )


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("image_datastore", ["three_genes"], indirect=True)
def test_iterative_normalization_saves_and_keeps_memory_consistent(
    cuda, image_datastore, empty
):
    """Keep global or fitted scales when a fitting round has no coding calls.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    empty : bool
        Use global scales when True. Otherwise fit two transcripts first.
    """
    decoder = istDecode(
        image_datastore,
        merfish_bits=6,
        num_gpus=1,
        verbose=0,
        decode_mode="3d",
        excluded_gene_ids=["B"],
        decode_run_key="fit",
    )
    image_datastore.save_decode_normalization_vectors(
        "fit", "global", [10, 20, 30, 40, 50, 60], [1, 2, 3, 4, 5, 6]
    )
    decoder._prepare_normalization_state("global")
    calls = pd.DataFrame(
        [
            ["A", 1, 2, 3, 4, 20, 30, 40, 50, 5, 6],
            ["C", 3, 4, 5, 6, 1, 2, 60, 70, 80, 90],
        ],
        columns=["gene_id", *decoder._on_bit_columns, *decoder._bit_columns],
    )
    if not empty:
        decoder._iterative_normalization_vectors(calls, iteration=0)

    decoder._iterative_normalization_vectors(
        calls.iloc[:0], iteration=0 if empty else 1
    )

    normalization, background, metadata = (
        image_datastore.load_decode_normalization_vectors("fit", "iterative")
    )
    assert metadata["excluded_gene_ids"] == ["B"]
    # Per-bit on/off medians, with no off-bit samples for bits 3 and 4.
    expected_norm = [10, 20, 30, 40, 50, 60] if empty else [20, 30, 50, 60, 80, 90]
    expected_background = [1, 2, 3, 4, 5, 6] if empty else [1, 2, 0, 0, 5, 6]
    np.testing.assert_array_equal(normalization, expected_norm)
    np.testing.assert_array_equal(background, expected_background)
    traces = cuda.asarray(background + normalization / 2)[:, None]
    np.testing.assert_allclose(cuda.asnumpy(decoder._scale_traces(traces)), 0.5)
