from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
import pytest
import typer

from ist3d.cli.qi2lab_microscopes.pixeldecode import (
    _load_optimization_exclusions_file,
    _optimization_exclusions_path,
    decode_pixels,
)
from ist3d.decoding._iterative import _IterativeDecoder
from ist3d.PixelDecoder import PixelDecoder
from ist3d.qi2labDataStore import qi2labDataStore


@pytest.fixture
def decoder(image_datastore) -> PixelDecoder:
    """Create an iterative decoder with a three-gene codebook.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Synthetic acquisition datastore.
    """
    image_datastore.codebook = pd.DataFrame(
        [["GeneA", 1, 1, 1, 0], ["GeneB", 1, 1, 0, 1], ["GeneC", 1, 0, 1, 1]],
        columns=["gene_id", "bit01", "bit02", "bit03", "bit04"],
    )
    return PixelDecoder(image_datastore, merfish_bits=4, num_gpus=1, verbose=0)


@pytest.mark.unit
def test_load_optimization_exclusions_file_ignores_comments_and_blank_lines(
    tmp_path: Path,
) -> None:
    """Load optimization exclusions file ignores comments and blank lines.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    exclusions_path = tmp_path / "bad_codewords.txt"
    exclusions_path.write_text("# known failures\n\n GeneB \nGeneC\n")

    assert _load_optimization_exclusions_file(exclusions_path) == ["GeneB", "GeneC"]


@pytest.mark.unit
def test_load_optimization_exclusions_file_rejects_empty_input(
    tmp_path: Path,
) -> None:
    """Load optimization exclusions file rejects empty input.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    exclusions_path = tmp_path / "bad_codewords.txt"
    exclusions_path.write_text("\n# no entries\n")

    with pytest.raises(typer.BadParameter, match="contains no gene IDs"):
        _load_optimization_exclusions_file(exclusions_path)


@pytest.mark.unit
def test_relative_exclusions_file_resolves_inside_datastore(tmp_path: Path) -> None:
    """Relative exclusions file resolves inside datastore.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    datastore_path = tmp_path / "qi2labdatastore"

    assert (
        _optimization_exclusions_path(
            datastore_path,
            Path("bad_codewords.txt"),
        )
        == datastore_path / "bad_codewords.txt"
    )


@pytest.mark.unit
def test_absolute_exclusions_file_is_preserved(tmp_path: Path) -> None:
    """Absolute exclusions file is preserved.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    exclusions_path = tmp_path / "bad_codewords.txt"

    assert (
        _optimization_exclusions_path(tmp_path / "qi2labdatastore", exclusions_path)
        == exclusions_path
    )


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["skip", "reprocess"])
def test_cli_rejects_exclusions_when_optimization_will_not_run(
    tmp_path: Path,
    mode: str,
) -> None:
    """CLI rejects exclusions when optimization will not run.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    mode : str
        Workflow that skips normalization optimization.
    """
    exclusions_path = tmp_path / "bad_codewords.txt"

    kwargs = {
        "skip_optimization": mode == "skip",
        "reprocess_existing": mode == "reprocess",
    }
    with pytest.raises(typer.BadParameter, match="cannot be used"):
        decode_pixels(
            root_path=tmp_path,
            optimization_exclusions_file=exclusions_path,
            **kwargs,
        )


@pytest.mark.unit
@pytest.mark.gpu
def test_resolve_exclusions_is_exact_deduplicated_and_index_stable(decoder) -> None:
    """Resolve exclusions is exact deduplicated and index stable.

    Parameters
    ----------
    decoder : PixelDecoder
        Decoder of the synthetic four-bit codebook.
    """
    gene_ids, indices = decoder._resolve_excluded_gene_ids([" GeneB ", "GeneB"])

    assert gene_ids == ("GeneB",)
    assert indices == (1,)
    with pytest.raises(ValueError, match="case-sensitive"):
        decoder._resolve_excluded_gene_ids(["geneb"])


@pytest.mark.unit
@pytest.mark.gpu
def test_resolve_exclusions_rejects_removing_entire_codebook(decoder) -> None:
    """Resolve exclusions rejects removing entire codebook.

    Parameters
    ----------
    decoder : PixelDecoder
        Decoder of the synthetic four-bit codebook.
    """
    with pytest.raises(ValueError, match="every codeword"):
        decoder._resolve_excluded_gene_ids(["GeneA", "GeneB", "GeneC"])


@pytest.mark.unit
def test_excluded_winner_becomes_background_without_index_fallback() -> None:
    """Excluded winner becomes background without index fallback."""
    decoded = np.asarray([0, 1, 2, 1, -1], dtype=np.int16)
    nearest = np.asarray([0, 1, 2, 1, 1], dtype=np.int16)

    _IterativeDecoder._suppress_excluded_codeword_assignments(decoded, nearest, (1,))

    np.testing.assert_array_equal(decoded, np.asarray([0, -1, 2, -1, -1]))


@pytest.mark.unit
@pytest.mark.gpu
def test_exclusion_indices_are_converted_for_array_module() -> None:
    """Exclusion indices are converted for array module."""
    decoded = cp.asarray([0, 1, 2], dtype=cp.int16)
    nearest = cp.asarray([0, 1, 2], dtype=cp.int16)

    _IterativeDecoder._suppress_excluded_codeword_assignments(decoded, nearest, (1,))

    assert decoded.dtype == nearest.dtype
    np.testing.assert_array_equal(cp.asnumpy(decoded), np.asarray([0, -1, 2]))


@pytest.mark.unit
def test_run_scoped_normalization_metadata_round_trips(image_datastore) -> None:
    """Run scoped normalization metadata round trips.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    metadata = {
        "scope": "iterative_optimization",
        "excluded_gene_ids": ["GeneB"],
        "codebook_sha256": "abc123",
    }

    datastore.save_decode_normalization_vectors(
        "run1",
        "iterative",
        np.ones(4, dtype=np.float32),
        np.zeros(4, dtype=np.float32),
        decode_mode="3d",
        metadata=metadata,
    )

    reopened = qi2labDataStore(datastore.datastore_path, validate=False)
    assert reopened.load_decode_normalization_metadata("run1", "iterative") == metadata
    norm, background = reopened.load_decode_normalization_vectors("run1", "iterative")
    np.testing.assert_array_equal(norm, np.ones(4))
    np.testing.assert_array_equal(background, np.zeros(4))
