from pathlib import Path

import pytest
import typer

from ist3d import istDecode
from ist3d.cli.decode import (
    _load_optimization_exclusions_file,
    decode_pixels,
)


@pytest.fixture
def decoder(image_datastore) -> istDecode:
    """Create an iterative decoder with a three-gene codebook.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    return istDecode(image_datastore, merfish_bits=6, num_gpus=1, verbose=0)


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
@pytest.mark.parametrize("image_datastore", ["three_genes"], indirect=True)
def test_resolve_exclusions_is_exact_deduplicated_and_index_stable(decoder) -> None:
    """Resolve exclusions is exact deduplicated and index stable.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic six-bit codebook.
    """
    gene_ids, indices = decoder._resolve_excluded_gene_ids([" B ", "B"])

    assert gene_ids == ("B",)
    assert indices == (1,)
    with pytest.raises(ValueError, match="case-sensitive"):
        decoder._resolve_excluded_gene_ids(["b"])


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["three_genes"], indirect=True)
def test_resolve_exclusions_rejects_removing_entire_codebook(decoder) -> None:
    """Resolve exclusions rejects removing entire codebook.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic six-bit codebook.
    """
    with pytest.raises(ValueError, match="every codeword"):
        decoder._resolve_excluded_gene_ids(["A", "B", "C"])
