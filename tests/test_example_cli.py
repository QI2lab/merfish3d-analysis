"""Command-line parsing and dispatch for the standalone example workflows."""

import runpy
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ist3d.cli.qi2lab_microscopes import pixeldecode as qi2lab_decode

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/paper/zhuang_lab"
runner = CliRunner()


@pytest.mark.unit
def test_registration_cli_rejects_conflicting_stages_before_processing():
    """Registration CLI rejects conflicting stages before processing."""
    example = runpy.run_path(str(EXAMPLES / "02_register_and_deconvolve.py"))
    result = runner.invoke(example["app"], ["data", "--local-only", "--global-only"])

    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


@pytest.mark.unit
@pytest.mark.parametrize("measured, expected", [(2.8, 3), (4, 3), (5.1, 5)])
def test_nearest_sampling_preset_preserves_first_key_on_ties(measured, expected):
    """Nearest sampling preset preserves first key on ties.

    Parameters
    ----------
    measured : float
        Measured multiple of the Nyquist spacing.
    expected : float
        Expected nearest Nyquist-spacing preset.
    """
    assert (
        qi2lab_decode._nearest_nyquist_multiple({3.0: 0.7, 5.0: 0.2}, measured)
        == expected
    )
