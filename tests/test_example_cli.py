"""Command-line parsing and dispatch for the standalone example workflows."""

import runpy
from pathlib import Path

import pytest
from typer.testing import CliRunner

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
