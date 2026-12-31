"""Run the paper analyses or reproduce the plots from source data."""

import argparse
import os
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

from shared.workflow import SHARED, Analysis

HERE = Path(__file__).resolve().parent
EXAMPLES = ("statphysbio", "fishsim", "4t1_cell_culture", "4t1_tissue", "zhuang_lab")


def main() -> None:
    """Check all requested inputs before creating any datastores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data",
        type=Path,
        help="Raw datasets, or the manuscript directory or Source_data.zip with --figures-only.",
    )
    parser.add_argument(
        "results", type=Path, help="Parent of the new results directories."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--only", choices=EXAMPLES, help="Run a single example.")
    mode.add_argument(
        "--figures-only",
        action="store_true",
        help="Replot the manuscript source data without running the raw analyses.",
    )
    parser.add_argument(
        "--fonts", type=Path, help="Directory containing the four Arial TrueType faces."
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="Concurrent FISHsim simulations."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without reading data or creating files.",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")

    data, results = args.data.resolve(), args.results.resolve()
    analyses = []
    if args.figures_only:
        analysis = Analysis(data, results / "figures", args.jobs)
        archive = data if data.suffix == ".zip" else data / "Source_data.zip"
        analysis.inputs.append(archive)
        analysis.add(SHARED / "reproduce_figures.py", archive, analysis.output)
        analyses.append(analysis)
    else:
        for name in (args.only,) if args.only else EXAMPLES:
            analysis = Analysis(data, results / name, args.jobs)
            # Load the local workflow by path so it cannot shadow the FISHsim package.
            workflow = runpy.run_path(str(HERE / name / "workflow.py"))
            workflow["plan"](analysis)
            analyses.append(analysis)
        samples = [job.laminar for job in analyses if job.laminar is not None]
        if samples:
            # The spatial comparisons share axes and a legend across specimens.
            analyses[-1].add(
                SHARED / "plot_laminar_spatial.py",
                *samples,
                "--output",
                results / "figures",
            )

    if not args.dry_run:
        for analysis in analyses:
            if analysis.output.exists() or analysis.output.is_symlink():
                parser.error(
                    f"{analysis.output} already exists. Choose a fresh results directory."
                )
            for path in (*analysis.inputs, *analysis.links.values()):
                if not path.is_file():
                    parser.error(f"Missing input {path}")

    env = dict(os.environ, MPLBACKEND="Agg")
    if args.fonts:
        env["IST3D_FIGURE_FONTS"] = str(args.fonts.resolve())
    if not args.dry_run and not args.figures_only and args.only != "statphysbio":
        # Check font availability before starting a long simulation or GPU run.
        subprocess.run(
            [sys.executable, str(SHARED / "figure_style.py")], check=True, env=env
        )
    for analysis in analyses:
        if not args.dry_run:
            # Each workflow creates its output when its first inputs are ready.
            # A failed FISHsim download can then be retried with the same path.
            for link, source in analysis.links.items():
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(source)
        for step in analysis.steps:
            command = [sys.executable, *step]
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
