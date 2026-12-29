"""Regenerate the ten FISHsim scenarios with defocused and focused PSFs."""

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SCENARIOS = tuple(f"scenario{i}" for i in range(1, 11))


def _use_simulator(source: Path) -> None:
    """Select the patched FISHsim copy in a fresh worker process.

    Parameters
    ----------
    source : pathlib.Path
        Temporary directory containing the FISHsim package for this PSF window.
    """
    sys.path.insert(0, str(source))


def _generate(root: Path, scenario: str, seed: int) -> None:
    """Generate the readout stack and emitter table for one field.

    Parameters
    ----------
    root : pathlib.Path
        Output directory for one PSF window and seed.
    scenario : str
        Scenario name matching a local YAML configuration.
    seed : int
        Common random seed for the two PSF windows.
    """
    from fishsim.run import simulate

    config = root / "config"
    field = root / scenario
    field.mkdir()
    print(f"Simulating {field} with seed {seed}", flush=True)
    # FISHsim uses both the global NumPy random state and a seeded Generator.
    np.random.seed(seed)
    simulate(
        codebook_file=config / "codebook.tsv",
        config_file=config / "runs" / "paper" / f"{scenario}.yaml",
        data_org_file=config / "data_org.tsv",
        emitter_file=field / "emitters.tsv.gz",
        img_file=field / "spot_img.tif",
        seed=seed,
    )


def main() -> None:
    """Apply the benchmark patches to a temporary copy and simulate both windows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Local FISHsim configuration directory."
    )
    parser.add_argument("output", type=Path, help="Directory for the two PSF windows.")
    parser.add_argument(
        "--jobs", type=int, default=1, help="Concurrent CPU simulations."
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=SCENARIOS,
        default=SCENARIOS,
        help="Generate only these scenarios in both PSF windows.",
    )
    replicas = parser.add_mutually_exclusive_group()
    replicas.add_argument(
        "--include-training",
        action="store_true",
        help="Also generate seeds 1 through 10 for U-FISH training.",
    )
    replicas.add_argument(
        "--seeds", type=int, nargs="+", help="Generate these seeds in both windows."
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    seeds = range(11) if args.include_training else dict.fromkeys(args.seeds or [0])
    if not all(0 <= seed < 2**32 for seed in seeds):
        parser.error("Seeds must be unsigned 32-bit integers.")
    scenarios = tuple(dict.fromkeys(args.scenarios))
    config = args.config.resolve()
    inputs = ["codebook.tsv", "data_org.tsv"]
    inputs.extend(f"runs/paper/{scenario}.yaml" for scenario in SCENARIOS)
    for name in inputs:
        if not (config / name).is_file():
            parser.error(f"Missing input {config / name}")
    for window in ("defocused", "focused"):
        if (args.output / window).exists():
            parser.error(
                f"{args.output / window} already exists. Choose a new output directory."
            )

    import fishsim
    from fishsim.psf import load_psf

    psf = load_psf()
    midpoint = psf.shape[2] // 2
    peak = int(psf.max(axis=(0, 1)).argmax())
    with TemporaryDirectory() as directory:
        source = Path(directory)
        shutil.copytree(
            Path(fishsim.__file__).parent,
            source / "fishsim",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        # Both windows use the camera correction. Only the second shifts the PSF.
        for window, plane, patch in (
            ("defocused", midpoint, "fishsim.patch"),
            ("focused", peak, "focus.patch"),
        ):
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--no-index",
                    Path(__file__).resolve().with_name(patch),
                ],
                cwd=source,
                check=True,
            )
            # Spawn prevents workers from inheriting the parent's unpatched imports.
            with ProcessPoolExecutor(
                max_workers=args.jobs,
                mp_context=get_context("spawn"),
                initializer=_use_simulator,
                initargs=(source,),
            ) as pool:
                tasks = []
                for seed in seeds:
                    root = args.output / window
                    if seed:
                        root = root / f"seed-{seed}"
                    root.mkdir(parents=True, exist_ok=True)
                    (root / "config").symlink_to(config, target_is_directory=True)
                    np.save(root / "psf_yx.npy", psf[:, :, plane])
                    for scenario in scenarios:
                        tasks.append(pool.submit(_generate, root, scenario, seed))
                for task in tasks:
                    task.result()


if __name__ == "__main__":
    main()
