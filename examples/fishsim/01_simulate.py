"""Generate the ten primary scenarios in the Serval paper with FISHsim."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import yaml
from fishsim.psf import load_psf
from fishsim.run import simulate

REVISION = "0ef6d604e3a70c28038f8629119f8a007561ce56"
CONFIG = (
    f"https://raw.githubusercontent.com/Roth-Lab/serval-fishsim-smk/{REVISION}/config"
)


def fetch(root: Path, name: str) -> Path:
    """Download a paper input once.

    Parameters
    ----------
    root : Path
        Benchmark directory.
    name : str
        Path relative to the upstream config directory.
    """
    path = root / "config" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(f"{CONFIG}/{name}", timeout=60) as response:
            path.write_bytes(response.read())
    return path


def generate(scenario: str, root: Path, seed: int) -> None:
    """Simulate one replicate with the upstream paper settings.

    Parameters
    ----------
    scenario : str
        Scenario name from paper.yaml.
    root : Path
        Replicate directory containing the paper inputs.
    seed : int
        Seed for both random generators used by FISHsim.
    """
    folder = root / scenario
    folder.mkdir(exist_ok=True)
    image = folder / "spot_img.tif"
    emitters = folder / "emitters.tsv.gz"
    if image.exists() and emitters.exists():
        return
    config = root / "config"
    print(f"Simulating {scenario} with seed {seed}", flush=True)
    # FISHsim uses both the seeded Generator and the global NumPy/SciPy RNG.
    np.random.seed(seed)
    simulate(
        codebook_file=config / "codebook.tsv",
        config_file=config / "runs" / "paper" / f"{scenario}.yaml",
        data_org_file=config / "data_org.tsv",
        emitter_file=emitters,
        img_file=image,
        seed=seed,
    )
    print(f"Finished {scenario} with seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scenarios", nargs="*", help="Default: all paper scenarios")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="Seed 0 is the paper field. Save other seeds under seed-N.",
    )
    args = parser.parse_args()
    if not all(0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Seeds must be unsigned 32-bit integers.")
    manifest = yaml.safe_load(fetch(args.root, "paper.yaml").read_text())
    # The upstream manifest also contains an eleventh, unpublished scenario.
    published = manifest["runs"][:10]
    runs = args.scenarios or published
    if not set(runs).issubset(published) or len(set(runs)) != len(runs):
        parser.error("Supply unique names from scenario1 through scenario10.")
    for name in ("codebook.tsv", "data_org.tsv"):
        fetch(args.root, name)
    for run in runs:
        fetch(args.root, f"runs/paper/{run}.yaml")
    psf = load_psf()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks = []
        for seed in dict.fromkeys(args.seeds):
            root = args.root if seed == 0 else args.root / f"seed-{seed}"
            root.mkdir(exist_ok=True)
            if seed and not (root / "config").exists():
                (root / "config").symlink_to("../config", target_is_directory=True)
            np.save(root / "psf_yx.npy", psf[:, :, psf.shape[2] // 2])
            for name in runs:
                tasks.append(pool.submit(generate, name, root, seed))
        for task in tasks:
            task.result()
