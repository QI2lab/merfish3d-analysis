"""Generate the ten primary scenarios in the Serval paper with FISHsim."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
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


def generate(scenario: str, *, root: Path) -> None:
    """Simulate replicate zero with the upstream paper settings.

    Parameters
    ----------
    scenario : str
        Scenario name from paper.yaml.
    root : Path
        Benchmark directory containing the downloaded inputs.
    """
    folder = root / scenario
    folder.mkdir(exist_ok=True)
    image = folder / "spot_img.tif"
    emitters = folder / "emitters.tsv.gz"
    if image.exists() and emitters.exists():
        return
    config = root / "config"
    print(f"Simulating {scenario}", flush=True)
    # FISHsim uses both the seeded Generator and the global NumPy/SciPy RNG.
    np.random.seed(0)
    simulate(
        codebook_file=config / "codebook.tsv",
        config_file=config / "runs" / "paper" / f"{scenario}.yaml",
        data_org_file=config / "data_org.tsv",
        emitter_file=emitters,
        img_file=image,
        seed=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scenarios", nargs="*", help="Default: all paper scenarios")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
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
    np.save(args.root / "psf_yx.npy", psf[:, :, psf.shape[2] // 2])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(partial(generate, root=args.root), runs))
