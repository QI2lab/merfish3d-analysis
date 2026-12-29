"""Collect the pinned FISHsim inputs for both PSF windows."""

import argparse
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

REVISION = "0ef6d604e3a70c28038f8629119f8a007561ce56"
CONFIG_URL = (
    f"https://raw.githubusercontent.com/Roth-Lab/serval-fishsim-smk/{REVISION}/config"
)
SCENARIOS = tuple(f"scenario{i}" for i in range(1, 11))
INPUTS = (
    "codebook.tsv",
    "data_org.tsv",
    *(f"runs/paper/{name}.yaml" for name in SCENARIOS),
)


def prepare_config(local: Path, output: Path) -> None:
    """Copy available inputs and download missing files from the benchmark revision.

    Parameters
    ----------
    local : pathlib.Path
        Optional existing configuration directory under the raw data root.
    output : pathlib.Path
        New configuration directory shared by both simulation windows.
    """
    # Collect the small input set before writing so a failed request leaves no
    # partial configuration in the results directory.
    files = {}
    for name in INPUTS:
        path = local / name
        if path.is_file():
            files[name] = path.read_bytes()
        else:
            url = f"{CONFIG_URL}/{name}"
            print(f"Downloading {url}", flush=True)
            try:
                with urlopen(url, timeout=60) as response:
                    files[name] = response.read()
            except (URLError, TimeoutError) as error:
                raise OSError(f"Could not download {url}. {error}") from error
        if not files[name].strip():
            raise ValueError(f"Empty FISHsim input {name}")

    output.mkdir(parents=True)
    for name, data in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path, help="Look here for existing inputs.")
    parser.add_argument("output", type=Path, help="New run's configuration directory.")
    args = parser.parse_args()
    prepare_config(args.local, args.output)
