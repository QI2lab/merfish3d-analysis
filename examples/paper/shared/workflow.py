"""Build ordered command lists for the paper examples without loading image data."""

from pathlib import Path

SHARED = Path(__file__).resolve().parent


class Analysis:
    """Record one example's local inputs and processing steps.

    Parameters
    ----------
    data : pathlib.Path
        Parent directory of all local acquisitions and configuration files.
    output : pathlib.Path
        Fresh output directory for this example.
    jobs : int
        Maximum number of simultaneous FISHsim simulations.
    """

    def __init__(self, data: Path, output: Path, jobs: int) -> None:
        """Initialize an empty workflow.

        Parameters
        ----------
        data : pathlib.Path
            Directory containing the extracted releases.
        output : pathlib.Path
            Destination for the new datastores and results.
        jobs : int
            Number of concurrent FISHsim simulations.
        """
        self.data = data
        self.output = output
        self.figures = output.parent / "figures"
        self.laminar: Path | None = None
        self.jobs = jobs
        self.inputs: list[Path] = []
        self.links: dict[Path, Path] = {}
        self.steps: list[list[str]] = []

    def add(self, script: Path, *args: str | Path | int) -> None:
        """Schedule a Python script in the active examples environment.

        Parameters
        ----------
        script : pathlib.Path
            Python file to run in its own process.
        *args : str, pathlib.Path or int
            Command-line arguments in execution order.
        """
        if not script.is_file():
            raise FileNotFoundError(script)
        self.steps.append([str(script), *map(str, args)])


def culture_reference(data: Path) -> Path:
    """Locate the shared 4T1 sequencing reference.

    Parameters
    ----------
    data : pathlib.Path
        Directory containing both 4T1 releases.
    """
    return data / "4t1-culture/XP2474_4T1_C1E1_new_bulk.csv"


def experiment(
    job: Analysis, sample: str, source: Path, bulk: Path, laminar_name: str
) -> None:
    """Schedule decoding, optimization and spatial analysis of one acquisition.

    Parameters
    ----------
    job : Analysis
        Workflow with conversion and preprocessing already scheduled.
    sample : str
        Decoder profile for culture, tissue or Zhuang.
    source : pathlib.Path
        Release root containing TIFFs and acquisition metadata.
    bulk : pathlib.Path
        Sequencing reference for the comparison.
    laminar_name : str
        Sample directory created by prepare_laminar.py.
    """
    job.inputs.append(bulk)
    output = job.output
    areas = (3, 2) if sample == "zhuang" else (3,)
    merlin = []
    if sample == "zhuang":
        spots = source / "zhuang_decoded_codewords/spots_mouse1sample1.csv"
        job.inputs.append(spots)
        merlin = ["--merlin", spots]
    for area in areas:
        for method in ("iterative", "cosid"):
            job.add(SHARED / "decode.py", sample, output, method, "--area", area)
    job.add(SHARED / "run_serval.py", sample, source, output, "--published")
    for area in areas:
        job.add(SHARED / "sweep.py", sample, output, bulk, "--area", area, *merlin)
        job.add(SHARED / "penalties.py", sample, output, bulk, "--area", area)
        directory = output / f"area{area}"
        tag = {"culture": "cells", "tissue": "tissue", "zhuang": f"z{area}"}[sample]
        trained = []
        if sample == "culture":
            # The focused FISHsim transfer experiment has its own measurements.
            table = SHARED.parent / "4t1_cell_culture/fine-tuned-penalties.tsv"
            job.inputs.append(table)
            trained = ["--trained-penalties", table]
        job.add(
            SHARED / "figures.py",
            directory,
            "--tag",
            tag,
            "--output",
            job.figures,
            "--penalties",
            directory / "penalties.tsv",
            *trained,
        )
    job.add(SHARED / "prepare_laminar.py", sample, source, output)
    job.laminar = output / "laminar" / laminar_name
    job.add(SHARED / "embed_laminar.py", job.laminar)
    job.add(SHARED / "cluster_laminar.py", job.laminar)
    job.add(SHARED / "plot_laminar.py", job.laminar, "--output", job.figures)
    job.add(SHARED / "laminar_spatial.py", job.laminar)
    job.add(SHARED / "plot_laminar_spatial.py", job.laminar)
