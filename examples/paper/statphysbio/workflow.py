"""Process the two StatPhysBio distributions at three axial spacings."""

from pathlib import Path

from shared.workflow import SHARED, Analysis

HERE = Path(__file__).resolve().parent
INPUTS = (
    "aligned_1.tiff",
    "GT_spots.csv",
    "codebook.csv",
    "bit_order.csv",
    "scan_metadata.csv",
)


def plan(job: Analysis) -> None:
    """Schedule each pair of ist3d decoders and the default Serval comparison.

    Parameters
    ----------
    job : Analysis
        Paths to the StatPhysBio simulation release and results.
    """
    for sample in ("cells", "flat"):
        for spacing in ("0.315", "1.0", "1.5"):
            case = Path(f"example_16bit_{sample}") / spacing
            raw = job.data / "merfish3d_analysis-simulation" / case
            output = job.output / case
            # The converter writes sim_acquisition beside its five input files.
            job.links.update({output / name: raw / name for name in INPUTS})
            job.add(HERE / "run_decoders.py", output)
            job.add(
                SHARED / "run_serval.py",
                "simulation",
                raw,
                output,
                "--profile",
                "default",
                "--published",
            )
    job.add(HERE / "scoring.py", job.output)
    job.add(SHARED / "simulation_tables.py", job.output)
    job.add(SHARED / "tune.py", job.output)
