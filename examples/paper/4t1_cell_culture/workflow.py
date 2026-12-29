"""Process the 15 overlapping 4T1 culture fields."""

from shared.workflow import SHARED, Analysis, culture_reference, experiment


def plan(job: Analysis) -> None:
    """Schedule the 4T1 cell culture comparison.

    Parameters
    ----------
    job : Analysis
        Local release and output paths for the culture sample.
    """
    raw = job.data / "4t1-culture"
    job.inputs.extend(
        raw / name
        for name in (
            "codebook_0_C1E1_codebook.csv",
            "dataorganization.csv",
            "microscope_parameters.json",
            "positions.csv",
        )
    )
    job.inputs.extend(
        raw / f"merFISH_merged_{cycle:02d}_{tile:03d}.tiff"
        for cycle in range(1, 10)
        for tile in range(15)
    )
    job.add(SHARED / "convert_4t1.py", "culture", raw, job.output)
    job.add(SHARED / "preprocess_4t1.py", job.output)
    experiment(job, "culture", raw, culture_reference(job.data), "4T1-cell-culture")
