"""Process the 54 4T1 tumor fields and the nuclear stain."""

from shared.workflow import SHARED, Analysis, culture_reference, experiment


def plan(job: Analysis) -> None:
    """Schedule the 4T1 tumor tissue comparison.

    Parameters
    ----------
    job : Analysis
        Local release and output paths for the tissue sample.
    """
    raw = job.data / "4t1-tissue"
    images = raw / "MERFISH_Tissue_raw_unaligned_images/merlin_data"
    job.inputs.extend(
        raw / name
        for name in (
            "codebook.csv",
            "dataorganization.csv",
            "microscope.json",
            "positions.csv",
        )
    )
    job.inputs.extend(
        images / f"merFISH_merged_{cycle:02d}_{tile:03d}.tiff"
        for cycle in range(1, 10)
        for tile in range(54)
    )
    job.add(SHARED / "convert_4t1.py", "tissue", raw, job.output)
    job.add(SHARED / "preprocess_4t1.py", job.output)
    experiment(job, "tissue", raw, culture_reference(job.data), "4T1-tissue")
