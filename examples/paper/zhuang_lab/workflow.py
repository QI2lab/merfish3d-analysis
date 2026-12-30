"""Process mouse 1, sample 1 of the Zhuang motor cortex acquisition."""

from pathlib import Path

from shared.workflow import Analysis, experiment

HERE = Path(__file__).resolve().parent


def plan(job: Analysis) -> None:
    """Schedule conversion, segmentation and both component size comparisons.

    Parameters
    ----------
    job : Analysis
        Paths to the motor cortex release and results.
    """
    data = job.data / "zhuang-data"
    raw = data / "mop/mouse_sample1_raw"
    job.inputs.extend(
        raw / "additional_files" / name
        for name in (
            "codebook.csv",
            "data_organization_raw.csv",
            "microscope.json",
            "fov_positions/mouse1_sample1.txt",
        )
    )
    job.inputs.extend(
        raw / f"mouse1_sample1_raw/aligned_images{tile}.tif" for tile in range(448)
    )
    job.add(
        HERE / "01_convert_to_datastore.py",
        raw,
        "--output-path",
        job.output / "qi2labdatastore",
    )
    job.add(HERE / "02_register_and_deconvolve.py", job.output, "--decon-readouts")
    job.add(HERE / "03_cellpose_segmentation.py", job.output)
    experiment(
        job, "zhuang", raw, data / "elife-90029-fig2-data1-v1.xlsx", "Zhuang-MOp"
    )
