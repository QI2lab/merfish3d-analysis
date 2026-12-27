# Welcome to ist3d Documentation

`ist3d` processes 2D and 3D barcoded RNA-FISH data on Linux with NVIDIA GPUs.
Use the [workflow](workflow.md) to create a datastore and register the acquisition.
The [decoder guide](api.md#pixel-decoding) covers the Python and command-line options.

_WARNING: alpha software._ We are sharing this early in case it is useful to other groups. Please expect breaking changes.

## Motivation

Iterative multiplexing experiments, such as MERFISH, typically involve 6D data. These dimensions are `[rounds,tile,channel,z,y,x]` and require significant processing across each dimension to go from raw data to quality controlled transcript 3D localizations and 3D cell outlines.

Additionally, our laboratory, the Quantitative Imaging and Inference Laboratory (qi2lab), specializes in high-throughput 3D microscopy using custom microscopes. This includes purpose built high numerical aperture widefield and oblique plane microscopy platforms. While increased sampling provides more information on the sample, it introduces new challenges due to the increase in data density and more complicated MERFISH decoding inverse problem.

To efficiently perform 3D MERFISH processing, we created this `ist3d` package. The goal of the package is to aid researchers in rapidly and robustly turning gigabyte to petabyte level MERFISH data into decoded transcripts using chunked, compressed file formats and GPU-accelerated processing.

## Features

- Select [ist3d-iterative](api.md#ist3d-iterative) for median-based normalization or [ist3d-cosid](api.md#ist3d-cosid) for regularized cosine normalization.
- Extract connected components in individual XY planes or in a ZYX volume.
- [Datastore](datastore.md) optimized for large-scale imaging data.
    - Read and write OME-NGFF v0.6 Scenes through yaozarrs and TensorStore.
- Processing capabilities for widefield, standard light-sheet, and skewed light-sheet data.
- Rigid, affine, and deformable local tile registration.
    - GPU-accelerated affine registration, SOFIMA residual flow-field
      estimation, and single-pass GPU warping.
- Rigid and affine global registration using [multiview-stitcher](https://multiview-stitcher.github.io/multiview-stitcher/main/)
- GPU-accelerated image processing and decoding.
    - Nearly all image processing functions utilize GPU acceleration through [CuPy](https://cupy.dev/), [CuCIM](https://docs.rapids.ai/api/cucim/stable/), [CuVS](https://docs.rapids.ai/api/cuvs/nightly/), and custom CUDA kernels.
    - Larger-than-GPU-memory block computations are handled using [Ryomen](https://ryomen.readthedocs.io/en/latest/), a lightweight solution that avoids many issues with other distribution computing solutions.
- Use the same optional chromatic estimator, duplicate collapse and blank-fraction filter for both decoders.
- Integrated functionality to leverage machine learning tools such as [Cellpose](https://cellpose.readthedocs.io/en/latest/), [Proseg](https://github.com/dcjones/proseg), and [U-FISH](https://github.com/UFISH-Team/U-FISH).
- Read-only [datastore viewer](viewer.md) with a Qt controller, NDV image
  display, and VisPy sparse overlays for transcripts and cell boundaries.

## Examples

The [comparison setup](examples/comparison/README.md) covers both ist3d decoders,
Serval-CoSiD and Laminar. Follow the dataset-specific instructions for
[4T1 cell culture](examples/4t1_cell_culture/README.md),
[4T1 tumor tissue](examples/4t1_tissue/README.md),
[Zhuang motor cortex](examples/zhuang_lab/README.md) and the
[simulation comparison](examples/simulation/README.md).

The [FISHsim example](examples/fishsim/README.md) generates the ten Serval paper
scenarios and scores both ist3d decoders against their emitter tables. It also
fine-tunes U-FISH on independent simulations and validates on the paper fields.

Multiple examples are provided with the library, including [qi2lab data](examples/qi2lab_human_olfactory_bulb.md), [Zhuang laboratory data](examples/zhuang_lab_mouse_brain.md), and [synthetic data](examples/statphysbio_synthetic.md).

## Current API behavior

The [current API notes](api.md) summarize the active RLGC, PSF generation,
registration, chromatic estimation, segmentation, and decoding defaults used by
the processing wrappers.

## API reference

For more information, check out the [API Reference](reference/index.md).
