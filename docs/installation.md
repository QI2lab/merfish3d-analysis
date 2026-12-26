# Install ist3d

This project uses a single `uv` environment. Clone the repository in your
location of choice and enter the directory.

```bash
git clone https://github.com/qi2lab/ist3d
cd ist3d
```

Install the CUDA 12.9 dependencies into the project environment.

```bash
uv sync
```

For development tools, include the `dev` group.

```bash
uv sync --group dev
```

All package entry points can then be run through `uv run`, for example
`uv run qi2lab-preprocess /path/to/experiment`.

## (Optional) Installing Proseg

Please follow the [Proseg documentation](https://github.com/dcjones/proseg) to
install the command line tool used for downstream RNA-based segmentation
refinement.
