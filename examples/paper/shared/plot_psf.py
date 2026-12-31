"""Plot the native FISHsim point spread function and its defocused sampling window."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from figure_style import apply_style, canvas, save
from matplotlib.colors import PowerNorm


def plot(psf: np.ndarray, output: Path) -> None:
    """Draw the FISHsim PSF and the five individual image panels.

    Parameters
    ----------
    psf : numpy.ndarray
        Processed FISHsim PSF in YXZ order with 11/60 µm lateral sampling.
    output : Path
        Figure directory.
    """
    # FISHsim reflects floored emitter offsets [-7, 7) about the middle plane.
    middle = psf.shape[2] // 2
    lo, hi = middle - 6, middle + 7
    peak = int(psf.max(axis=(0, 1)).argmax())
    panels = {
        "a_XY_MIP": psf.max(axis=2),
        "b_YZ_MIP": psf.max(axis=1).T,
        "c_XZ_MIP": psf.max(axis=0).T,
        "d_XY_sampled_MIP": psf[:, :, lo : hi + 1].max(axis=2),
        "e_XY_focal_plane": psf[:, :, peak],
    }
    norm = PowerNorm(gamma=0.4, vmin=0, vmax=psf.max())
    cmap = mpl.colormaps["magma"].with_extremes(bad="black")

    def draw(ax: plt.Axes, data: np.ndarray, axial: bool) -> None:
        """Show the 1 µm bar along the lateral axis of each view.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Image panel.
        data : numpy.ndarray
            Projection or single plane in display order.
        axial : bool
            Mark the sampled interval and focal plane in a side view.
        """
        ax.imshow(
            np.ma.masked_equal(data, 0),
            cmap=cmap,
            norm=norm,
            origin="lower",
            interpolation="nearest",
            aspect="auto",
        )
        if axial:
            ax.axhspan(lo - 0.5, hi + 0.5, facecolor="0.68", alpha=0.75, linewidth=0)
            ax.axhline(peak, color="white", linewidth=0.55)
        ny, nx = data.shape
        right, y = nx - 2, 0.065 * ny - 0.5
        ax.plot(
            [right - 60 / 11, right],
            [y, y],
            color="white",
            linewidth=0.8,
            solid_capstyle="butt",
        )
        ax.set(xlim=(-0.5, nx - 0.5), ylim=(-0.5, ny - 0.5))
        ax.set_axis_off()

    path = output / "FISHsim_PSF"
    fig, rows = canvas(len(panels), [1])
    for i, data in enumerate(panels.values()):
        draw(rows[0][i], data, i in (1, 2))
    save(fig, path)

    side, gap = 1160, 28
    width = len(panels) * side + (len(panels) - 1) * gap
    fig = plt.figure(figsize=(width / 800, side / 800), dpi=800)
    for i, data in enumerate(panels.values()):
        ax = fig.add_axes([i * (side + gap) / width, 0, side / width, 1])
        draw(ax, data, i in (1, 2))
    for key, ax in zip(panels, fig.axes, strict=True):
        bounds = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(output / f"{path.name}_{key}.png", bbox_inches=bounds)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from fishsim.psf import load_psf

    apply_style()
    args.output.mkdir(exist_ok=True, parents=True)
    plot(load_psf(), args.output)
