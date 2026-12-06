"""Shared matplotlib styling, color palettes, and figure export helpers."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .io_utils import ensure_dir


FAMILY_COLORS = {
    "Gaussian": "#D55E00",
    "Bernoulli": "#0072B2",
    "Hadamard": "#CC79A7",
    "Uniform": "#0072B2",
}

FAMILY_MARKERS = {
    "Gaussian": "o",
    "Bernoulli": "s",
    "Hadamard": "^",
    "Uniform": "s",
}


def apply_publication_style(
    *,
    font_size: int = 10,
    axes_labelsize: int = 10,
    axes_titlesize: int = 12,
    xtick_labelsize: int = 9,
    ytick_labelsize: int = 9,
) -> None:
    """Configure consistent, publication-friendly matplotlib rcParams."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": font_size,
        "axes.labelsize": axes_labelsize,
        "axes.titlesize": axes_titlesize,
        "xtick.labelsize": xtick_labelsize,
        "ytick.labelsize": ytick_labelsize,
        "pdf.fonttype": 42,
    })


def style_axes(
    ax,
    *,
    grid_axis: str = "y",
    grid_color: str = "#E4E7E9",
    grid_linewidth: float = 0.8,
) -> None:
    """Apply clean spine and grid styling to an axes instance."""
    ax.grid(axis=grid_axis, color=grid_color, linewidth=grid_linewidth)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")


def save_figure(fig, stem_path: Path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Save figure as both PNG and PDF, close it, and return both paths."""
    ensure_dir(stem_path.parent)
    png_path = stem_path.with_suffix(".png")
    pdf_path = stem_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path
