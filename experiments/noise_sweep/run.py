"""Sweep write-noise standard deviation for single-matrix RRAM MVM evaluation."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from rram_mvm.config import (
    DEFAULT_INPUTS_PER_TRIAL,
    G_MAX,
    INPUT_SEED,
    MASTER_SEED,
    READ_SD,
    READ_SEED,
    WRITE_SD,
    WRITE_SEED,
)
from rram_mvm.io_utils import write_csv
from rram_mvm.matrices import generate_matrix
from rram_mvm.plotting import (
    FAMILY_COLORS,
    apply_publication_style,
    save_figure,
    style_axes,
)
from rram_mvm.simulation import compute_sndr_db, conductance_scale, pearson_correlation


EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
FIGURES_DIR = EXP_DIR / "figures"

DEFAULT_FAMILIES = ("Gaussian", "Bernoulli")
DEFAULT_SIZE = 32
WRITE_SCAN_MIN = 0.0
WRITE_SCAN_MAX = 3.16
SCAN_POINTS = 17
NUM_WRITES = 200
NUM_READS = 20


def build_scan_grid(
    scan_min: float = WRITE_SCAN_MIN,
    scan_max: float = WRITE_SCAN_MAX,
    num_points: int = SCAN_POINTS,
    reference_sd: float = WRITE_SD,
) -> np.ndarray:
    """Build write-noise scan grid ensuring exact inclusion of reference_sd."""
    values = np.linspace(scan_min, scan_max, num_points)
    matches = np.flatnonzero(np.isclose(values, reference_sd, rtol=0.0, atol=1e-12))
    if matches.size:
        values[matches[0]] = reference_sd
    else:
        values = np.sort(np.append(values, reference_sd))
    return values


def run_sweep(
    family: str,
    size: int = DEFAULT_SIZE,
    *,
    matrix_seed: int = MASTER_SEED,
    input_seed: int = INPUT_SEED,
    write_seed: int = WRITE_SEED,
    read_seed: int = READ_SEED,
    num_inputs: int = DEFAULT_INPUTS_PER_TRIAL,
    num_writes: int = NUM_WRITES,
    num_reads: int = NUM_READS,
) -> list[tuple[float, float, float]]:
    """Sweep write noise SD and return (write_sd_uS, correlation_write, SNDR_both_dB) rows."""
    matrix = generate_matrix(family, size, np.random.default_rng(matrix_seed))
    inputs = np.random.default_rng(input_seed).uniform(0.0, 1.0, (num_inputs, size))
    ideal = inputs @ matrix
    scale = conductance_scale(matrix, g_max=G_MAX)
    target = scale * matrix
    np.testing.assert_allclose(inputs @ target / scale, ideal, atol=1e-12)

    write_sd_values = build_scan_grid()
    write_rng = np.random.default_rng(write_seed)
    read_rng = np.random.default_rng(read_seed)

    rows = []
    for write_sd in write_sd_values:
        write_correlations = []
        both_sndrs = []
        for _ in range(num_writes):
            write_offset = write_rng.normal(0.0, write_sd, matrix.shape)
            actual_write = target + write_offset
            write_correlations.append(
                pearson_correlation(ideal, inputs @ actual_write / scale)
            )
            for _ in range(num_reads):
                read_offset = read_rng.normal(0.0, READ_SD, matrix.shape)
                both_sndrs.append(
                    compute_sndr_db(ideal, inputs @ (actual_write + read_offset) / scale)
                )
        rows.append((
            float(write_sd),
            float(np.mean(write_correlations)),
            float(np.mean(both_sndrs)),
        ))
    return rows


def plot_sweep(
    family: str,
    size: int,
    rows: list[tuple[float, float, float]],
    stem_path: Path,
) -> tuple[Path, Path]:
    """Plot write-only correlation and write+read SNDR vs write noise SD."""
    data = np.asarray(rows, dtype=float)
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.82, bottom=0.18, wspace=0.28)
    color = FAMILY_COLORS.get(family, "#0072B2")

    panels = (
        (axes[0], 1, "A   Write-only correlation", "Mean Pearson correlation"),
        (axes[1], 2, "B   Write + read SNDR", "Mean SNDR (dB)"),
    )
    for ax, col, title, ylabel in panels:
        values = data[:, col].copy()
        values[~np.isfinite(values)] = np.nan
        ax.plot(data[:, 0], values, color=color, marker="o", linewidth=1.8, markersize=5)
        ax.axvline(
            WRITE_SD, color="#777777", linestyle="--", linewidth=1.1,
            label=f"Reference write SD ({WRITE_SD} uS)",
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Write noise standard deviation (uS)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=9)
        style_axes(ax)

    fig.suptitle(
        f"{family} matrix ({size} x {size}): write-noise sweep (read SD = {READ_SD} uS)",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    return save_figure(fig, stem_path)


def run(
    families: tuple[str, ...] = DEFAULT_FAMILIES,
    size: int = DEFAULT_SIZE,
    *,
    data_dir: Path = DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, dict[str, Path]]:
    """Run write-noise sweeps for the requested matrix families."""
    outputs = {}
    for family in families:
        rows = run_sweep(family, size=size)
        tag = f"noise_sweep_{family.lower()}_{size}x{size}"
        csv_path = write_csv(
            data_dir / f"{tag}.csv",
            ("write_sd_uS", "correlation_write", "SNDR_both_dB"),
            rows,
        )
        png_path, pdf_path = plot_sweep(family, size, rows, figures_dir / tag)

        data = np.asarray(rows, dtype=float)
        ref_idx = np.flatnonzero(np.isclose(data[:, 0], WRITE_SD))[0]
        print(
            f"[noise_sweep] {family} ({size}x{size}) @ write_sd={WRITE_SD} uS: "
            f"corr={data[ref_idx, 1]:.6f}, SNDR={data[ref_idx, 2]:.4f} dB"
        )
        outputs[family] = {"csv": csv_path, "png": png_path, "pdf": pdf_path}
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--families",
        nargs="+",
        default=list(DEFAULT_FAMILIES),
        help="Matrix families to sweep (Gaussian, Bernoulli, Hadamard, Uniform).",
    )
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="Matrix size N.")
    args = parser.parse_args()
    run(tuple(args.families), size=args.size)


if __name__ == "__main__":
    main()
