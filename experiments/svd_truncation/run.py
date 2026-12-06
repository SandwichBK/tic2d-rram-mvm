"""Measure MRM and MVM accuracy after truncating small singular values."""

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
from rram_mvm.plotting import apply_publication_style, save_figure, style_axes
from rram_mvm.simulation import conductance_scale


EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
FIGURES_DIR = EXP_DIR / "figures"

MATRIX_SIZE = 32
NOISE_TRIALS = 200
# Cutoffs are fractions of the original matrix's largest singular value.
CUTOFF_FRACTIONS = (0, 0.005, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)


def mean_and_ci95(values: np.ndarray) -> tuple[float, float, float]:
    """Return (mean, ci95_low, ci95_high) using normal approximation."""
    mean = float(np.mean(values))
    halfwidth = 1.96 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return mean, mean - halfwidth, mean + halfwidth


def run_experiment() -> tuple[list[tuple], list[tuple]]:
    """Run SVD truncation across cutoffs and return (summary_rows, trial_rows)."""
    matrix = generate_matrix("Gaussian", MATRIX_SIZE, np.random.default_rng(MASTER_SEED))
    inputs = np.random.default_rng(INPUT_SEED).uniform(
        0.0, 1.0, (DEFAULT_INPUTS_PER_TRIAL, MATRIX_SIZE)
    )
    ideal = inputs @ matrix
    signal_power = np.sum(ideal ** 2)
    ideal_centered = ideal.ravel() - ideal.mean()
    ideal_norm = np.linalg.norm(ideal_centered)

    u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
    sigma_max = singular_values[0]
    write_offsets = np.random.default_rng(WRITE_SEED).normal(
        0.0, WRITE_SD, (NOISE_TRIALS, MATRIX_SIZE, MATRIX_SIZE)
    )
    read_offsets = np.random.default_rng(READ_SEED).normal(
        0.0, READ_SD, (NOISE_TRIALS, MATRIX_SIZE, MATRIX_SIZE)
    )

    summary_rows, trial_rows = [], []
    for fraction in CUTOFF_FRACTIONS:
        cutoff = fraction * sigma_max
        kept = singular_values.copy()
        kept[kept < cutoff] = 0.0
        removed = int(np.count_nonzero(kept == 0.0))
        truncated_matrix = (u * kept) @ vh
        scale = conductance_scale(truncated_matrix, g_max=G_MAX)
        mrm = (
            0.0 if removed else float(singular_values[-1] / np.max(np.abs(matrix)))
        )

        write_outputs = inputs @ (scale * truncated_matrix + write_offsets) / scale
        both_outputs = inputs @ (
            scale * truncated_matrix + write_offsets + read_offsets
        ) / scale

        write_flat = write_outputs.reshape(NOISE_TRIALS, -1)
        write_centered = write_flat - write_flat.mean(axis=1, keepdims=True)
        correlations = (
            write_centered @ ideal_centered
            / (np.linalg.norm(write_centered, axis=1) * ideal_norm)
        )
        correlations = np.clip(correlations, -1.0, 1.0)
        error_power = np.sum((both_outputs - ideal) ** 2, axis=(1, 2))
        sndrs = 10.0 * np.log10(signal_power / error_power)

        corr_mean, corr_low, corr_high = mean_and_ci95(correlations)
        sndr_mean, sndr_low, sndr_high = mean_and_ci95(sndrs)
        summary_rows.append((
            fraction, cutoff, removed, MATRIX_SIZE - removed, mrm,
            corr_mean, corr_low, corr_high,
            sndr_mean, sndr_low, sndr_high,
        ))
        for trial_index, (corr, sndr) in enumerate(zip(correlations, sndrs), start=1):
            trial_rows.append((fraction, trial_index, float(corr), float(sndr)))
    return summary_rows, trial_rows


def make_figure(summary_rows: list[tuple], stem_path: Path) -> tuple[Path, Path]:
    """Render the 3-panel SVD truncation figure (PNG and PDF)."""
    data = np.asarray(summary_rows)
    x = np.arange(len(summary_rows))
    tick_labels = [f"{100 * row[0]:g}\n({row[2]})" for row in summary_rows]

    apply_publication_style(xtick_labelsize=8)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8))
    fig.subplots_adjust(
        left=0.075, right=0.985, top=0.79, bottom=0.31, wspace=0.31
    )
    specs = (
        ("A   Matrix MRM", "MRM", 4, None, None, "#CC79A7"),
        ("B   Write-only correlation", "Pearson correlation", 5, 6, 7, "#D55E00"),
        ("C   Write + read SNDR", "SNDR (dB)", 8, 9, 10, "#0072B2"),
    )

    for ax, (title, ylabel, value_col, low_col, high_col, color) in zip(axes, specs):
        values = data[:, value_col]
        if low_col is None:
            ax.plot(
                x, values, marker="o", color=color, linewidth=1.8, markersize=5.5
            )
        else:
            errors = np.asarray([
                values - data[:, low_col],
                data[:, high_col] - values,
            ])
            ax.errorbar(
                x, values, yerr=errors, marker="o",
                color=color, linewidth=1.8, markersize=5.5,
                capsize=3, elinewidth=1.0,
            )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, tick_labels)
        ax.set_xlim(-0.3, len(x) - 0.7)
        ax.axvline(0.5, color="#A8ADB1", linestyle=":", linewidth=1)
        style_axes(ax)

    axes[0].set_ylim(0, data[:, 4].max() * 1.18)
    corr_min = data[:, 6].min()
    corr_axis_low = max(0, np.floor((corr_min - 0.005) * 100) / 100)
    axes[1].set_ylim(corr_axis_low, 1.005)
    axes[2].set_ylim(0, 5 * np.ceil((data[:, 10].max() + 1) / 5))

    fig.suptitle(
        "Small-singular-value truncation of one 32 × 32 Gaussian matrix",
        fontsize=15, fontweight="bold", y=0.975,
    )
    fig.supxlabel(
        "SVD cutoff (% of original σmax); number set to zero in parentheses",
        fontsize=10, y=0.16,
    )
    fig.text(
        0.5, 0.085,
        "Control at 0%; all metrics use the same matrix and 100 input vectors. "
        "Error bars: 95% CI over 200 paired noise trials.",
        ha="center", fontsize=9,
    )
    fig.text(
        0.5, 0.045,
        f"Ideal output uses the original matrix; write SD = {WRITE_SD} µS, "
        f"read SD = {READ_SD} µS. Panel B y-axis starts at {corr_axis_low:.2f}.",
        ha="center", fontsize=9, color="#555555",
    )
    return save_figure(fig, stem_path)


def run(
    *,
    data_dir: Path = DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Path]:
    """Run SVD truncation experiment and save CSVs + figure."""
    summary_rows, trial_rows = run_experiment()
    summary_csv = write_csv(
        data_dir / "gaussian_svd_truncation.csv",
        (
            "cutoff_fraction_sigma_max", "cutoff_absolute",
            "singular_values_zeroed", "effective_rank", "MRM",
            "correlation_write_mean", "correlation_ci95_low",
            "correlation_ci95_high", "SNDR_both_mean_dB",
            "SNDR_ci95_low_dB", "SNDR_ci95_high_dB",
        ),
        summary_rows,
    )
    trials_csv = write_csv(
        data_dir / "gaussian_svd_truncation_trials.csv",
        ("cutoff_fraction_sigma_max", "trial", "correlation_write", "SNDR_both_dB"),
        trial_rows,
    )
    png_path, pdf_path = make_figure(
        summary_rows, figures_dir / "gaussian_svd_truncation"
    )
    print(f"[svd_truncation] Saved {summary_csv.name}, {trials_csv.name}, {png_path.name}")
    return {
        "summary_csv": summary_csv,
        "trials_csv": trials_csv,
        "png": png_path,
        "pdf": pdf_path,
    }


if __name__ == "__main__":
    run()
