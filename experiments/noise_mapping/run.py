"""Compare Peak Clipping and SVD truncation on the same noisy MVM trials."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from experiments.svd_truncation.run import CUTOFF_FRACTIONS
from rram_mvm.config import (
    DEFAULT_INPUTS_PER_TRIAL, G_MAX, INPUT_SEED, MASTER_SEED,
    READ_SD, READ_SEED, WRITE_SD, WRITE_SEED,
)
from rram_mvm.io_utils import write_csv
from rram_mvm.matrices import compute_rpr, generate_matrix
from rram_mvm.noise_mapping import map_peak_clipping
from rram_mvm.plotting import apply_publication_style, save_figure, style_axes
from rram_mvm.simulation import conductance_scale


EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
FIGURES_DIR = EXP_DIR / "figures"
MATRIX_SIZE = 32
NOISE_TRIALS = 200
DESIGN_NL_MULTIPLIERS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
METHODS = (
    ("peak_clipping", "Peak Clipping", "#0072B2", "o", "-"),
    ("svd_truncation", "SVD truncation", "#D55E00", "s", "--"),
)


def mean_and_ci95(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    halfwidth = 1.96 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return mean, mean - halfwidth, mean + halfwidth


def run_experiment() -> tuple[list[tuple], list[tuple], float, float]:
    """Evaluate both mappings with identical matrix, inputs, and noise draws."""
    matrix = generate_matrix("Gaussian", MATRIX_SIZE, np.random.default_rng(MASTER_SEED))
    inputs = np.random.default_rng(INPUT_SEED).uniform(
        0.0, 1.0, (DEFAULT_INPUTS_PER_TRIAL, MATRIX_SIZE)
    )
    ideal = inputs @ matrix
    ideal_centered = ideal.ravel() - ideal.mean()
    ideal_norm = np.linalg.norm(ideal_centered)
    signal_power = np.sum(ideal**2)
    matrix_norm = np.linalg.norm(matrix)
    physical_nl = float(np.hypot(WRITE_SD, READ_SD) / G_MAX)
    u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
    sigma_max = float(singular_values[0])

    write_offsets = np.random.default_rng(WRITE_SEED).normal(
        0.0, WRITE_SD, (NOISE_TRIALS, MATRIX_SIZE, MATRIX_SIZE)
    )
    read_offsets = np.random.default_rng(READ_SEED).normal(
        0.0, READ_SD, (NOISE_TRIALS, MATRIX_SIZE, MATRIX_SIZE)
    )
    write_projection = np.einsum("im,tmn->tin", inputs, write_offsets)
    read_projection = np.einsum("im,tmn->tin", inputs, read_offsets)

    summary_rows, trial_rows = [], []
    settings = (
        ("peak_clipping", "NL multiplier", DESIGN_NL_MULTIPLIERS),
        ("svd_truncation", "σmax cutoff fraction", CUTOFF_FRACTIONS),
    )
    for method, setting_name, values in settings:
        for setting_value in values:
            if method == "peak_clipping":
                mapped, _ = map_peak_clipping(
                    matrix, setting_value * physical_nl
                )
            elif setting_value == 0:
                mapped = matrix.copy()
            else:
                kept = singular_values.copy()
                kept[kept < setting_value * sigma_max] = 0.0
                mapped = (u * kept) @ vh

            distortion = float(np.linalg.norm(mapped - matrix) / matrix_norm)
            rpr = compute_rpr(mapped)
            scale = conductance_scale(mapped, g_max=G_MAX)
            mapped_output = inputs @ mapped
            write_outputs = mapped_output + write_projection / scale
            both_outputs = write_outputs + read_projection / scale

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
                method, setting_name, setting_value, distortion, rpr,
                corr_mean, corr_low, corr_high,
                sndr_mean, sndr_low, sndr_high,
            ))
            trial_rows.extend(
                (method, setting_name, setting_value, distortion,
                 trial + 1, float(corr), float(sndr))
                for trial, (corr, sndr) in enumerate(zip(correlations, sndrs))
            )
    return summary_rows, trial_rows, physical_nl, sigma_max


def make_figure(
    summary_rows: list[tuple], physical_nl: float, sigma_max: float,
    stem_path: Path,
) -> tuple[Path, Path]:
    """Render shared-axis three-panel comparison of the two mappings."""
    peak_rows = [row for row in summary_rows if row[0] == "peak_clipping"]
    matched_distortion = 100 * next(
        row[3] for row in peak_rows if row[2] == 1.0
    )
    max_distortion = 100 * max(row[3] for row in summary_rows)
    min_corr_ci = min(row[6] for row in summary_rows)
    max_sndr_ci = max(row[10] for row in summary_rows)

    apply_publication_style(xtick_labelsize=9)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.75, bottom=0.29, wspace=0.31)
    specs = (
        ("A   Matrix RPR", "RPR", 4, None, None),
        ("B   Write-only correlation", "Pearson correlation", 5, 6, 7),
        ("C   SNDR", "SNDR (dB)", 8, 9, 10),
    )
    for ax, (title, ylabel, value_col, low_col, high_col) in zip(axes, specs):
        for method, label, color, marker, line_style in METHODS:
            rows = sorted(
                (row for row in summary_rows if row[0] == method),
                key=lambda row: row[3],
            )
            x = 100 * np.asarray([row[3] for row in rows])
            values = np.asarray([row[value_col] for row in rows])
            if low_col is None:
                ax.plot(
                    x, values, marker=marker, linestyle=line_style,
                    color=color, linewidth=1.8, markersize=5.5, label=label,
                )
            else:
                low = np.asarray([row[low_col] for row in rows])
                high = np.asarray([row[high_col] for row in rows])
                ax.errorbar(
                    x, values, yerr=np.asarray([values - low, high - values]),
                    marker=marker, linestyle=line_style, color=color,
                    linewidth=1.8, markersize=5.5, capsize=3,
                    elinewidth=1.0, label=label,
                )
        ax.axvline(
            matched_distortion, color="#A8ADB1", linestyle=":", linewidth=1,
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.5, max_distortion + 1)
        style_axes(ax)

    axes[0].set_ylim(0, 1.05 * max(row[4] for row in summary_rows))
    corr_axis_low = max(0, np.floor((min_corr_ci - 0.005) * 100) / 100)
    axes[1].set_ylim(corr_axis_low, 1.005)
    axes[2].set_ylim(0, 5 * np.ceil((max_sndr_ci + 1) / 5))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.89),
        frameon=False, ncol=2,
    )
    fig.suptitle(
        "Peak Clipping vs SVD truncation on one 32 × 32 Gaussian matrix",
        fontsize=15, fontweight="bold", y=0.985,
    )
    fig.supxlabel(
        r"Relative matrix change $\|\tilde{M}-M\|_F/\|M\|_F$ (%)",
        fontsize=10, y=0.165,
    )
    fig.text(
        0.5, 0.095,
        f"Peak Clipping: design NL = 0–3× physical NL ({physical_nl:.4f}); "
        f"SVD cutoff = 0–30% of original σmax ({sigma_max:.2f}). "
        "Dotted line: Peak Clipping at 1× NL.",
        ha="center", fontsize=8.7,
    )
    fig.text(
        0.5, 0.053,
        "Same matrix, 100 inputs and 200 paired noise trials; ideal output uses original M. "
        f"Bars: 95% CI. B y-axis starts at {corr_axis_low:.2f}.",
        ha="center", fontsize=8.7, color="#555555",
    )
    return save_figure(fig, stem_path)


def make_peak_clipping_figure(
    summary_rows: list[tuple], physical_nl: float, stem_path: Path,
) -> tuple[Path, Path]:
    """Restore the original three-panel Peak Clipping parameter sweep."""
    rows = [row for row in summary_rows if row[0] == "peak_clipping"]
    x = np.asarray([row[2] for row in rows])
    apply_publication_style(xtick_labelsize=9)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.79, bottom=0.27, wspace=0.31)
    specs = (
        ("A   Matrix RPR", "RPR", 4, None, None, "#CC79A7"),
        ("B   Write-only correlation", "Pearson correlation", 5, 6, 7, "#D55E00"),
        ("C   SNDR", "SNDR (dB)", 8, 9, 10, "#0072B2"),
    )
    for ax, (title, ylabel, value_col, low_col, high_col, color) in zip(axes, specs):
        values = np.asarray([row[value_col] for row in rows])
        if low_col is None:
            ax.plot(x, values, marker="o", color=color, linewidth=1.8, markersize=5.5)
        else:
            low = np.asarray([row[low_col] for row in rows])
            high = np.asarray([row[high_col] for row in rows])
            ax.errorbar(
                x, values, yerr=np.asarray([values - low, high - values]),
                marker="o", color=color, linewidth=1.8, markersize=5.5,
                capsize=3, elinewidth=1.0,
            )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [f"{value:g}" for value in x])
        ax.set_xlim(-0.1, x.max() + 0.1)
        ax.axvline(1.0, color="#A8ADB1", linestyle=":", linewidth=1)
        style_axes(ax)

    axes[0].set_ylim(0, max(1.0, max(row[4] for row in rows) * 1.15))
    corr_low = max(0, np.floor((min(row[6] for row in rows) - 0.005) * 100) / 100)
    axes[1].set_ylim(corr_low, 1.005)
    axes[2].set_ylim(0, 5 * np.ceil((max(row[10] for row in rows) + 1) / 5))
    fig.suptitle(
        "Peak Clipping on one 32 × 32 Gaussian matrix",
        fontsize=15, fontweight="bold", y=0.975,
    )
    fig.supxlabel(
        "Design NL / physical NL (0 = original matrix; dotted line = matched NL)",
        fontsize=10, y=0.145,
    )
    fig.text(
        0.5, 0.078,
        f"Physical NL = {physical_nl:.4f}; evaluation noise fixed for all mappings. "
        "100 inputs; 200 paired noise trials; bars: 95% CI.",
        ha="center", fontsize=9,
    )
    fig.text(
        0.5, 0.038,
        "Ideal output uses the original matrix. Correlation uses write noise; "
        f"SNDR uses write + read noise. Panel B y-axis starts at {corr_low:.2f}.",
        ha="center", fontsize=9, color="#555555",
    )
    return save_figure(fig, stem_path)


def run(*, data_dir: Path = DATA_DIR, figures_dir: Path = FIGURES_DIR) -> dict[str, Path]:
    """Save shared data, the comparison, and the standalone Peak Clipping figure."""
    summary_rows, trial_rows, physical_nl, sigma_max = run_experiment()
    summary_csv = write_csv(
        data_dir / "noise_mapping_summary.csv",
        (
            "method", "setting", "setting_value", "relative_frobenius_change",
            "RPR", "correlation_write_mean", "correlation_ci95_low",
            "correlation_ci95_high", "SNDR_mean_dB", "SNDR_ci95_low_dB",
            "SNDR_ci95_high_dB",
        ),
        summary_rows,
    )
    trials_csv = write_csv(
        data_dir / "noise_mapping_trials.csv",
        (
            "method", "setting", "setting_value", "relative_frobenius_change",
            "trial", "correlation_write", "SNDR_dB",
        ),
        trial_rows,
    )
    png, pdf = make_figure(
        summary_rows, physical_nl, sigma_max,
        figures_dir / "noise_mapping_comparison",
    )
    peak_png, peak_pdf = make_peak_clipping_figure(
        summary_rows, physical_nl, figures_dir / "noise_mapping_peak_clipping",
    )
    print(f"[noise_mapping] Saved {png.name}, {peak_png.name} and PDFs")
    return {
        "summary_csv": summary_csv, "trials_csv": trials_csv,
        "png": png, "pdf": pdf,
        "peak_clipping_png": peak_png, "peak_clipping_pdf": peak_pdf,
    }


if __name__ == "__main__":
    run()
