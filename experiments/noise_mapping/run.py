"""Compare Frobenius and input-aware noise-resistant matrix mappings."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from rram_mvm.config import (
    DEFAULT_INPUTS_PER_TRIAL, G_MAX,
    INPUT_SEED, MASTER_SEED, READ_SD, READ_SEED, WRITE_SD, WRITE_SEED,
)
from rram_mvm.io_utils import write_csv
from rram_mvm.matrices import compute_rpr, generate_matrix
from rram_mvm.noise_mapping import map_frobenius_clip, map_input_aware
from rram_mvm.plotting import apply_publication_style, save_figure, style_axes
from rram_mvm.simulation import conductance_scale


EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
FIGURES_DIR = EXP_DIR / "figures"

MATRIX_SIZE = 32
NOISE_TRIALS = 200
DESIGN_NL_MULTIPLIERS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
METHODS = (
    ("method_1a", "Method 1A · Frobenius clipping", map_frobenius_clip),
    ("method_1b", "Method 1B · input-aware mapping", map_input_aware),
)


def mean_and_ci95(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    halfwidth = 1.96 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return mean, mean - halfwidth, mean + halfwidth


def run_experiment() -> tuple[list[tuple], list[tuple], float]:
    """Evaluate both mappings with one matrix, inputs, and paired noise draws."""
    matrix = generate_matrix("Gaussian", MATRIX_SIZE, np.random.default_rng(MASTER_SEED))
    inputs = np.random.default_rng(INPUT_SEED).uniform(
        0.0, 1.0, (DEFAULT_INPUTS_PER_TRIAL, MATRIX_SIZE)
    )
    ideal = inputs @ matrix
    ideal_centered = ideal.ravel() - ideal.mean()
    ideal_norm = np.linalg.norm(ideal_centered)
    signal_power = np.sum(ideal**2)
    physical_nl = float(np.hypot(WRITE_SD, READ_SD) / G_MAX)

    write_offsets = np.random.default_rng(WRITE_SEED).normal(
        0.0, WRITE_SD, (NOISE_TRIALS, MATRIX_SIZE, MATRIX_SIZE)
    )
    read_offsets = np.random.default_rng(READ_SEED).normal(
        0.0, READ_SD, (NOISE_TRIALS, MATRIX_SIZE, MATRIX_SIZE)
    )
    write_projection = np.einsum("im,tmn->tin", inputs, write_offsets)
    read_projection = np.einsum("im,tmn->tin", inputs, read_offsets)

    summary_rows, trial_rows = [], []
    for method_key, _, mapper in METHODS:
        for multiplier in DESIGN_NL_MULTIPLIERS:
            design_nl = multiplier * physical_nl
            if method_key == "method_1a":
                mapped, threshold = mapper(matrix, design_nl)
            else:
                mapped, threshold = mapper(matrix, inputs, design_nl)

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
                method_key, multiplier, design_nl, threshold, rpr,
                corr_mean, corr_low, corr_high,
                sndr_mean, sndr_low, sndr_high,
            ))
            trial_rows.extend(
                (method_key, multiplier, trial + 1, float(corr), float(sndr))
                for trial, (corr, sndr) in enumerate(zip(correlations, sndrs))
            )
    return summary_rows, trial_rows, physical_nl


def make_figure(
    method_key: str,
    method_title: str,
    summary_rows: list[tuple],
    physical_nl: float,
    stem_path: Path,
) -> tuple[Path, Path]:
    """Render one three-panel RPR/correlation/SNDR mapping comparison."""
    rows = [row for row in summary_rows if row[0] == method_key]
    data = np.asarray([row[1:] for row in rows], dtype=float)
    x = data[:, 0]

    apply_publication_style(xtick_labelsize=9)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.79, bottom=0.27, wspace=0.31)
    specs = (
        ("A   Matrix RPR", "RPR", 3, None, None, "#CC79A7"),
        ("B   Write-only correlation", "Pearson correlation", 4, 5, 6, "#D55E00"),
        ("C   SNDR", "SNDR (dB)", 7, 8, 9, "#0072B2"),
    )
    for ax, (title, ylabel, value_col, low_col, high_col, color) in zip(axes, specs):
        values = data[:, value_col]
        if low_col is None:
            ax.plot(x, values, marker="o", color=color, linewidth=1.8, markersize=5.5)
        else:
            errors = np.asarray([
                values - data[:, low_col], data[:, high_col] - values,
            ])
            ax.errorbar(
                x, values, yerr=errors, marker="o", color=color,
                linewidth=1.8, markersize=5.5, capsize=3, elinewidth=1.0,
            )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [f"{value:g}" for value in x])
        ax.set_xlim(-0.1, x.max() + 0.1)
        ax.axvline(1.0, color="#A8ADB1", linestyle=":", linewidth=1)
        style_axes(ax)

    axes[0].set_ylim(0, max(1.0, data[:, 3].max() * 1.15))
    corr_low = max(0, np.floor((data[:, 5].min() - 0.005) * 100) / 100)
    axes[1].set_ylim(corr_low, 1.005)
    sndr_low = min(0, 5 * np.floor((data[:, 8].min() - 1) / 5))
    axes[2].set_ylim(sndr_low, 5 * np.ceil((data[:, 9].max() + 1) / 5))

    fig.suptitle(
        f"{method_title} on one 32 × 32 Gaussian matrix",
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


def run(
    *, data_dir: Path = DATA_DIR, figures_dir: Path = FIGURES_DIR,
) -> dict[str, Path]:
    """Run both mapping methods and save per-method figures plus shared CSVs."""
    summary_rows, trial_rows, physical_nl = run_experiment()
    summary_csv = write_csv(
        data_dir / "noise_mapping_summary.csv",
        (
            "method", "design_nl_multiplier", "design_nl", "peak_threshold",
            "RPR", "correlation_write_mean", "correlation_ci95_low",
            "correlation_ci95_high", "SNDR_mean_dB", "SNDR_ci95_low_dB",
            "SNDR_ci95_high_dB",
        ),
        summary_rows,
    )
    trials_csv = write_csv(
        data_dir / "noise_mapping_trials.csv",
        ("method", "design_nl_multiplier", "trial", "correlation_write", "SNDR_dB"),
        trial_rows,
    )
    result = {"summary_csv": summary_csv, "trials_csv": trials_csv}
    for method_key, method_title, _ in METHODS:
        png, pdf = make_figure(
            method_key, method_title, summary_rows, physical_nl,
            figures_dir / f"noise_mapping_{method_key}",
        )
        result[f"{method_key}_png"] = png
        result[f"{method_key}_pdf"] = pdf
        print(f"[noise_mapping] Saved {png.name} and {pdf.name}")
    return result


if __name__ == "__main__":
    run()
