"""Compare correlation, SNDR, and MRM across matrix families and sizes."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from rram_mvm.config import (
    DEFAULT_INPUTS_PER_TRIAL,
    DEFAULT_SIZES,
    G_MAX,
    MASTER_SEED,
    READ_SD,
    WRITE_SD,
)
from rram_mvm.io_utils import write_csv
from rram_mvm.matrices import compute_matrix_metrics, generate_matrix
from rram_mvm.plotting import (
    FAMILY_COLORS,
    FAMILY_MARKERS,
    apply_publication_style,
    save_figure,
    style_axes,
)
from rram_mvm.simulation import evaluate_noisy_mvm


EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
FIGURES_DIR = EXP_DIR / "figures"

MATRIX_TYPES = ("Gaussian", "Bernoulli", "Hadamard")
MATRIX_SEED_IDS = {"Gaussian": 0, "Bernoulli": 1, "Hadamard": 3}
TRIALS = 10
T_CRITICAL_95_DF9 = 2.262157


def evaluate_trial(matrix_type: str, size: int, trial_index: int) -> tuple[float, float, float, float]:
    """Draw inputs and noise (plus matrix for stochastic families) and evaluate metrics."""
    matrix_index = MATRIX_SEED_IDS[matrix_type]
    seeds = np.random.SeedSequence(
        [MASTER_SEED, matrix_index, size, trial_index]
    ).spawn(4)

    matrix = generate_matrix(matrix_type, size, np.random.default_rng(seeds[0]))
    mrm, rpr = compute_matrix_metrics(matrix)

    inputs = np.random.default_rng(seeds[1]).uniform(
        0.0, 1.0, (DEFAULT_INPUTS_PER_TRIAL, size)
    )
    write_offset = np.random.default_rng(seeds[2]).normal(0.0, WRITE_SD, matrix.shape)
    read_offset = np.random.default_rng(seeds[3]).normal(0.0, READ_SD, matrix.shape)

    corr, sndr = evaluate_noisy_mvm(inputs, matrix, write_offset, read_offset, g_max=G_MAX)
    return corr, sndr, mrm, rpr


def run_trials() -> tuple[list[tuple], list[tuple]]:
    """Run all family x size x trial combinations and return (trial_rows, summary_rows)."""
    trial_rows, summary_rows = [], []
    for matrix_type in MATRIX_TYPES:
        for size in DEFAULT_SIZES:
            results = []
            for trial_index in range(TRIALS):
                corr, sndr, mrm, rpr = evaluate_trial(matrix_type, size, trial_index)
                trial_rows.append((
                    matrix_type, size, trial_index + 1, corr, sndr, mrm, rpr
                ))
                results.append((corr, sndr, mrm, rpr))
            corr_mean, sndr_mean, mrm_mean, rpr_mean = np.mean(results, axis=0)
            summary_rows.append((
                matrix_type, size, TRIALS, DEFAULT_INPUTS_PER_TRIAL,
                WRITE_SD, READ_SD, corr_mean, sndr_mean, mrm_mean, rpr_mean,
            ))
    return trial_rows, summary_rows


def mean_and_ci(
    trial_rows: list[tuple], matrix_type: str, metric_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-size means and 95% t confidence interval half-widths."""
    means, lower_errors, upper_errors = [], [], []
    for size in DEFAULT_SIZES:
        values = np.asarray([
            row[metric_index] for row in trial_rows
            if row[0] == matrix_type and row[1] == size
        ], dtype=float)
        mean = float(np.mean(values))
        halfwidth = float(
            T_CRITICAL_95_DF9 * np.std(values, ddof=1) / np.sqrt(TRIALS)
        )
        lower = mean - halfwidth
        upper = mean + halfwidth
        if metric_index == 3:  # Pearson correlation is bounded by [-1, 1].
            lower = max(-1.0, lower)
            upper = min(1.0, upper)
        means.append(mean)
        lower_errors.append(mean - lower)
        upper_errors.append(upper - mean)
    return np.asarray(means), np.asarray([lower_errors, upper_errors])


def make_figure(trial_rows: list[tuple], stem_path: Path) -> tuple[Path, Path]:
    """Render the 3-panel scaling comparison figure (PNG and PDF)."""
    apply_publication_style(axes_labelsize=11)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.9))
    fig.subplots_adjust(
        left=0.06, right=0.985, bottom=0.29, top=0.83, wspace=0.28
    )
    x = np.arange(len(DEFAULT_SIZES))
    styles = {
        "Gaussian": {"linestyle": "-", "offset": -0.06},
        "Bernoulli": {"linestyle": "--", "offset": 0.0},
        "Hadamard": {"linestyle": "-.", "offset": 0.06},
    }

    for matrix_type in MATRIX_TYPES:
        style = styles[matrix_type]
        for ax, metric_index in zip(axes, (3, 4, 5)):
            means, errors = mean_and_ci(trial_rows, matrix_type, metric_index)
            ax.errorbar(
                x + style["offset"], means, yerr=errors, label=matrix_type,
                color=FAMILY_COLORS[matrix_type], marker=FAMILY_MARKERS[matrix_type],
                linestyle=style["linestyle"], linewidth=1.8,
                markersize=6, markerfacecolor="white",
                markeredgewidth=1.7, capsize=3, elinewidth=1.2,
            )

    for ax in axes:
        ax.set_xticks(x, [str(size) for size in DEFAULT_SIZES])
        ax.set_xlim(-0.3, len(DEFAULT_SIZES) - 0.7)
        ax.set_xlabel("Matrix size N (N × N)")
        style_axes(ax)

    axes[0].set_title("A   Write-only correlation", loc="left", fontweight="bold")
    axes[0].set_ylabel("Pearson correlation")
    axes[0].set_ylim(0.9915, 1.0005)
    axes[0].set_yticks((0.992, 0.994, 0.996, 0.998, 1.000))

    axes[1].set_title("B   Write + read SNDR", loc="left", fontweight="bold")
    axes[1].set_ylabel("SNDR (dB)")
    sndr_max = max(row[4] for row in trial_rows)
    sndr_axis_max = 5 * np.ceil((sndr_max + 2) / 5)
    axes[1].set_ylim(0, sndr_axis_max)
    axes[1].set_yticks(np.arange(0, sndr_axis_max + 1, 5))

    axes[2].set_title("C   Matrix MRM", loc="left", fontweight="bold")
    axes[2].set_ylabel("MRM")
    mrm_max = max(row[5] for row in trial_rows)
    axes[2].set_ylim(0, np.ceil(mrm_max + 0.5))

    inset = axes[2].inset_axes([0.08, 0.59, 0.48, 0.34])
    for matrix_type in ("Gaussian", "Bernoulli"):
        style = styles[matrix_type]
        means, errors = mean_and_ci(trial_rows, matrix_type, 5)
        inset.errorbar(
            x + style["offset"], means, yerr=errors,
            color=FAMILY_COLORS[matrix_type], marker=FAMILY_MARKERS[matrix_type],
            linestyle=style["linestyle"], linewidth=1.1,
            markersize=3.5, markerfacecolor="white",
            markeredgewidth=1, capsize=2, elinewidth=0.8,
        )
    inset.set_xlim(-0.3, len(DEFAULT_SIZES) - 0.7)
    inset.set_ylim(0, 1.3)
    inset.set_xticks((0, 2, 4), ("2", "8", "32"))
    inset.set_yticks((0, 0.5, 1.0))
    inset.tick_params(labelsize=7, direction="out")
    inset.set_title("Low-MRM zoom (0–1.3)", fontsize=8, pad=2)
    inset.grid(axis="y", color="#E4E7E9", linewidth=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98),
        frameon=False, ncol=3, columnspacing=1.6, handlelength=2.2,
    )
    fig.text(
        0.5, 0.12,
        "Points: mean of 10 trials; bars: 95% t CI. "
        "MRM = smallest singular value / maximum absolute matrix element.",
        ha="center", fontsize=9,
    )
    fig.text(
        0.5, 0.07,
        "Each trial uses 100 random input vectors. Gaussian/Bernoulli matrices are "
        "redrawn; Hadamard is fixed.",
        ha="center", fontsize=9, color="#555555",
    )
    fig.text(
        0.5, 0.035,
        f"Write SD = {WRITE_SD} µS; read SD = {READ_SD} µS. "
        "Panel A uses an expanded y-axis (0.9915–1.0005).",
        ha="center", fontsize=9, color="#555555",
    )
    return save_figure(fig, stem_path)


def run(
    *,
    data_dir: Path = DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, object]:
    """Execute the matrix scale comparison experiment and save CSVs + figure."""
    trial_rows, summary_rows = run_trials()
    trials_csv = write_csv(
        data_dir / "matrix_scale_trials.csv",
        ("matrix", "size", "trial", "correlation_write", "SNDR_both_dB", "MRM", "RPR"),
        trial_rows,
    )
    metrics_csv = write_csv(
        data_dir / "matrix_scale_metrics.csv",
        (
            "matrix", "size", "trials", "inputs_per_trial",
            "write_sd_uS", "read_sd_uS",
            "correlation_mean", "SNDR_mean_dB", "MRM_mean", "RPR_mean",
        ),
        summary_rows,
    )
    png_path, pdf_path = make_figure(
        trial_rows, figures_dir / "matrix_scale_comparison"
    )
    print(f"[matrix_scale] Saved {metrics_csv.name}, {trials_csv.name}, {png_path.name}")
    return {
        "trial_rows": trial_rows,
        "summary_rows": summary_rows,
        "trials_csv": trials_csv,
        "metrics_csv": metrics_csv,
        "png": png_path,
        "pdf": pdf_path,
    }


if __name__ == "__main__":
    run()
