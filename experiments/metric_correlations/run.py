"""Analyze trial-level MRM/RPR associations with SNDR and cluster-bootstrap CIs."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
from scipy.stats import spearmanr

from rram_mvm.config import (
    DEFAULT_INPUTS_PER_TRIAL,
    DEFAULT_SIZES,
    G_MAX,
    MASTER_SEED,
    READ_SD,
    WRITE_SD,
    WRITE_SEED,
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
from rram_mvm.simulation import compute_sndr_db, conductance_scale


EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
FIGURES_DIR = EXP_DIR / "figures"

FAMILIES = ("Gaussian", "Uniform")
TRIALS_PER_CONDITION = 40
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = WRITE_SEED


def generate_trials() -> list[tuple]:
    """Draw one fresh matrix, input batch, and noise pair per trial."""
    rows = []
    for family_index, matrix_type in enumerate(FAMILIES):
        for size in DEFAULT_SIZES:
            for trial_index in range(TRIALS_PER_CONDITION):
                seeds = np.random.SeedSequence(
                    [MASTER_SEED, family_index, size, trial_index]
                ).spawn(4)
                matrix = generate_matrix(
                    matrix_type, size, np.random.default_rng(seeds[0])
                )
                inputs = np.random.default_rng(seeds[1]).uniform(
                    0.0, 1.0, (DEFAULT_INPUTS_PER_TRIAL, size)
                )
                mrm, rpr = compute_matrix_metrics(matrix, zero_tol=0.0)
                ideal = inputs @ matrix
                scale = conductance_scale(matrix, g_max=G_MAX)
                write_offset = np.random.default_rng(seeds[2]).normal(
                    0.0, WRITE_SD, matrix.shape
                )
                read_offset = np.random.default_rng(seeds[3]).normal(
                    0.0, READ_SD, matrix.shape
                )
                actual = inputs @ (scale * matrix + write_offset + read_offset) / scale
                sndr = compute_sndr_db(ideal, actual, eps=0.0)
                rows.append((matrix_type, size, trial_index + 1, mrm, rpr, sndr))
    return rows


def parse_trials(rows: list[tuple]):
    family = np.asarray([row[0] for row in rows])
    size = np.asarray([int(row[1]) for row in rows])
    group = np.asarray([f"{row[0]}_{row[1]}" for row in rows])
    mrm = np.asarray([float(row[3]) for row in rows])
    rpr = np.asarray([float(row[4]) for row in rows])
    sndr = np.asarray([float(row[5]) for row in rows])
    return family, size, group, mrm, rpr, sndr


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def adjusted_pearson_r(
    metric: np.ndarray, sndr: np.ndarray, size: np.ndarray
) -> float:
    """Residual correlation after linear adjustment for log2(size)."""
    controls = np.column_stack((np.ones(len(size)), np.log2(size)))
    metric_residual = metric - controls @ np.linalg.lstsq(controls, metric, rcond=None)[0]
    sndr_residual = sndr - controls @ np.linalg.lstsq(controls, sndr, rcond=None)[0]
    return pearson_r(metric_residual, sndr_residual)


def cluster_bootstrap(
    mrm: np.ndarray, rpr: np.ndarray, sndr: np.ndarray, group: np.ndarray
) -> np.ndarray:
    """Resample the five size conditions within one matrix family."""
    groups = np.unique(group)
    indices = [np.flatnonzero(group == value) for value in groups]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        sampled = rng.integers(0, len(indices), len(indices))
        selected = np.concatenate([indices[index] for index in sampled])
        if np.std(mrm[selected]) <= 1e-12 or np.std(rpr[selected]) <= 1e-12:
            continue
        mrm_r = pearson_r(mrm[selected], sndr[selected])
        rpr_r = pearson_r(rpr[selected], sndr[selected])
        draws.append((mrm_r, rpr_r, rpr_r - mrm_r))
    return np.asarray(draws)


def summarize_family(
    matrix_family: str,
    size: np.ndarray,
    group: np.ndarray,
    mrm: np.ndarray,
    rpr: np.ndarray,
    sndr: np.ndarray,
    draws: np.ndarray,
) -> list[tuple]:
    records = []
    for name, metric, col in (("MRM", mrm, 0), ("RPR", rpr, 1)):
        low, high = np.percentile(draws[:, col], (2.5, 97.5))
        records.append((
            matrix_family, name, pearson_r(metric, sndr),
            float(spearmanr(metric, sndr).statistic),
            adjusted_pearson_r(metric, sndr, size),
            float(low), float(high),
            len(metric), len(np.unique(group)),
        ))
    return records


def make_figure(
    family: np.ndarray,
    mrm: np.ndarray,
    rpr: np.ndarray,
    sndr: np.ndarray,
    records: dict[str, list[tuple]],
    draws: dict[str, np.ndarray],
    stem_path: Path,
) -> tuple[Path, Path]:
    """Render the 2x3 correlation & bootstrap uncertainty figure."""
    apply_publication_style()
    fig, axes = plt.subplots(2, 3, figsize=(14.3, 8.1))
    fig.subplots_adjust(
        left=0.065, right=0.985, top=0.89, bottom=0.22,
        wspace=0.29, hspace=0.42,
    )
    metric_colors = ("#7B3294", "#008837")

    for row, matrix_family in enumerate(FAMILIES):
        mask = family == matrix_family
        family_records = records[matrix_family]
        family_draws = draws[matrix_family]

        for col, (metric, record) in enumerate(
            ((mrm[mask], family_records[0]), (rpr[mask], family_records[1]))
        ):
            ax = axes[row, col]
            letter = "ABCDEF"[row * 3 + col]
            ax.scatter(
                metric, sndr[mask],
                color=FAMILY_COLORS[matrix_family],
                marker=FAMILY_MARKERS[matrix_family],
                s=31, alpha=0.55, linewidths=0,
            )
            ax.set_title(
                f"{letter}   {matrix_family}: {record[1]} vs SNDR",
                loc="left", fontweight="bold",
            )
            ax.set_xscale("log")
            ax.set_xlabel(f"{record[1]} (log scale)")
            ax.set_ylabel("Write + read SNDR (dB)")
            ax.set_ylim(10, 36)
            style_axes(ax)
            ax.text(
                0.96 if col == 0 else 0.04, 0.96,
                f"Pearson r = {record[2]:.2f}\nSpearman ρ = {record[3]:.2f}",
                transform=ax.transAxes, va="top",
                ha="right" if col == 0 else "left", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.88),
            )
            if col == 0:
                ax.set_xlim(float(mrm.min()) * 0.7, float(mrm.max()) * 1.2)
            else:
                ax.set_xlim(0.2, float(rpr.max()) * 1.06)
                ax.xaxis.set_major_locator(FixedLocator((0.25, 0.4, 0.6, 0.8)))
                ax.xaxis.set_major_formatter(
                    FuncFormatter(lambda value, _: f"{value:g}")
                )
                ax.xaxis.set_minor_formatter(NullFormatter())

        ax = axes[row, 2]
        violin = ax.violinplot(
            (family_draws[:, 0], family_draws[:, 1]),
            positions=(1, 2), widths=0.63,
            showmeans=False, showmedians=False, showextrema=False,
        )
        for body, color in zip(violin["bodies"], metric_colors):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.32)
        for index, (record, color) in enumerate(
            zip(family_records, metric_colors), start=1
        ):
            ax.vlines(index, record[5], record[6], color=color, linewidth=3.2, zorder=3)
            ax.scatter(
                [index], [record[2]], s=65, facecolor="white",
                edgecolor=color, linewidth=2, zorder=4,
            )
        letter = "ABCDEF"[row * 3 + 2]
        ax.set_title(
            f"{letter}   {matrix_family}: bootstrap Pearson r",
            loc="left", fontweight="bold",
        )
        ax.set_ylabel("Pearson r with log₁₀(metric)")
        ax.set_xticks((1, 2), ("MRM", "RPR"))
        ax.set_xlim(0.45, 2.55)
        ax.set_ylim(-0.2, 1.02)
        ax.axhline(0, color="#AAB0B5", linewidth=0.8)
        ax.set_axisbelow(True)
        style_axes(ax)

    fig.suptitle(
        "MRM and RPR association with MVM SNDR by matrix family",
        fontsize=15, fontweight="bold", y=0.97,
    )
    fig.text(
        0.5, 0.105,
        "Each family: 200 trials (40 per size; 100 inputs per trial). "
        "Both x axes are log; Pearson r uses log₁₀(metric).",
        ha="center", fontsize=9,
    )
    fig.text(
        0.5, 0.072,
        "C/F: 5,000 bootstraps of five size conditions per family; "
        "vertical bars show 95% intervals. Spearman ρ is unchanged by log.",
        ha="center", fontsize=9,
    )
    fig.text(
        0.5, 0.038,
        f"Gaussian N(0, 0.5²); Uniform U(−√3/2, √3/2). "
        f"Write SD = {WRITE_SD} µS; read SD = {READ_SD} µS.",
        ha="center", fontsize=9, color="#555555",
    )
    return save_figure(fig, stem_path)


def run(
    *,
    data_dir: Path = DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Path]:
    """Run trial-level MRM/RPR correlation analysis and save CSVs + figure."""
    rows = generate_trials()
    trials_csv = write_csv(
        data_dir / "mrm_rpr_gaussian_uniform_trials.csv",
        ("matrix", "size", "trial", "MRM", "RPR", "SNDR_both_dB"),
        rows,
    )

    family, size, group, mrm, rpr, sndr = parse_trials(rows)
    if np.any(mrm <= 0) or np.any(rpr <= 0):
        raise ValueError("MRM and RPR must be positive for log10 correlation")
    log_mrm, log_rpr = np.log10(mrm), np.log10(rpr)

    draws, records = {}, {}
    for matrix_family in FAMILIES:
        mask = family == matrix_family
        draws[matrix_family] = cluster_bootstrap(
            log_mrm[mask], log_rpr[mask], sndr[mask], group[mask]
        )
        records[matrix_family] = summarize_family(
            matrix_family, size[mask], group[mask],
            log_mrm[mask], log_rpr[mask], sndr[mask],
            draws[matrix_family],
        )

    stats_csv = write_csv(
        data_dir / "mrm_rpr_correlation_stats.csv",
        (
            "matrix", "metric", "pearson_r_log10_metric", "spearman_rho",
            "pearson_r_log10_metric_adjusted_log2_size",
            "cluster_bootstrap_ci95_low", "cluster_bootstrap_ci95_high",
            "trial_count", "condition_count",
        ),
        [record for matrix_family in FAMILIES for record in records[matrix_family]],
    )
    bootstrap_csv = write_csv(
        data_dir / "mrm_rpr_correlation_bootstrap.csv",
        (
            "matrix",
            "log10_MRM_pearson_r", "log10_RPR_pearson_r",
            "log10_RPR_minus_log10_MRM_r",
        ),
        [
            (matrix_family, *draw)
            for matrix_family in FAMILIES
            for draw in draws[matrix_family]
        ],
    )
    png_path, pdf_path = make_figure(
        family, mrm, rpr, sndr, records, draws,
        figures_dir / "mrm_rpr_sndr_correlations",
    )
    for matrix_family in FAMILIES:
        for record in records[matrix_family]:
            print(
                f"[metric_correlations] {matrix_family} {record[1]}: "
                f"Pearson r={record[2]:.3f}, Spearman rho={record[3]:.3f}, "
                f"adjusted r={record[4]:.3f}"
            )
    return {
        "trials_csv": trials_csv,
        "stats_csv": stats_csv,
        "bootstrap_csv": bootstrap_csv,
        "png": png_path,
        "pdf": pdf_path,
    }


if __name__ == "__main__":
    run()
