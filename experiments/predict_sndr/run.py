"""Compare MRM and RPR as predictors of write/read SNDR via grouped cross-validation."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from experiments.matrix_scale import MATRIX_TYPES, run_trials
from rram_mvm.config import DEFAULT_SIZES
from rram_mvm.io_utils import write_csv
from rram_mvm.plotting import (
    FAMILY_COLORS,
    FAMILY_MARKERS,
    apply_publication_style,
    save_figure,
    style_axes,
)


EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
FIGURES_DIR = EXP_DIR / "figures"


def grouped_predictions(
    features: np.ndarray, target: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    """Hold out each matrix-family x size condition as one test fold."""
    predictions = np.empty_like(target)
    for group in np.unique(groups):
        test = groups == group
        train = ~test
        train_design = np.column_stack((
            np.ones(np.count_nonzero(train)), features[train]
        ))
        test_design = np.column_stack((
            np.ones(np.count_nonzero(test)), features[test]
        ))
        coefficients = np.linalg.lstsq(train_design, target[train], rcond=None)[0]
        predictions[test] = test_design @ coefficients
    return predictions


def evaluate_models(trial_rows: list[tuple]):
    """Fit grouped-CV linear predictors and compute MAE, RMSE, and R^2."""
    matrix_types = np.asarray([row[0] for row in trial_rows])
    sizes = np.asarray([row[1] for row in trial_rows])
    groups = np.asarray([f"{row[0]}_{row[1]}" for row in trial_rows])
    target = np.asarray([row[4] for row in trial_rows], dtype=float)
    mrm = np.asarray([row[5] for row in trial_rows], dtype=float)
    rpr = np.asarray([row[6] for row in trial_rows], dtype=float)
    log_size = np.log2(sizes)

    features_by_model = {
        "Size only": log_size[:, None],
        "MRM": mrm[:, None],
        "RPR": rpr[:, None],
        "Size + MRM": np.column_stack((log_size, mrm)),
        "Size + RPR": np.column_stack((log_size, rpr)),
    }
    predictions = {
        name: grouped_predictions(features, target, groups)
        for name, features in features_by_model.items()
    }
    results = []
    for name, predicted in predictions.items():
        residual = predicted - target
        results.append((
            name,
            float(np.mean(np.abs(residual))),
            float(np.sqrt(np.mean(residual ** 2))),
            float(1.0 - np.sum(residual ** 2) / np.sum((target - target.mean()) ** 2)),
        ))
    return matrix_types, sizes, target, mrm, rpr, predictions, results


def make_figure(
    matrix_types: np.ndarray,
    sizes: np.ndarray,
    target: np.ndarray,
    mrm: np.ndarray,
    rpr: np.ndarray,
    results: list[tuple],
    stem_path: Path,
) -> tuple[Path, Path]:
    """Render the 3-panel MRM/RPR prediction comparison figure."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9))
    fig.subplots_adjust(
        left=0.065, right=0.985, top=0.79, bottom=0.265, wspace=0.30
    )

    for ax, metric, xlabel, title in (
        (axes[0], mrm, "MRM", "A   MRM vs SNDR"),
        (axes[1], rpr, "RPR", "B   RPR vs SNDR"),
    ):
        for matrix_type in MATRIX_TYPES:
            mask = matrix_types == matrix_type
            ax.scatter(
                metric[mask], target[mask],
                s=32, alpha=0.42,
                marker=FAMILY_MARKERS[matrix_type],
                color=FAMILY_COLORS[matrix_type],
                label=matrix_type,
                linewidths=0,
            )
            for size in DEFAULT_SIZES:
                condition = mask & (sizes == size)
                ax.scatter(
                    np.mean(metric[condition]),
                    np.mean(target[condition]),
                    s=70, marker=FAMILY_MARKERS[matrix_type],
                    facecolor=FAMILY_COLORS[matrix_type],
                    edgecolor="black", linewidth=0.6, zorder=3,
                )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Write + read SNDR (dB)")
        ax.set_ylim(10, 36)
        style_axes(ax)
    axes[0].set_xlim(-0.2, 6.2)
    axes[1].set_xlim(0.15, 1.05)

    ax = axes[2]
    scores = {row[0]: row[1] for row in results}
    model_names = ("Size only", "MRM", "RPR", "Size + MRM", "Size + RPR")
    labels = ("Size\nonly", "MRM", "RPR", "Size\n+ MRM", "Size\n+ RPR")
    bar_colors = ("#999999", "#7B3294", "#008837", "#B28CC5", "#7DBA91")
    heights = [scores[name] for name in model_names]
    bars = ax.bar(
        np.arange(len(model_names)), heights,
        color=bar_colors, edgecolor="black", linewidth=0.5, width=0.72,
    )
    for bar, value in zip(bars, heights):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.12,
            f"{value:.2f}",
            ha="center", va="bottom", fontsize=9,
        )
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_title("C   Held-out prediction error", loc="left", fontweight="bold")
    ax.set_ylabel("MAE (dB; lower is better)")
    ax.set_ylim(0, max(heights) + 0.85)
    ax.set_axisbelow(True)
    style_axes(ax)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.92),
        frameon=False, ncol=3, columnspacing=2,
    )
    fig.suptitle(
        "Can MRM or RPR predict MVM SNDR?",
        fontsize=15, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.12,
        "150 trials: 3 matrix families × 5 sizes × 10 trials. "
        "Small points: trials; outlined points: condition means.",
        ha="center", fontsize=9,
    )
    fig.text(
        0.5, 0.075,
        "Linear models; leave-one-family × size-condition-out validation "
        "(15 folds). Size is log₂(N).",
        ha="center", fontsize=9,
    )
    fig.text(
        0.5, 0.035,
        "RPR = RMS(matrix)/max|element|. Bernoulli and Hadamard both "
        "have RPR = 1.",
        ha="center", fontsize=9, color="#555555",
    )
    return save_figure(fig, stem_path)


def run(
    *,
    trial_rows: list[tuple] | None = None,
    data_dir: Path = DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, object]:
    """Run the SNDR prediction comparison and save CSVs + figure."""
    if trial_rows is None:
        trial_rows, _ = run_trials()
    matrix_types, sizes, target, mrm, rpr, predictions, results = evaluate_models(trial_rows)

    sample_rows = [
        (
            row[0], row[1], row[2], row[4], row[5], row[6],
            predictions["MRM"][i], predictions["RPR"][i],
            predictions["Size only"][i],
            predictions["Size + MRM"][i],
            predictions["Size + RPR"][i],
        )
        for i, row in enumerate(trial_rows)
    ]
    samples_csv = write_csv(
        data_dir / "mrm_rpr_predict_sndr_samples.csv",
        (
            "matrix", "size", "trial", "SNDR_observed_dB",
            "MRM", "RPR",
            "SNDR_pred_MRM_dB", "SNDR_pred_RPR_dB",
            "SNDR_pred_size_only_dB",
            "SNDR_pred_size_MRM_dB", "SNDR_pred_size_RPR_dB",
        ),
        sample_rows,
    )
    scores_csv = write_csv(
        data_dir / "mrm_rpr_prediction_scores.csv",
        ("model", "grouped_cv_MAE_dB", "grouped_cv_RMSE_dB", "grouped_cv_R2"),
        results,
    )
    png_path, pdf_path = make_figure(
        matrix_types, sizes, target, mrm, rpr, results,
        figures_dir / "mrm_rpr_predict_sndr",
    )
    for name, mae, rmse, r2 in results:
        print(f"[predict_sndr] {name:10s}: MAE={mae:.3f} dB, RMSE={rmse:.3f} dB, R2={r2:.3f}")
    return {
        "samples_csv": samples_csv,
        "scores_csv": scores_csv,
        "png": png_path,
        "pdf": pdf_path,
    }


if __name__ == "__main__":
    run()
