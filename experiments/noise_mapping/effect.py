"""Explain Peak Clipping using the analytically chosen threshold and paired trials."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from rram_mvm.config import (
    MASTER_SEED, INPUT_SEED, WRITE_SEED, READ_SEED,
    WRITE_SD, READ_SD, G_MAX, DEFAULT_INPUTS_PER_TRIAL,
)
from rram_mvm.matrices import generate_matrix
from rram_mvm.noise_mapping import map_peak_clipping
from rram_mvm.io_utils import write_csv
from rram_mvm.plotting import apply_publication_style, save_figure, style_axes


def run():
    folder = Path(__file__).resolve().parent
    size, repeats = 32, 200
    matrix = generate_matrix("Gaussian", size, np.random.default_rng(MASTER_SEED))
    inputs = np.random.default_rng(INPUT_SEED).uniform(
        0, 1, (DEFAULT_INPUTS_PER_TRIAL, size)
    )
    nl = float(np.hypot(WRITE_SD, READ_SD) / G_MAX)
    clipped, threshold = map_peak_clipping(matrix, nl)
    original_peak = float(np.max(np.abs(matrix)))
    ideal = inputs @ matrix
    signal = np.sum(ideal**2)
    offsets = np.random.default_rng(WRITE_SEED).normal(
        0, WRITE_SD, (repeats, size, size)
    ) + np.random.default_rng(READ_SEED).normal(
        0, READ_SD, (repeats, size, size)
    )
    projected_noise = np.einsum("im,tmn->tin", inputs, offsets) / G_MAX
    sndrs, distortions, noises = [], [], []
    for mapped in (matrix, clipped):
        peak = np.max(np.abs(mapped))
        approximation = inputs @ mapped - ideal
        actual = ideal + approximation + projected_noise * peak
        sndrs.append(10 * np.log10(signal / np.sum((actual - ideal)**2, axis=(1, 2))))
        distortions.append(float(np.sum(approximation**2) / signal))
        noises.append(float(size * nl**2 * peak**2 * np.sum(inputs**2) / signal))
    sndrs = np.asarray(sndrs)
    gains = sndrs[1] - sndrs[0]
    gain_mean = float(gains.mean())
    gain_half = 1.96 * gains.std(ddof=1) / np.sqrt(repeats)
    noise_reduction = 1 - (threshold / original_peak)**2

    write_csv(
        folder / "data" / "peak_clipping_effect.csv",
        ("method", "peak", "expected_distortion_over_signal", "expected_noise_over_signal",
         "mean_SNDR_dB"),
        [(name, peak, dist, noise, values.mean()) for name, peak, dist, noise, values
         in zip(("original", "peak_clipping"), (original_peak, threshold),
                distortions, noises, sndrs)],
    )
    write_csv(
        folder / "data" / "peak_clipping_effect_trials.csv",
        ("trial", "original_SNDR_dB", "peak_clipping_SNDR_dB", "gain_dB"),
        [(i + 1, a, b, b - a) for i, (a, b) in enumerate(zip(*sndrs))],
    )

    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.24, wspace=0.32)
    blue, gray, orange = "#0072B2", "#8A8F94", "#D55E00"
    ranks = np.arange(1, matrix.size + 1)
    ax = axes[0]
    ax.plot(ranks, np.sort(np.abs(matrix).ravel())[::-1], color=gray, label="Original", lw=2)
    ax.plot(ranks, np.sort(np.abs(clipped).ravel())[::-1], color=blue, label="Peak Clipping", lw=2)
    ax.axhline(threshold, color=blue, linestyle=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Element rank (descending; log scale)")
    ax.set_ylabel("Absolute weight")
    ax.set_ylim(0, original_peak * 1.15)
    ax.set_title("A   Lower weight peak", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.text(0.97, 0.95, f"Peak: {original_peak:.2f} → {threshold:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=10)

    ax = axes[1]
    noise_pct, distortion_pct = 100 * np.asarray(noises), 100 * np.asarray(distortions)
    ax.bar((0, 1), noise_pct, color=blue, width=0.5, label="Hardware noise")
    ax.bar((0, 1), distortion_pct, bottom=noise_pct, color=orange, width=0.5,
           label="Mapping distortion")
    totals = noise_pct + distortion_pct
    for i, total in enumerate(totals):
        ax.text(i, total + 0.08, f"{total:.2f}%", ha="center", fontsize=10)
    ax.set_xticks((0, 1), ("Original", "Peak Clipping"))
    ax.set_ylabel("Expected error / signal power (%)")
    ax.set_ylim(0, max(totals) * 1.45)
    ax.set_title("B   Noise–distortion trade-off", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    ax = axes[2]
    for a, b in zip(*sndrs):
        ax.plot((0, 1), (a, b), color=blue, alpha=0.055, linewidth=0.65)
    for i, (values, color) in enumerate(zip(sndrs, (gray, blue))):
        ax.scatter(np.full(repeats, i), values, s=7, color=color, alpha=0.25)
        mean = values.mean()
        ci = 1.96 * values.std(ddof=1) / np.sqrt(repeats)
        ax.errorbar(i, mean, yerr=ci, fmt="o", color=color, markersize=8,
                    markeredgecolor="white", capsize=5, linewidth=2, zorder=5)
        ax.text(i, values.min() - 0.9, f"Mean {mean:.2f}", ha="center", fontsize=9)
    ax.set_xticks((0, 1), ("Original", "Peak Clipping"))
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(0, max(sndrs.max() + 2, 22))
    ax.set_ylabel("SNDR (dB)")
    ax.set_title("C   Paired SNDR improvement", loc="left", fontweight="bold")
    ax.text(0.5, 0.95,
            f"Gain: +{gain_mean:.2f} dB\n95% CI [{gain_mean-gain_half:.2f}, {gain_mean+gain_half:.2f}]",
            transform=ax.transAxes, ha="center", va="top", fontsize=10)
    for ax in axes:
        style_axes(ax)
        ax.set_axisbelow(True)
    fig.suptitle("Peak Clipping: lower peak, lower noise, higher SNDR",
                 fontsize=15, fontweight="bold", y=0.97)
    fig.text(0.5, 0.13,
             f"One 32 × 32 Gaussian matrix; 100 inputs; fixed NL = {nl:.4f}. "
             f"Threshold t* = {threshold:.4f}, computed analytically. Noise power reduction: {100*noise_reduction:.1f}%.",
             ha="center", fontsize=9)
    fig.text(0.5, 0.075,
             "B: exact expected output error for these inputs. C: 200 paired write + read noise trials; "
             "points and bars: mean ± 95% CI. Reference: original M.",
             ha="center", fontsize=8.5, color="#555555")
    paths = save_figure(fig, folder / "figures" / "peak_clipping_effect")
    print(f"Threshold={threshold:.6f}; noise reduction={noise_reduction:.3%}; "
          f"paired gain={gain_mean:.4f} dB, CI=[{gain_mean-gain_half:.4f}, {gain_mean+gain_half:.4f}]")
    print(paths)
    return paths


if __name__ == "__main__":
    run()
