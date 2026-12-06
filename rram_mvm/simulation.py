"""Differential-conductance RRAM MVM noise simulation and accuracy metrics."""

import numpy as np

from .config import G_MAX


def conductance_scale(matrix: np.ndarray, g_max: float = G_MAX) -> float:
    """Return scaling factor k = G_MAX / max(|W|) mapping weights to conductance (uS)."""
    return float(g_max / np.max(np.abs(matrix)))


def pearson_correlation(ideal: np.ndarray, actual: np.ndarray) -> float:
    """Pearson correlation between flattened ideal and actual MVM outputs."""
    return float(np.corrcoef(ideal.ravel(), actual.ravel())[0, 1])


def compute_sndr_db(
    ideal: np.ndarray, actual: np.ndarray, *, eps: float = 1e-24
) -> float:
    """Compute Signal-to-Noise-and-Distortion Ratio in dB."""
    signal_power = float(np.sum(ideal ** 2))
    error_power = float(np.sum((actual - ideal) ** 2))
    if error_power <= eps * signal_power:
        return float(np.inf)
    return float(10.0 * np.log10(signal_power / error_power))


def evaluate_noisy_mvm(
    inputs: np.ndarray,
    matrix: np.ndarray,
    write_offset: np.ndarray,
    read_offset: np.ndarray,
    *,
    g_max: float = G_MAX,
) -> tuple[float, float]:
    """Simulate write-only and write+read noisy MVM; return (correlation, SNDR_dB)."""
    ideal = inputs @ matrix
    scale = conductance_scale(matrix, g_max=g_max)
    target = scale * matrix
    actual_write = target + write_offset
    write_output = inputs @ actual_write / scale
    both_output = inputs @ (actual_write + read_offset) / scale
    return (
        pearson_correlation(ideal, write_output),
        compute_sndr_db(ideal, both_output),
    )
