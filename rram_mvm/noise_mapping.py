"""Peak Clipping mapping that trades matrix distortion for lower noise."""

import numpy as np


def map_peak_clipping(matrix: np.ndarray, nl: float) -> tuple[np.ndarray, float]:
    """Exact Peak Clipping solution for Frobenius error plus peak-noise penalty."""
    if nl < 0:
        raise ValueError("nl must be nonnegative")
    matrix = np.asarray(matrix, dtype=float)
    if nl == 0 or not np.any(matrix):
        return matrix.copy(), float(np.max(np.abs(matrix)))

    values = np.sort(np.abs(matrix).ravel())[::-1]
    count = values.size
    cumulative = np.cumsum(values)
    thresholds = cumulative / (np.arange(1, count + 1) + count * nl**2)
    next_values = np.r_[values[1:], 0.0]
    valid = (next_values <= thresholds + 1e-12) & (thresholds <= values + 1e-12)
    if not np.any(valid):
        raise RuntimeError("No valid clipping threshold found")
    threshold = float(thresholds[np.flatnonzero(valid)[0]])
    return np.clip(matrix, -threshold, threshold), threshold
