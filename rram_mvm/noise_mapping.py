"""Convex mappings that trade matrix distortion for lower peak-scaled noise."""

import numpy as np
from scipy.optimize import minimize_scalar


def map_frobenius_clip(matrix: np.ndarray, nl: float) -> tuple[np.ndarray, float]:
    """Method 1A: exact solution of Frobenius error plus peak-noise penalty."""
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


def _projected_gradient_box(
    matrix: np.ndarray,
    sigma_x: np.ndarray,
    threshold: float,
    lambda_max: float,
    *,
    tolerance: float = 1e-7,
    max_iterations: int = 20000,
) -> np.ndarray:
    """Solve the fixed-threshold weighted projection using the stated PGD step."""
    mapped = np.clip(matrix, -threshold, threshold)
    for _ in range(max_iterations):
        updated = np.clip(
            mapped - sigma_x @ (mapped - matrix) / lambda_max,
            -threshold,
            threshold,
        )
        if np.max(np.abs(updated - mapped)) <= tolerance * max(1.0, threshold):
            return updated
        mapped = updated
    raise RuntimeError("Inner PGD did not converge")


def map_input_aware(
    matrix: np.ndarray,
    inputs: np.ndarray,
    nl: float,
) -> tuple[np.ndarray, float]:
    """Method 1B: nested scalar search and input-weighted box projection."""
    if nl < 0:
        raise ValueError("nl must be nonnegative")
    matrix = np.asarray(matrix, dtype=float)
    inputs = np.asarray(inputs, dtype=float)
    if inputs.ndim != 2 or inputs.shape[1] != matrix.shape[0]:
        raise ValueError("inputs must have shape (N, matrix rows)")
    peak = float(np.max(np.abs(matrix)))
    if nl == 0 or peak == 0:
        return matrix.copy(), peak

    sigma_x = inputs.T @ inputs / len(inputs)
    lambda_max = float(np.linalg.eigvalsh(sigma_x)[-1])
    if lambda_max <= 0:
        raise ValueError("inputs must have nonzero energy")
    penalty = matrix.shape[1] * nl**2 * float(np.trace(sigma_x))

    def project_and_score(threshold: float) -> tuple[float, np.ndarray]:
        mapped = _projected_gradient_box(
            matrix, sigma_x, threshold, lambda_max
        )
        error = mapped - matrix
        distortion = float(np.sum(error * (sigma_x @ error)))
        return distortion + penalty * threshold**2, mapped

    result = minimize_scalar(
        lambda threshold: project_and_score(threshold)[0],
        bounds=(0.0, peak), method="bounded",
        options={"xatol": 1e-6},
    )
    if not result.success:
        raise RuntimeError(f"Outer threshold search failed: {result.message}")
    threshold = float(result.x)
    _, mapped = project_and_score(threshold)
    return mapped, threshold
