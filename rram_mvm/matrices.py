"""Matrix family generators and structural metrics (MRM, RPR)."""

import numpy as np

from .config import GAUSSIAN_MEAN, GAUSSIAN_STD, UNIFORM_HALF_WIDTH


def hadamard_matrix(size: int) -> np.ndarray:
    """Construct the unnormalized Sylvester Hadamard matrix (entries +1 or -1)."""
    if size < 1 or size & (size - 1):
        raise ValueError("Hadamard size must be a power of two")
    matrix = np.ones((1, 1), dtype=float)
    while matrix.shape[0] < size:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix


def generate_matrix(
    family: str,
    size: int,
    rng: np.random.Generator | None = None,
    *,
    mean: float = GAUSSIAN_MEAN,
    std: float = GAUSSIAN_STD,
    uniform_half_width: float = UNIFORM_HALF_WIDTH,
) -> np.ndarray:
    """Generate an N x N matrix from a supported family."""
    key = family.strip().lower()
    if key == "hadamard":
        return hadamard_matrix(size)
    if rng is None:
        raise ValueError(f"rng is required for stochastic matrix family: {family}")
    if key == "gaussian":
        return rng.normal(mean, std, (size, size))
    if key == "bernoulli":
        return rng.choice([-1.0, 1.0], size=(size, size))
    if key == "uniform":
        return rng.uniform(-uniform_half_width, uniform_half_width, (size, size))
    raise ValueError(f"Unknown matrix family: {family}")


def compute_mrm(matrix: np.ndarray, *, zero_tol: float = 1e-12) -> float:
    """Compute Matrix Robustness Metric: smallest singular value / max(|W|)."""
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    smallest = singular_values[-1]
    if zero_tol > 0 and smallest <= zero_tol * singular_values[0]:
        smallest = 0.0
    return float(smallest / np.max(np.abs(matrix)))


def compute_rpr(matrix: np.ndarray) -> float:
    """Compute RMS-to-Peak Ratio: RMS(W) / max(|W|)."""
    return float(np.sqrt(np.mean(matrix ** 2)) / np.max(np.abs(matrix)))


def compute_matrix_metrics(
    matrix: np.ndarray, *, zero_tol: float = 1e-12
) -> tuple[float, float]:
    """Compute both (MRM, RPR) for a matrix."""
    return compute_mrm(matrix, zero_tol=zero_tol), compute_rpr(matrix)
