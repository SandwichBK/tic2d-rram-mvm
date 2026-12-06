"""Core library for RRAM matrix-vector multiplication (MVM) noise analysis."""

from .config import (
    DEFAULT_INPUTS_PER_TRIAL,
    DEFAULT_SIZES,
    EXPERIMENTS_DIR,
    G_MAX,
    GAUSSIAN_MEAN,
    GAUSSIAN_STD,
    INPUT_SEED,
    MASTER_SEED,
    PROJECT_ROOT,
    READ_SD,
    READ_SEED,
    UNIFORM_HALF_WIDTH,
    WRITE_SD,
    WRITE_SEED,
)
from .io_utils import ensure_dir, write_csv
from .matrices import compute_matrix_metrics, compute_mrm, compute_rpr, generate_matrix, hadamard_matrix
from .simulation import compute_sndr_db, conductance_scale, evaluate_noisy_mvm, pearson_correlation

__all__ = [
    "DEFAULT_INPUTS_PER_TRIAL",
    "DEFAULT_SIZES",
    "EXPERIMENTS_DIR",
    "G_MAX",
    "GAUSSIAN_MEAN",
    "GAUSSIAN_STD",
    "INPUT_SEED",
    "MASTER_SEED",
    "PROJECT_ROOT",
    "READ_SD",
    "READ_SEED",
    "UNIFORM_HALF_WIDTH",
    "WRITE_SD",
    "WRITE_SEED",
    "compute_matrix_metrics",
    "compute_mrm",
    "compute_rpr",
    "compute_sndr_db",
    "conductance_scale",
    "ensure_dir",
    "evaluate_noisy_mvm",
    "generate_matrix",
    "hadamard_matrix",
    "pearson_correlation",
    "write_csv",
]
