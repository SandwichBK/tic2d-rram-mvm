"""Shared physical parameters, seeds, and output paths for RRAM MVM experiments."""

from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# RRAM differential conductance and noise defaults (units: uS)
G_MAX = 50.0
WRITE_SD = 1.58
READ_SD = 1.73

# Weight distribution defaults
GAUSSIAN_MEAN = 0.0
GAUSSIAN_STD = 0.5
UNIFORM_HALF_WIDTH = float(np.sqrt(3.0) * GAUSSIAN_STD)

# Common experiment defaults
DEFAULT_SIZES = (2, 4, 8, 16, 32)
DEFAULT_INPUTS_PER_TRIAL = 100

# Reproducible RNG seeds
MASTER_SEED = 42
INPUT_SEED = 43
WRITE_SEED = 20261204
READ_SEED = 20261205
