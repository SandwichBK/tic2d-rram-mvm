"""Unified CLI entry point to run all or selected RRAM MVM experiments."""

import argparse
from collections.abc import Callable

from experiments import (
    matrix_scale,
    metric_correlations,
    noise_mapping,
    noise_sweep,
    predict_sndr,
    svd_truncation,
)


EXPERIMENTS: dict[str, tuple[str, Callable]] = {
    "noise_sweep": (
        "Write-noise SD sweep for 32x32 Gaussian & Bernoulli matrices",
        noise_sweep.run,
    ),
    "matrix_scale": (
        "Scaling comparison (N=2..32) across Gaussian, Bernoulli, Hadamard",
        matrix_scale.run,
    ),
    "predict_sndr": (
        "Held-out CV comparison of MRM vs RPR predicting SNDR",
        predict_sndr.run,
    ),
    "svd_truncation": (
        "Small-singular-value truncation on a 32x32 Gaussian matrix",
        svd_truncation.run,
    ),
    "noise_mapping": (
        "Frobenius and input-aware noise-resistant mapping on a 32x32 Gaussian matrix",
        noise_mapping.run,
    ),
    "metric_correlations": (
        "Trial-level MRM/RPR vs SNDR correlations and stratified trial bootstrap",
        metric_correlations.run,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(EXPERIMENTS.keys()),
        help="Run only the specified experiments (defaults to all).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available experiments and exit.",
    )
    args = parser.parse_args()

    if args.list:
        for name, (desc, _) in EXPERIMENTS.items():
            print(f"  {name:22s} - {desc}")
        return

    selected = args.only or list(EXPERIMENTS.keys())
    cached_scale_trials = None

    for name in selected:
        desc, runner = EXPERIMENTS[name]
        print(f"=== Running {name}: {desc} ===")
        if name == "matrix_scale":
            result = runner()
            cached_scale_trials = result["trial_rows"]
        elif name == "predict_sndr":
            runner(trial_rows=cached_scale_trials)
        else:
            runner()

    print("\nAll selected experiments completed. Outputs saved under each experiments/<name>/ directory.")


if __name__ == "__main__":
    main()
