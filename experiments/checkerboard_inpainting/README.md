# Olivetti checkerboard inpainting

Run from the repository root:

```bash
python experiments/checkerboard_inpainting/run.py
python experiments/checkerboard_inpainting/run.py --retrain
python experiments/checkerboard_inpainting/verify.py
```

The first run downloads Olivetti through scikit-learn into `data/cache/` (ignored
by Git). Source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html
The 400 64×64 grayscale images are reduced to 32×32 by 2×2 area averaging **before**
masking. Pixel values retain their original [0,1] scale. No test-image normalization
or augmentation is used. A seeded subject-level split allocates 28/6/6 subjects
(280/60/60 images) to training/validation/test; `data/split.json` records IDs.

## Model and training

With observed-pixel mask P, Z=P*I and prediction A Z B, both trainable matrices
are 32×32. The final image restores known pixels exactly. Training minimizes
missing-pixel MSE plus lambda times the mean squared entries of A and B.
Three predefined lambda values (0.001, 0.01, 0.1) are selected on noiseless
validation MSE. All candidates start from the same local interpolation matrices;
L-BFGS-B uses exact gradients. `training.json` records convergence and selection.
Reciprocal rescaling equalizes the two Frobenius norms without changing A Z B.
The first product can be implemented as Z.T @ A.T, then transposed, so both
products fit row-vector MVM hardware. No large flattened image operator is used.

## Two compared methods

1. Unoptimized: the learned A and B.
2. Peak Clipping: each layer independently uses `map_peak_clipping` and the actual
   NL = hypot(WRITE_SD, READ_SD)/G_MAX, with no threshold sweep or test tuning.

Both layers have independent iid matrix-entry noise. Write and read perturbations
are independently Gaussian and added using the existing project parameters. Each
perturbation is multiplied by that mapped layer's max absolute weight / G_MAX.
The exact same underlying perturbations are used for both methods. Within each
of 200 hardware realizations, layer errors are shared across all images and MVM
vectors (the repository's matrix-perturbation model, not fresh per-vector read
noise). The noisy first-layer output propagates into the second noisy layer.
No ADC effects, saturation, or intermediate activation clipping are simulated.
Layerwise analytical thresholds optimize the single-layer Frobenius surrogate,
not the end-to-end image reconstruction objective.

## Evaluation and figure

MSE, PSNR (data range 1), SNDR (true signal power / error power), and Pearson
correlation are computed only over the 512 missing pixels. Predictions are not
clamped before evaluation. Grayscale display uses common limits [0,1], so values
outside that interval saturate visually only. Error maps share one linear scale.
Reported means average per-image/per-realization metrics, not pooled MSE in dB.

The illustration uses the first image of the first three test subjects in sorted
ID order, hardware realization 1; examples are never selected by improvement.
The figure contains only the two compared reconstructions, plus reference/input
context. Its lower panels show weight magnitudes and analytical thresholds,
subject-level PSNR pairs, and per-image PSNR gains averaged over hardware trials.
Confidence intervals use 5,000 paired bootstrap draws resampling the six subjects
and the 200 shared hardware realizations independently (crossed bootstrap).
Ten photos per person remain together; noise repeats are not counted as new people.
Intervals are conditional on this trained model and split, and only six test
identities limit population generalization.

## Reproduced results

At NL=0.0468585, the selected regularization is 0.001. A clips 22/1024 entries
(peak 1.1387 → 0.9584); B clips 8/1024 (1.5508 → 1.0808).
Mean PSNR: 13.8094 → 16.1615 dB; paired gain 2.3521 dB, 95% CI [2.2537,2.4437].
Mean MSE: 0.0437773 → 0.0252862 (42.24% reduction).
Mean SNDR: 8.1250 → 10.4770 dB; mean correlation: 0.5557 → 0.6585.
All 60 test images improve after averaging over the 200 realizations; this is
not a claim that every individual noise realization improves.
Noiseless original-model PSNR is 30.3864 dB (diagnostic only, not a third plotted
method). Hardware noise remains substantial after clipping; this experiment
demonstrates mitigation, not recovery of noiseless quality.

Outputs: `figures/olivetti_peak_clipping.png` and `.pdf`, `data/trials.csv`,
`summary.json`, `model.npz`, `results.npz`, `training.json`, and `split.json`.
`results.npz` includes all metric arrays, test images, example predictions and weights.
