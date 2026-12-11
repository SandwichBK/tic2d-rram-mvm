# Olivetti: from-scratch hardware-aware training

```bash
python experiments/checkerboard_inpainting_hat/run.py
python experiments/checkerboard_inpainting_hat/run.py --retrain
python experiments/checkerboard_inpainting_hat/verify.py
```

No unaware checkpoint is loaded or fine-tuned. The original experiment remains
unchanged. This directory compares four combinations: Unaware, Unaware + Peak
Clipping, HAT, and HAT + Peak Clipping. Peak Clipping is post-training only.

## Fixed experimental design

- Olivetti 400 images, area-downsampled to 32×32 before 50% checkerboard masking.
- Reuse the original identity-disjoint split: 28 train / 6 validation / 6 test
  people, 280 / 60 / 60 photos. Source and cache are documented in the original
  `checkerboard_inpainting/README.md`; no additional download is needed if cached.
- Model: A (P*I) B, with two trainable 32×32 matrices. Known pixels are restored
  exactly; losses and metrics use only the 512 missing pixels.
- Three paired seeds: 101, 202, 303. Each starts from the same local interpolation
  template plus iid N(0,0.005²) initialization jitter. Within each seed, unaware
  and HAT get exactly identical initial weights and minibatch indices.
- Both paths: NumPy Adam, beta=(0.9,0.999), epsilon=1e-8, 3,000 updates, batch 32,
  cosine learning rate 0.003 to 0.0001; weight penalty 0.001*mean(weights²).
  This fixed penalty is reused from the earlier validation choice; no test tuning.
  Update and data budgets match; HAT uses more compute per update for noise draws.
- Unaware optimizes clean MSE. HAT optimizes Monte Carlo noisy MSE, using four
  standard-normal matrix perturbations (two independent draws and their negatives)
  per update. New draws are used every update. Antithetic sampling reduces
  variance without changing the marginal expected objective.

## Hardware model and differentiation

For each layer W, W_hw = W + NL*max(abs(W))*epsilon, epsilon entries iid N(0,1),
NL=hypot(1.58,1.73)/50=0.0468585. Layers are independent; each matrix perturbation
is shared across all images/vectors in that hardware realization. This matches
the previous experiment's matrix-perturbation model, not per-vector read noise.
The noisy first-layer result enters the second noisy layer. No intermediate
clipping, quantization, saturation, or ADC model is added.

The gradient includes both the ordinary matrix gradient and the derivative of
max(abs(W)). At tied maxima a uniform subgradient is used. `verify.py` checks this
against finite differences and checks exact equivalence to clean training at NL=0.

Validation is evaluated at step 1 and every 100 updates. Unaware selects minimum
clean validation MSE; HAT selects minimum noisy validation MSE over 32 fixed
independent validation hardware draws (seed 80808). Training noise, validation
noise and test noise have separate streams. Selection uses no test data.
All runs finish their full budget; most selected checkpoints are at step 3000,
so the results are budget-limited rather than a proof of fully converged optima.
After selection, reciprocal scaling balances layer Frobenius norms, preserving
both A Z B and the modeled noisy-output distribution.

## Evaluation and uncertainty

All four methods and all three training seeds share 200 paired test hardware
realizations. Test seed 20261211 also matches the earlier experiment, with
separate write/read Gaussian draws combined and scaled by each mapped peak.
Each layer's Peak Clipping threshold is calculated analytically at actual NL;
there is no threshold search or end-to-end retuning after clipping.

Metrics are per-photo/per-realization MSE, PSNR (range 1), SNDR (reference signal
power / error power), and Pearson correlation on missing pixels, without output
clamping. Means average metrics, rather than converting pooled MSE into dB.
The 95% percentile intervals use 3,000 crossed paired bootstrap draws over
training seeds, hardware realizations and subjects. Photos within a person stay
together. These intervals are exploratory: only 3 training seeds and 6 test
subjects, one split, and one hardware NL are represented.

The main figure shows the first photos of the first three test subjects in sorted
ID order, the first training seed, and hardware realization 1. No example is
selected by improvement. Images use shared [0,1] display limits; display saturation
does not affect metrics. Error maps use a common linear color scale. Gray lines
in metric panels are training-seed means; dots/whiskers show grand mean and CI.
Diagnostic validation curves have different objectives and must not be compared
as if they were the same quality metric.

## Results at this budget

| Method | PSNR (dB) | SNDR (dB) | Correlation |
|---|---:|---:|---:|
| Unaware | 13.6204 | 7.9360 | 0.5472 |
| Unaware + Peak Clipping | 16.0840 | 10.3996 | 0.6541 |
| HAT | 22.3377 | 16.6533 | 0.8503 |
| HAT + Peak Clipping | 22.0496 | 16.3651 | 0.8508 |

HAT versus unaware: +8.7173 dB PSNR, 95% CI [8.1855,9.1374]. Clipping on unaware:
+2.4636 dB [2.3684,2.5560]. Clipping on HAT: -0.2881 dB [-0.4029,-0.1741].
The tiny correlation increase after clipping on HAT does not imply lower MSE;
Pearson correlation is insensitive to overall gain/offset changes.

HAT actively reduces peaks (seed 101: layers A/B about 0.450/0.441 versus
unaware 1.149/1.585). Post-training clipping adds distortion and does not improve
PSNR on the HAT model here; the single-layer Frobenius surrogate is not an
end-to-end reconstruction objective. Noiseless original-mapping PSNR averages
30.4395 dB for unaware versus 26.7089 dB for HAT, documenting a clean/noisy
performance trade-off, not a uniform quality improvement.

The new unaware baseline is retrained with the matched Adam protocol. Its
13.62 dB differs slightly from the old L-BFGS baseline's 13.81 dB; the old results
are retained, but are not mixed into this controlled four-way comparison.

## Files

- `figures/hat_comparison.png` / `.pdf`: main figure.
- `figures/hat_error_maps.png` / `.pdf`: matched absolute-error maps.
- `figures/hat_diagnostics.png` / `.pdf`: weight ranks and training curves.
- `data/models.npz`: initial weights, selected models, validation histories.
- `data/results.npz`: all metrics (seed,trial,method,image,metric), mapped weights,
  test images, subject/image IDs and example predictions.
- `data/per_image.csv`: per-image metrics averaged over hardware trials.
- `data/summary.json`: aggregate results, confidence intervals, layer metrics.
- `data/training.json`, `data/split.json`: exact protocol and split.

Existing NumPy/SciPy/scikit-learn dependencies suffice; PyTorch is not required.
