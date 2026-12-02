Table 1. Accuracy on CIFAR-10 test (old, 10,000 images) and CIFAR-10.1 v6 (new, 2,000 images) in %, and the gap old minus new in percentage points. Mean ± sample SD over 5 training seeds (seed-to-seed variation only). Gap interval: 95% finite-image interval of the 5-seed mean gap (class-stratified bootstrap over test images, conditional on the saved checkpoints; it does not include seed variation). Interval endpoints carry Monte Carlo error of up to about 0.3 percentage points (1,000 resamples).

| Model | Training | Old acc. | New acc. | Gap | Gap finite-image interval |
|---|---|---|---|---|---|
| Small CNN | baseline | 73.57 ± 0.67 | 59.76 ± 1.33 | 13.81 ± 0.92 | [12.07, 15.71] |
| Small CNN | ColorJitter | 73.97 ± 0.47 | 61.11 ± 1.18 | 12.86 ± 0.96 | [11.05, 14.57] |
| ResNet-18 | baseline | 94.28 ± 0.14 | 86.95 ± 0.33 | 7.33 ± 0.42 | [6.14, 8.60] |
| ResNet-18 | ColorJitter | 94.38 ± 0.17 | 87.41 ± 0.46 | 6.97 ± 0.47 | [5.77, 8.22] |

Table 2. Paired difference ColorJitter minus baseline within the same model and seed (5 pairs per model), in percentage points. Mean ± sample SD over the 5 pairs. ΔGap = ΔOld − ΔNew = gap(ColorJitter) − gap(baseline). ΔGap interval: 95% finite-image interval of the mean ΔGap, conditional on the saved checkpoints. Interval endpoints carry Monte Carlo error of up to about 0.3 percentage points (1,000 resamples).

| Model | ΔOld | ΔNew | ΔGap | ΔGap finite-image interval |
|---|---|---|---|---|
| Small CNN | 0.40 ± 0.51 | 1.35 ± 1.81 | −0.95 ± 1.36 | [−1.90, 0.08] |
| ResNet-18 | 0.10 ± 0.10 | 0.46 ± 0.67 | −0.36 ± 0.68 | [−0.98, 0.29] |

Table 3. Exploratory analysis, registered before the test sets were unsealed: signed residual r = probit(new) − (a + b · probit(old)) from the least-squares line on the probit scale fitted to the 30 models whose predictions Recht et al. released (a = −0.381, b = 0.950, coefficients at full precision in the repository). r > 0 means the CIFAR-10.1 accuracy lies above the fitted line at that CIFAR-10 accuracy. Mean ± sample SD over 5 seeds (rows 1 to 4) or over 5 pairs ColorJitter − baseline (rows 5 and 6). The Small CNN runs lie below the accuracy range of the 30 models (old accuracy 81.98% and above), so their residuals are measured against the extrapolated part of the line.

| Model | Training | Residual (probit units) |
|---|---|---|
| Small CNN | baseline | 0.030 ± 0.023 |
| Small CNN | ColorJitter | 0.053 ± 0.025 |
| ResNet-18 | baseline | 0.006 ± 0.024 |
| ResNet-18 | ColorJitter | 0.020 ± 0.025 |
| Small CNN | ColorJitter minus baseline | 0.023 ± 0.034 |
| ResNet-18 | ColorJitter minus baseline | 0.014 ± 0.034 |
