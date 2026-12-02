# Methods and source data

## Protocol freeze

The team froze the protocol on November 21, 2026, at 14:43:24 Pacific time. It specified 20 runs: Small CNN and CIFAR-adapted ResNet-18, each trained under two augmentation policies with seeds 0 through 4. The ten baseline runs make up the primary experiment. The other ten constitute the paired ColorJitter diagnostic. All 20 runs used the same 45,000 training and 5,000 validation images, stratified from the original CIFAR-10 training set with split seed 0. For each class, 4,500 images went to training and 500 to validation. Both architectures started from random weights. Learning-rate and checkpoint selection used validation accuracy. Momentum, weight decay, the 50-epoch training budget and the ColorJitter strengths were fixed without a validation-set search. The first evaluation of the two test sets began at 19:51 Pacific time on November 26 (03:51 UTC on November 27). The 20 selected checkpoints produced 40 prediction files in that export. The freeze specified the comparisons and measurements. It supplied no numerical threshold for declaring an explanation correct.

The run manifest preserves the freeze timestamp and the training source revision. The release is mapped to the subsequent results snapshot `0cff35003176c57b638fa06dde8391f9e3e1543d`. [Run manifest](../configs/experiment_manifest.json) · [Run configurations](../configs/formal/) · [Data hashes and split](../configs/data_contract.json)

## Learning-rate pilots

Six baseline pilots used seed 0 and 15 epochs. Each run reached its highest validation accuracy at epoch 15. The final learning rates were 0.020 for Small CNN and 0.025 for ResNet-18. Small CNN reached its maximum at the upper edge of its grid. The grid was fixed in advance.

| Model | Candidate learning rates | Best validation accuracy, in the same order |
|---|---|---|
| Small CNN | 0.005, 0.010, 0.020 | 66.06%, 66.42%, 69.08% |
| ResNet-18 | 0.0125, 0.025, 0.050 | 91.40%, 92.36%, 92.32% |

[Six pilot configurations](../configs/prefreeze/) · [Pilot validation accuracies and selection](../results/analysis/pilot_validation.csv)

## Paired augmentation

Within each architecture and seed, the two runs shared initial weights, training examples and order, crop and flip parameters, optimizer, step schedule, and checkpoint rule. Separate random streams controlled model initialization, shuffling, shared geometry, and color perturbations. Both policies used crops with four pixels of padding and horizontal flips with probability 0.5. The second policy added brightness, contrast, and saturation jitter of 0.2 and hue jitter of 0.05, before normalization. At evaluation, each channel used mean and standard deviation 0.5. [Augmentation implementation](../src/cifar_project/augmentation.py) · [Pair checks](../src/cifar_project/pair_check.py)

Formal training used 50 epochs, batches of 32, SGD with momentum 0.9 and weight decay 0.0005, and a linear learning-rate decay over 70,350 updates. The earliest epoch achieving the highest validation accuracy supplied the checkpoint. All models used FP32, with AMP and TF32 disabled. [Training code](../src/cifar_project/train.py) · [Model definitions](../src/cifar_project/models.py)

## Author model counts

Recht et al. released model predictions for the original CIFAR-10 test set and CIFAR-10.1. The team counted correct predictions for 30 models against the old test labels (10,000 images) and the v6 labels (2,000). The five-column CSV gives the model identifier, denominators, and numbers correct. Divide each correct count by its denominator to recover the unrounded accuracy used in the fit. The original and v6 test sets contain 1,000 and 200 images per class, respectively. The class order is airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. Scoring aligned predictions with labels by their order in the authors’ files. These 30 models are a separate reference population from the 20 project runs. [Thirty-model count table](../results/analysis/author_model_counts.csv) · [Authors' released predictions at the scored revision](https://github.com/modestyachts/CIFAR-10.1/tree/d9982abb0bfc4846b8d13a11e66b887d946205d0/model_predictions) · [ICML paper and supplement](https://proceedings.mlr.press/v97/recht19a.html)

## Residual registration

On November 25, before the team's test export, the team registered an exploratory comparison with the 30 reference models. The registration specified all 30 models, an unweighted ordinary least-squares fit with intercept on the probit scale, and a signed residual for each project run. It did not predict a sign or set a decision threshold. The coefficients were recorded that day, before opening the tests. With `probit(p)` denoting the standard normal quantile, the signed residual is `probit(v6 accuracy) − (a + b × probit(old accuracy))`, with `a = −0.3811420563302923` and `b = 0.9496302343455397`. The summaries are five-seed means and sample SDs, separately for four architecture–policy groups and for two within-seed policy contrasts. The unit is probit. [Registered calculation](../scripts/recht_residuals.py) · [Frozen residuals](../results/analysis/recht_residuals.txt)

## Run record

The 20 selected checkpoints formed ten within-seed policy pairs. All ten pair checks passed. Two attempts to start the test export stopped before either test set was evaluated, the first during a download and the second during a clock check. The third session exported all 40 prediction files in one pass, one per checkpoint and test set. [Run-level results](../results/analysis/report/runs.csv) · [Verified prediction-file hashes](../results/analysis/formal_saved_prediction_analysis.json)

## Statistical summaries

Gap is CIFAR-10 test accuracy minus v6 accuracy. The paired policy contrasts subtract baseline from ColorJitter at the same architecture and seed. Five-seed sample SDs use the divisor four. Finite-image intervals resample images within each class, separately for the two test sets. Every model shares a given image draw within a test set. Percentiles from 1,000 draws (seed 20261020) give 95% intervals conditional on the saved checkpoints. For the sample-size comparison, each of 1,000 draws samples 200 old-test images per class without replacement and holds v6 fixed (seed 20261021). The middle 95% of those matched draws describes variation across draws. [Statistics protocol](../configs/statistics_protocol.json) · [Analysis code](../evaluation/analysis.py) · [Frozen numerical tables](../results/analysis/report/tables.md)

## Figures

The original figure files and numerical inputs are in the frozen results directory. The report versions below use the same runs, group means, sample SDs, author-model points, and fit, with revised panel and legend layout. [Original figures and run tables](../results/analysis/report/)

![Old and new test accuracy with the 30-model fit and a ResNet-18 detail panel](figures/fig_old_vs_new.png)

[Vector figure](figures/fig_old_vs_new.pdf)

![Old-minus-new accuracy gap and paired ColorJitter effect, with seed-to-seed standard deviations](figures/fig_gap.png)

[Vector figure](figures/fig_gap.pdf)

