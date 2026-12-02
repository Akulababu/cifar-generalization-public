# Figure captions

fig_old_vs_new: (a) CIFAR-10.1 v6 accuracy against CIFAR-10 test accuracy for our 20 runs (Small CNN and ResNet-18,
baseline and ColorJitter, 5 seeds each) and for the 30 models whose predictions Recht et al. released (gray;
accuracies recomputed from those predictions). Solid line: least-squares fit on the probit scale to those 30 models,
mapped back to accuracy; dotted where it extrapolates outside their CIFAR-10 accuracy range. Dashed line: y = x.
(b) enlarges the region marked by the box in (a), where the ResNet-18 runs lie.

fig_gap: (a) Gap, CIFAR-10 test minus CIFAR-10.1 v6 accuracy in percentage points, for each run (small markers) and
the 5-seed mean with sample SD (large marker and bar). (b) Paired ΔGap, ColorJitter minus baseline within the same
model and seed, for each seed and the mean with sample SD. The bars show seed-to-seed variation only; the
finite-image intervals are in Tables 1 and 2.
