# CIFAR-10 test-set generalization

[**Read the final project report (PDF)**](report.pdf)

This is the public code and results companion to a CSCI 567 study of CIFAR-10 and CIFAR-10.1 v6. Twenty runs cover two models, two training policies, and five seeds. The grading snapshot maps to the team's frozen results revision `0cff35003176c57b638fa06dde8391f9e3e1543d`. The experiment manifest records the earlier protocol freeze.

[Methods and dated protocol](docs/methods.md) · [Reported tables](results/analysis/report/tables.md) · [Run-level results](results/analysis/report/runs.csv) · [Training configurations](configs/formal/) · [30-model reference counts](results/analysis/author_model_counts.csv)

## Rebuild the reported tables and figures

Run the following commands from the repository root with Python 3.10 or later. Generating the figures requires Matplotlib. Version 3.10.6 was used for the published renderings. Each rendering command expects a new output directory.

```sh
python -m pip install matplotlib==3.10.6
python -I scripts/recht_residuals.py results/analysis/formal_saved_prediction_analysis.json
python scripts/formal_figures.py --analysis results/analysis/formal_saved_prediction_analysis.json --residuals results/analysis/recht_residuals.txt --authors results/analysis/author_model_counts.csv --out reproduced
python scripts/report_figures.py --out reproduced-report-figures
```

The residual script recomputes all 20 signed residuals and six summaries. Its first output line records the Python build. The first rendering command refits the 30-model probit line, checks the group and paired summaries, and rebuilds the CSVs, tables, and original figures. Compare its output with [the frozen files](results/analysis/report/). The second command produces the two report-layout figures in [PDF and PNG](docs/figures/).

## Run the tests

```sh
python -m unittest discover -s tests
```

The statistical tests use Python's standard library and synthetic data. Installing the training dependencies also enables the model, checkpoint, and augmentation fixtures. The full analysis from the original individual predictions required 40 saved prediction files and their label and checkpoint index. This release includes the aggregate JSON with the corresponding hashes. The public workflow above starts from those aggregate results.

## Repeat training with the official datasets

Install a CUDA-enabled build compatible with the pinned PyTorch and torchvision versions. Install the project in editable mode from the repository root. The configurations select CUDA. The original runs used an NVIDIA A100. ResNet-18 starts with random weights and uses a three-by-three CIFAR input convolution with no initial max pool.

```sh
python -m pip install -r requirements.txt
```

Download the CIFAR-10 Python archive from the dataset maintainer and extract the five train batches to `data/raw/cifar-10-batches-py/`. The data loader verifies the official batches and uses a fixed stratified split. Put the official `test_batch` in the same directory and the two CIFAR-10.1 v6 NumPy files in `data/raw/cifar10.1/` for evaluation after training. Image files and model weights are obtained or generated locally. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [CIFAR-10.1 v6 files](https://github.com/modestyachts/CIFAR-10.1/tree/d9982abb0bfc4846b8d13a11e66b887d946205d0/datasets) · [Expected SHA-256 values](configs/data_contract.json)

```sh
python -m cifar_project.data prepare --data-root data/raw
python -m cifar_project.train --run-id cf-cnn-base-s0 --attempt 1
```

Run the training command once for each of the 20 run IDs in [the manifest](configs/experiment_manifest.csv), using the same attempt number. Each attempt records validation accuracy and the selected checkpoint under `artifacts/formal/<run-id>/attempt-1/`. After all 20 checkpoints exist, run the following command to evaluate the two test sets and compute seed summaries, bootstrap intervals, and matched-sample statistics.

```sh
python -m scripts.evaluate_public --data-root data/raw --output reproduced-local-analysis.json
```

The public training entry checks the released source and configurations against a SHA-256 manifest. The original project checked its private Git history. Both entry points use the same training, augmentation, checkpoint selection, and validation routines. The public evaluation command uses the original dataset decoding, prediction, and statistical routines with locally retrained checkpoints. The frozen results, class order, public reference counts, and source links are documented in the methods. [Integrity manifest](docs/training_integrity.json) · [Methods](docs/methods.md) · [Third-party notice](THIRD_PARTY_NOTICES.txt)

