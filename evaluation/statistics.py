"""Independent prediction validation and hand-checkable CIFAR statistics.

This module uses only the Python standard library. It never loads images,
checkpoints, or training code. Formal inputs must contain complete CIFAR-10
test and CIFAR-10.1 v6 prediction groups; ``fixture`` mode is deliberately
small and exists only to verify formulas and signs by hand.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import re


DATASET_COUNTS = {"cifar10_test": 10_000, "cifar10_1_v6": 2_000}
COLUMNS = ["run_id", "sample_id", "dataset", "true_label", "pred_label"] + [f"p{i}" for i in range(10)]
RUN_RE = re.compile(r"^cf-(cnn|r18)-(base|jitter)-s([0-4])$")
PROBABILITY_TOLERANCE = 1e-5


class EvaluationError(ValueError):
    """An input cannot be used for the registered evaluation."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvaluationError(message)


def read_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            _require(reader.fieldnames == COLUMNS, f"{path}: prediction header mismatch")
            rows.extend(reader)
    return rows


def validate_group(rows, run_id, dataset, *, expected_count, require_balanced):
    """Validate one run/dataset group and return typed, ID-sorted rows."""
    _require(RUN_RE.fullmatch(run_id) is not None, f"invalid run_id: {run_id}")
    _require(dataset in DATASET_COUNTS, f"invalid dataset: {dataset}")
    typed = []
    seen = set()
    class_counts = [0] * 10
    for row_number, row in enumerate(rows, start=2):
        _require(list(row) == COLUMNS and None not in row.values(), f"row {row_number}: schema mismatch")
        _require(row["run_id"] == run_id and row["dataset"] == dataset, "run/dataset group mismatch")
        sample_id = row["sample_id"]
        prefix = dataset + ":"
        _require(sample_id.startswith(prefix), f"row {row_number}: sample_id prefix mismatch")
        suffix = sample_id[len(prefix):]
        _require(suffix.isdigit() and str(int(suffix)) == suffix, f"row {row_number}: non-canonical sample_id")
        _require(sample_id not in seen, f"row {row_number}: duplicate sample_id")
        seen.add(sample_id)
        try:
            truth = int(row["true_label"])
            prediction = int(row["pred_label"])
            probabilities = [float(row[f"p{i}"]) for i in range(10)]
        except (TypeError, ValueError) as exc:
            raise EvaluationError(f"row {row_number}: non-numeric label/probability") from exc
        _require(0 <= truth < 10 and 0 <= prediction < 10, f"row {row_number}: label outside 0..9")
        _require(all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities),
                 f"row {row_number}: probability non-finite or outside 0..1")
        _require(abs(sum(probabilities) - 1) <= PROBABILITY_TOLERANCE,
                 f"row {row_number}: probabilities do not sum to 1")
        _require(prediction == max(range(10), key=probabilities.__getitem__),
                 f"row {row_number}: pred_label/argmax mismatch")
        class_counts[truth] += 1
        typed.append({"run_id": run_id, "dataset": dataset, "sample_id": sample_id,
                      "index": int(suffix), "true_label": truth, "pred_label": prediction})
    if expected_count is not None:
        _require(len(typed) == expected_count, f"{run_id}/{dataset}: expected {expected_count} rows")
        _require({item["index"] for item in typed} == set(range(expected_count)),
                 f"{run_id}/{dataset}: IDs must cover 0..{expected_count - 1}")
    if require_balanced:
        _require(expected_count is not None and class_counts == [expected_count // 10] * 10,
                 f"{run_id}/{dataset}: class counts are not balanced")
    return sorted(typed, key=lambda item: item["index"])


def summarize(rows, *, formal):
    grouped = defaultdict(list)
    for row in rows:
        _require(isinstance(row, dict), "prediction row must be an object")
        _require("run_id" in row and "dataset" in row, "prediction row lacks run_id/dataset")
        grouped[(row["run_id"], row["dataset"])].append(row)
    _require(grouped, "no prediction rows")

    run_metrics = defaultdict(dict)
    group_rows = defaultdict(dict)
    dataset_labels = {}
    for (run_id, dataset), group in sorted(grouped.items()):
        _require(dataset in DATASET_COUNTS, f"invalid dataset: {dataset}")
        expected = DATASET_COUNTS[dataset] if formal else len(group)
        validated = validate_group(group, run_id, dataset, expected_count=expected,
                                   require_balanced=formal)
        labels = {item["sample_id"]: item["true_label"] for item in validated}
        if dataset in dataset_labels:
            _require(labels == dataset_labels[dataset],
                     f"{run_id}/{dataset}: sample IDs or true labels differ across runs")
        else:
            dataset_labels[dataset] = labels
        correct = sum(item["true_label"] == item["pred_label"] for item in validated)
        run_metrics[run_id][dataset] = correct / len(validated)
        group_rows[run_id][dataset] = len(validated)

    completed = {}
    for run_id, metrics in sorted(run_metrics.items()):
        _require(set(metrics) == set(DATASET_COUNTS), f"{run_id}: old/new prediction group missing")
        old, new = metrics["cifar10_test"], metrics["cifar10_1_v6"]
        completed[run_id] = {"old_accuracy": old, "new_accuracy": new, "gap_old_minus_new": old - new}

    deltas = {}
    conditions = defaultdict(dict)
    for run_id in completed:
        match = RUN_RE.fullmatch(run_id)
        assert match is not None
        model, policy, seed = match.group(1), match.group(2), int(match.group(3))
        conditions[(model, seed)][policy] = run_id
    for (model, seed), policies in sorted(conditions.items()):
        _require(set(policies) == {"base", "jitter"}, f"{model}/seed{seed}: policy pair missing")
        base, jitter = completed[policies["base"]], completed[policies["jitter"]]
        delta_old = jitter["old_accuracy"] - base["old_accuracy"]
        delta_new = jitter["new_accuracy"] - base["new_accuracy"]
        delta_gap = jitter["gap_old_minus_new"] - base["gap_old_minus_new"]
        _require(math.isclose(delta_gap, delta_old - delta_new, rel_tol=0, abs_tol=1e-12),
                 "delta gap sign/formula mismatch")
        deltas[f"{model}-s{seed}"] = {
            "delta_old_jitter_minus_baseline": delta_old,
            "delta_new_jitter_minus_baseline": delta_new,
            "delta_gap": delta_gap,
        }
    if formal:
        expected_runs = {f"cf-{model}-{policy}-s{seed}" for model in ("cnn", "r18")
                         for policy in ("base", "jitter") for seed in range(5)}
        _require(set(completed) == expected_runs, "formal analysis requires all 20 registered runs")
    return {"mode": "formal" if formal else "fixture", "groups": dict(group_rows),
            "runs": completed, "paired_deltas": deltas,
            "notes": {"gap": "old_accuracy - new_accuracy",
                      "delta": "jitter - baseline within the same model, seed, and dataset",
                      "delta_gap": "delta_old - delta_new",
                      "image_pairing": "old and new datasets are not paired image-by-image"}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--mode", choices=("fixture", "formal"), default="formal")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = summarize(read_rows(args.predictions), formal=args.mode == "formal")
    except (EvaluationError, OSError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
