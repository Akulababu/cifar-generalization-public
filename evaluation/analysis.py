"""Independent descriptive uncertainty tools; no images or training imports.

Run as ``python -B -m evaluation.analysis``. Fixture output is synthetic only.
Formal reporting requires reviewed freeze records and a complete artifact index.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev

from evaluation.statistics import (DATASET_COUNTS, EvaluationError, RUN_RE,
                                   _require, read_rows, summarize, validate_group)

EXPECTED_RUNS = {f"cf-{model}-{policy}-s{seed}" for model in ("cnn", "r18")
                 for policy in ("base", "jitter") for seed in range(5)}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantile(values, probability):
    values = sorted(values)
    _require(bool(values), "empty resampling distribution")
    position = probability * (len(values) - 1)
    lo = math.floor(position)
    return values[lo] + (values[math.ceil(position)] - values[lo]) * (position - lo)


def distribution(values):
    return {"n": len(values), "mean": mean(values),
            "sample_sd": stdev(values) if len(values) > 1 else None}


def interval(values):
    return [quantile(values, 0.025), quantile(values, 0.975)]


def check_complete(run_ids):
    actual = set(run_ids)
    _require(actual == EXPECTED_RUNS,
             f"expected all 20 runs; missing={sorted(EXPECTED_RUNS - actual)}, "
             f"unexpected={sorted(actual - EXPECTED_RUNS)}")


def seed_summaries(summary):
    conditions, pairs = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for run_id, metrics in sorted(summary["runs"].items()):
        model, policy, _ = RUN_RE.fullmatch(run_id).groups()
        for name, value in metrics.items():
            conditions[f"{model}-{policy}"][name].append(value)
    for pair, metrics in sorted(summary["paired_deltas"].items()):
        model = pair.split("-s")[0]
        for name, value in metrics.items():
            pairs[model][name].append(value)
    return {"conditions": {key: {k: distribution(v) for k, v in metrics.items()}
                            for key, metrics in conditions.items()},
            "policy_pairs": {key: {k: distribution(v) for k, v in metrics.items()}
                             for key, metrics in pairs.items()},
            "interpretation": "sample SD across training seeds; not a finite-image interval"}


def resample(rows, *, formal, repetitions=1000, seed=20261020, per_class=200):
    _require(type(repetitions) is int and repetitions >= 2, "at least two repetitions required")
    _require(type(per_class) is int and per_class > 0, "per_class must be positive")
    summary = summarize(rows, formal=formal)
    if formal:
        check_complete(summary["runs"])
        _require(repetitions == 1000 and per_class == 200, "formal matching design is 1000 x 200/class")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["run_id"], row["dataset"])].append(row)
    typed = {key: validate_group(value, *key, expected_count=(DATASET_COUNTS[key[1]]
             if formal else len(value)), require_balanced=formal) for key, value in groups.items()}
    runs = sorted(summary["runs"])
    class_indices = {}
    correct = {}
    for dataset in DATASET_COUNTS:
        reference = typed[(runs[0], dataset)]
        strata = [[i for i, item in enumerate(reference) if item["true_label"] == label]
                  for label in range(10)]
        _require(all(strata), "resampling requires all ten classes")
        class_indices[dataset] = strata
        for run in runs:
            correct[(run, dataset)] = [int(item["pred_label"] == item["true_label"])
                                       for item in typed[(run, dataset)]]
    _require(all(len(indices) >= per_class for indices in class_indices["cifar10_test"]),
             "old dataset has too few samples per class for matching")
    bootstrap_rng, matching_rng = random.Random(seed), random.Random(seed + 1)
    boot, matched, matched_deltas = defaultdict(list), defaultdict(list), defaultdict(list)
    model_pairs = sorted(summary["paired_deltas"])
    for _ in range(repetitions):
        accuracies = {}
        for dataset, strata in class_indices.items():
            # Reuse each image draw for every seed, model and policy in this dataset.
            # Old/new draws are independent; no cross-dataset image correspondence.
            weights = [0] * len(typed[(runs[0], dataset)])
            for indices in strata:
                for i in bootstrap_rng.choices(indices, k=len(indices)):
                    weights[i] += 1
            for run in runs:
                values = correct[(run, dataset)]
                accuracy = sum(w * value for w, value in zip(weights, values)) / sum(weights)
                accuracies[(run, dataset)] = accuracy
                boot[(run, dataset)].append(accuracy)
        chosen = [i for indices in class_indices["cifar10_test"]
                  for i in matching_rng.sample(indices, per_class)]
        matched_old = {run: mean(correct[(run, "cifar10_test")][i] for i in chosen) for run in runs}
        for run in runs:
            old, new = (accuracies[(run, dataset)] for dataset in DATASET_COUNTS)
            boot[(run, "gap")].append(old - new)
            matched[(run, "old_accuracy")].append(matched_old[run])
            matched[(run, "gap")].append(matched_old[run] - summary["runs"][run]["new_accuracy"])
        for pair in model_pairs:
            model, seed_text = pair.split("-s")
            baseline, jitter = f"cf-{model}-base-s{seed_text}", f"cf-{model}-jitter-s{seed_text}"
            delta_old = accuracies[(jitter, "cifar10_test")] - accuracies[(baseline, "cifar10_test")]
            delta_new = accuracies[(jitter, "cifar10_1_v6")] - accuracies[(baseline, "cifar10_1_v6")]
            for key, value in (("delta_old", delta_old), ("delta_new", delta_new),
                               ("delta_gap", delta_old - delta_new)):
                boot[(pair, key)].append(value)
            matched_delta = matched_old[jitter] - matched_old[baseline]
            fixed_new_delta = summary["paired_deltas"][pair]["delta_new_jitter_minus_baseline"]
            matched_deltas[pair].append(matched_delta - fixed_new_delta)
        # Group-average image intervals retain the same images across seeds.
        for model in ("cnn", "r18"):
            for policy in ("base", "jitter"):
                selected = [run for run in runs if run.startswith(f"cf-{model}-{policy}-")]
                if selected:
                    for metric in (*DATASET_COUNTS, "gap"):
                        boot[(f"mean-{model}-{policy}", metric)].append(
                            mean(boot[(run, metric)][-1] for run in selected))
            selected_pairs = [pair for pair in model_pairs if pair.startswith(model + "-s")]
            if selected_pairs:
                for metric in ("delta_old", "delta_new", "delta_gap"):
                    boot[(f"mean-{model}-paired", metric)].append(
                        mean(boot[(pair, metric)][-1] for pair in selected_pairs))
    return {"summary": summary, "seed_variation": seed_summaries(summary),
            "finite_image_intervals": {f"{run}/{metric}": interval(values)
                                       for (run, metric), values in sorted(boot.items())},
            "matched_old_subsampling": {
                "runs": {f"{run}/{metric}": {**distribution(values), "central_95_range": interval(values)}
                         for (run, metric), values in sorted(matched.items())},
                "paired_delta_gap": {pair: {**distribution(values), "central_95_range": interval(values)}
                                     for pair, values in sorted(matched_deltas.items())}},
            "method": {"bootstrap": "class-stratified percentile 95%; conditional on saved checkpoints",
                       "repetitions": repetitions, "rng_seed": seed, "matched_per_class": per_class,
                       "matching": "without replacement within draw; draws may overlap; new predictions fixed",
                       "pairing": "same image draws across all runs within each dataset; old/new independently drawn",
                       "limitations": "marginal intervals, no multiplicity correction or causal claim; matching range is not a confidence interval"},
            "kind": "formal_saved_prediction_analysis" if formal else "synthetic_fixture_only"}


def checked_asset(root, item):
    _require(isinstance(item, dict) and set(item) == {"path", "sha256"}, "asset needs path and sha256")
    path = (root / item["path"]).resolve()
    _require(path.is_relative_to(root.resolve()) and path.is_file(), "asset missing or outside artifact root")
    _require(file_hash(path) == item["sha256"], f"asset hash mismatch: {item['path']}")
    return path


def formal_inputs(index_path, manifest_path, plan_csv, contract_path, protocol_path):
    # Approval is checked BEFORE opening prediction, reference, config or checkpoint files.
    from scripts.validate_contracts import validate_manifest, validate_data, timestamp, hash_ok
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(manifest.get("freeze_status") == "approved", "formal evaluation blocked: manifest is not approved")
    with plan_csv.open(encoding="utf-8", newline="") as stream:
        validate_manifest(manifest, list(csv.DictReader(stream)))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    _require(contract.get("freeze_status") == "approved", "formal evaluation blocked: data contract is not approved")
    validate_data(contract)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    _require(protocol.get("status") == "approved" and "A" in set(protocol.get("approved_by", [])),
             "formal evaluation blocked: uncertainty protocol needs A's approval")
    _require(protocol.get("method_version") == 1 and protocol.get("repetitions") == 1000
             and protocol.get("matched_per_class") == 200 and protocol.get("rng_seed") == 20261020
             and protocol.get("confidence_level") == 0.95,
             "unsupported uncertainty protocol")
    frozen = timestamp(manifest["frozen_at"], "frozen_at")
    _require(timestamp(protocol.get("approved_at"), "approved_at") >= frozen, "protocol approval precedes freeze")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    _require(timestamp(index.get("test_unsealed_at"), "test_unsealed_at") >=
             timestamp(protocol["approved_at"], "approved_at"), "test unsealed before protocol approval")
    check_complete(item["run_id"] for item in index["runs"])
    _require(len(index["runs"]) == 20, "artifact index must contain exactly 20 selected runs")
    _require(hash_ok(index.get("data_sha256")) and hash_ok(index.get("split_sha256")), "invalid data/split hash")
    _require(index["split_sha256"] == contract["split"]["indices_sha256"], "index split differs from frozen contract")
    data_files = {name: contract[name]["files_sha256"] for name in ("cifar10_train", *DATASET_COUNTS)}
    expected_data_hash = hashlib.sha256(json.dumps(data_files, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    _require(index["data_sha256"] == expected_data_hash, "index data hash differs from frozen contract")
    root = index_path.parent
    references = {}
    for dataset, count in DATASET_COUNTS.items():
        path = checked_asset(root, index["label_references"][dataset])
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            _require(reader.fieldnames == ["sample_id", "true_label"], "reference header mismatch")
            items = list(reader)
        labels = {row["sample_id"]: int(row["true_label"]) for row in items}
        _require(len(items) == count and len(labels) == count and set(labels) ==
                 {f"{dataset}:{i}" for i in range(count)}, "reference IDs incomplete or duplicated")
        _require(all(0 <= label < 10 for label in labels.values()), "invalid reference label")
        references[dataset] = labels
    paths, all_rows, evidence = set(), [], []
    planned = {run["run_id"]: run for run in manifest["runs"]}
    for run in index["runs"]:
        _require(hash_ok(run.get("code_commit"), 40), "code commit must be recorded")
        _require(run.get("data_sha256") == index["data_sha256"] and run.get("split_sha256") == index["split_sha256"],
                 "run data/split hash mismatch")
        config_path = checked_asset(root, run["config"])
        frozen_config = manifest_path.parent.parent / planned[run["run_id"]]["config_ref"]
        _require(file_hash(frozen_config) == file_hash(config_path), "run config differs from frozen config")
        checked_asset(root, run["checkpoint"])
        _require(set(run["predictions"]) == set(DATASET_COUNTS), "each checkpoint needs old/new predictions")
        for dataset, asset in run["predictions"].items():
            path = checked_asset(root, asset)
            _require(path not in paths, "prediction files alias across run/dataset")
            paths.add(path)
            group = read_rows([path])
            _require(all(row["run_id"] == run["run_id"] and row["dataset"] == dataset for row in group),
                     "prediction file run/dataset mismatch")
            validated = validate_group(group, run["run_id"], dataset,
                                       expected_count=DATASET_COUNTS[dataset], require_balanced=True)
            _require(all(row["true_label"] == references[dataset][row["sample_id"]] for row in validated),
                     "prediction label differs from independent reference")
            all_rows.extend(group)
            evidence.append({"run_id": run["run_id"], "dataset": dataset, **asset})
    return all_rows, {"prediction_files": evidence, "verified_prediction_count": len(paths),
                      "index_sha256": file_hash(index_path), "manifest_sha256": file_hash(manifest_path),
                      "data_contract_sha256": file_hash(contract_path), "protocol_sha256": file_hash(protocol_path),
                      "scope": "hash consistency only; human provenance and paired training review still required"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, help="synthetic CSV with all ten classes; never use real test here")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("configs/experiment_manifest.json"))
    parser.add_argument("--plan-csv", type=Path, default=Path("configs/experiment_manifest.csv"))
    parser.add_argument("--data-contract", type=Path, default=Path("configs/data_contract.json"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/statistics_protocol.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _require(bool(args.fixture) != bool(args.index), "choose exactly one of --fixture or --index")
        _require(not args.output.exists(), "preserve existing report; choose a new output")
        if args.fixture:
            rows, evidence = read_rows([args.fixture]), {"fixture_sha256": file_hash(args.fixture)}
            result = resample(rows, formal=False, per_class=1)
        else:
            rows, evidence = formal_inputs(args.index, args.manifest, args.plan_csv, args.data_contract, args.protocol)
            result = resample(rows, formal=True)
        result["evidence"] = evidence
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        print(f"Saved {result['kind']}: {args.output}")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
