"""Synthetic-only checks; no real test predictions or image data."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation import analysis


def fixture():
    rows = []
    for model in ("cnn", "r18"):
        for policy in ("base", "jitter"):
            for seed in range(5):
                for dataset, per_class in (("cifar10_test", 3), ("cifar10_1_v6", 2)):
                    for label in range(10):
                        for i in range(per_class):
                            # jitter is perfect; baseline misses one per class.
                            pred = label if policy == "jitter" or i else (label + 1) % 10
                            row = {"run_id": f"cf-{model}-{policy}-s{seed}",
                                   "sample_id": f"{dataset}:{label * per_class + i}",
                                   "dataset": dataset, "true_label": str(label), "pred_label": str(pred)}
                            row.update({f"p{k}": "1" if k == pred else "0" for k in range(10)})
                            rows.append(row)
    return rows


def formal_fixture(root):
    """Build a toy 20-run/40-file archive; never represents actual experiments."""
    repo = Path(__file__).resolve().parents[1]
    configs, artifacts = root / "configs", root / "artifacts"
    configs.mkdir()
    artifacts.mkdir()
    def save(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")
    def asset(path):
        return {"path": str(path.relative_to(artifacts)), "sha256": analysis.file_hash(path)}
    config, checkpoint = artifacts / "config.json", artifacts / "checkpoint.bin"
    save(config, {"synthetic": True})
    checkpoint.write_bytes(b"synthetic-only-not-a-checkpoint")
    manifest = json.loads((repo / "configs/experiment_manifest.json").read_text())
    manifest.update(freeze_status="approved", approved_by=["A"],
                    frozen_at="2026-10-20T00:00:00Z", frozen_commit="1" * 40)
    for run in manifest["runs"]:
        run["config_ref"] = "artifacts/config.json"
    save(configs / "experiment_manifest.json", manifest)
    with (configs / "experiment_manifest.csv").open("w", newline="") as stream:
        fields = list(manifest["runs"][0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest["runs"])
    contract = json.loads((repo / "configs/data_contract.json").read_text())
    contract.update(freeze_status="approved", verified_by=["D"])
    contract["cifar10_test"]["files_sha256"] = {"synthetic_test": "0" * 64}
    contract["preprocessing"].update(statistics_ref="synthetic", statistics_sha256="2" * 64)
    save(configs / "data_contract.json", contract)
    protocol = json.loads((repo / "configs/statistics_protocol.json").read_text())
    protocol.update(status="approved", approved_by=["A"], approved_at="2026-10-20T00:01:00Z")
    save(configs / "statistics_protocol.json", protocol)
    data_hash = hashlib.sha256(json.dumps({k: contract[k]["files_sha256"] for k in
        ("cifar10_train", *analysis.DATASET_COUNTS)}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    index = {"test_unsealed_at": "2026-10-20T00:02:00Z", "data_sha256": data_hash,
             "split_sha256": contract["split"]["indices_sha256"], "runs": [], "label_references": {}}
    rows = fixture()
    for dataset in analysis.DATASET_COUNTS:
        subset = [r for r in rows if r["dataset"] == dataset and r["run_id"] == "cf-cnn-base-s0"]
        path = artifacts / (dataset + "_labels.csv")
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", "true_label"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(subset)
        index["label_references"][dataset] = asset(path)
    for run_id in sorted(analysis.EXPECTED_RUNS):
        record = {"run_id": run_id, "config": asset(config), "checkpoint": asset(checkpoint),
                  "code_commit": "1" * 40, "data_sha256": data_hash,
                  "split_sha256": index["split_sha256"], "predictions": {}}
        for dataset in analysis.DATASET_COUNTS:
            path = artifacts / f"{run_id}-{dataset}.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(r for r in rows if r["run_id"] == run_id and r["dataset"] == dataset)
            record["predictions"][dataset] = asset(path)
        index["runs"].append(record)
    save(artifacts / "index.json", index)
    return artifacts / "index.json", configs / "experiment_manifest.json", configs / "experiment_manifest.csv", configs / "data_contract.json", configs / "statistics_protocol.json"


class AnalysisTests(unittest.TestCase):
    def test_complete_design_rejects_missing_unexpected_and_empty(self):
        analysis.check_complete(analysis.EXPECTED_RUNS)
        for value in (set(), analysis.EXPECTED_RUNS - {"cf-r18-jitter-s4"},
                      analysis.EXPECTED_RUNS | {"pilot"}):
            with self.assertRaisesRegex(ValueError, "20 runs"):
                analysis.check_complete(value)

    def test_hand_computed_seed_mean_sd_and_sign(self):
        result = analysis.summarize(fixture(), formal=False)
        seed_stats = analysis.seed_summaries(result)
        self.assertAlmostEqual(seed_stats["conditions"]["cnn-base"]["old_accuracy"]["mean"], 2 / 3)
        self.assertEqual(seed_stats["conditions"]["cnn-base"]["old_accuracy"]["sample_sd"], 0)
        self.assertAlmostEqual(result["paired_deltas"]["cnn-s0"]["delta_gap"], -1 / 6)

    def test_image_pairing_and_independent_dataset_draws(self):
        result = analysis.resample(fixture(), formal=False, repetitions=40, per_class=2)
        ci = result["finite_image_intervals"]
        self.assertEqual(ci["cf-cnn-jitter-s0/cifar10_test"], [1, 1])
        self.assertEqual(ci["cnn-s0/delta_old"], ci["cnn-s4/delta_old"])
        self.assertEqual(ci["cnn-s0/delta_old"], ci["r18-s0/delta_old"])
        self.assertEqual(ci["cnn-s0/delta_old"], ci["mean-cnn-paired/delta_old"])
        self.assertLess(ci["cf-cnn-base-s0/gap"][0], ci["cf-cnn-base-s0/gap"][1])
        self.assertEqual(result["kind"], "synthetic_fixture_only")

    def test_determinism_and_row_order_invariance(self):
        rows = fixture()
        a = analysis.resample(rows, formal=False, repetitions=10, per_class=2)
        b = analysis.resample(list(reversed(rows)), formal=False, repetitions=10, per_class=2)
        self.assertEqual(a, b)

    def test_matching_without_replacement_full_stratum_has_no_variation(self):
        result = analysis.resample(fixture(), formal=False, repetitions=15, per_class=3)
        values = result["matched_old_subsampling"]["runs"]["cf-cnn-base-s0/old_accuracy"]
        self.assertEqual(values["sample_sd"], 0)
        self.assertEqual(values["central_95_range"], [2 / 3, 2 / 3])

    def test_invalid_resampling_design_rejected(self):
        for options in ({"per_class": 4}, {"per_class": 0}, {"repetitions": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                analysis.resample(fixture(), formal=False, **options)

    def test_label_mismatch_is_rejected_before_resampling(self):
        rows = fixture()
        rows[-1]["true_label"] = "0"
        with self.assertRaisesRegex(ValueError, "labels differ"):
            analysis.resample(rows, formal=False, repetitions=5, per_class=2)

    def test_draft_manifest_blocks_before_any_test_artifact_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"freeze_status": "draft"}))
            missing = root / "does-not-exist"
            with self.assertRaisesRegex(ValueError, "manifest is not approved"):
                analysis.formal_inputs(missing, manifest, missing, missing, missing)

    def test_asset_hash_and_root_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "example"
            path.write_text("synthetic")
            asset = {"path": "example", "sha256": analysis.file_hash(path)}
            self.assertEqual(analysis.checked_asset(root, asset), path.resolve())
            asset["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                analysis.checked_asset(root, asset)
            asset["path"] = "../outside"
            with self.assertRaisesRegex(ValueError, "outside"):
                analysis.checked_asset(root, asset)

    def test_seed_sd_is_not_population_sd(self):
        self.assertEqual(analysis.distribution([1, 2, 3])["sample_sd"], 1)
        self.assertIsNone(analysis.distribution([1])["sample_sd"])

    def test_synthetic_artifact_index_checks_all_40_files(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(analysis.DATASET_COUNTS,
                {"cifar10_test": 30, "cifar10_1_v6": 20}):
            paths = formal_fixture(Path(directory))
            rows, evidence = analysis.formal_inputs(*paths)
            self.assertEqual(len(rows), 1000)
            self.assertEqual(evidence["verified_prediction_count"], 40)
            index = json.loads(paths[0].read_text())
            index["runs"].pop()
            paths[0].write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "20 runs"):
                analysis.formal_inputs(*paths)

    def test_freeze_needs_a_and_data_needs_d(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(analysis.DATASET_COUNTS,
                {"cifar10_test": 30, "cifar10_1_v6": 20}):
            paths = formal_fixture(Path(directory))
            for path, field, value, message in ((paths[1], "approved_by", ["B", "C", "D"], "A 的记录"),
                                                (paths[3], "verified_by", ["A"], "D 的核验"),
                                                (paths[4], "approved_by", ["B", "C", "D"], "A's approval")):
                original = path.read_text()
                changed = json.loads(original)
                changed[field] = value
                path.write_text(json.dumps(changed))
                with self.subTest(file=path.name), self.assertRaisesRegex(Exception, message):
                    analysis.formal_inputs(*paths)
                path.write_text(original)

    def test_index_rejects_bad_hash_alias_and_unseal_time(self):
        for kind in ("hash", "alias", "unsealed", "reference"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory, patch.dict(
                    analysis.DATASET_COUNTS, {"cifar10_test": 30, "cifar10_1_v6": 20}):
                paths = formal_fixture(Path(directory))
                index = json.loads(paths[0].read_text())
                if kind == "hash":
                    index["runs"][0]["checkpoint"]["sha256"] = "0" * 64
                    message = "hash mismatch"
                elif kind == "alias":
                    index["runs"][1]["predictions"] = index["runs"][0]["predictions"]
                    message = "alias"
                elif kind == "unsealed":
                    index["test_unsealed_at"] = "2026-10-19T00:00:00Z"
                    message = "before protocol"
                else:
                    item = index["label_references"]["cifar10_test"]
                    path = paths[0].parent / item["path"]
                    path.write_text(path.read_text().replace("cifar10_test:0,0", "cifar10_test:0,9"))
                    item["sha256"] = analysis.file_hash(path)
                    message = "independent reference"
                paths[0].write_text(json.dumps(index))
                with self.assertRaisesRegex(ValueError, message):
                    analysis.formal_inputs(*paths)


class TrainAuditTests(unittest.TestCase):
    def test_fixed_split_balanced_complete_no_overlap(self):
        from evaluation.train_audit import split_indices
        labels = [label for label in range(10) for _ in range(5000)]
        result = split_indices(labels)
        train, validation = result["train_indices"], result["validation_indices"]
        self.assertEqual(len(train), 45000)
        self.assertEqual(len(validation), 5000)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(set(train) | set(validation), set(range(50000)))
        self.assertEqual(result, split_indices(labels))
        for label in range(10):
            self.assertEqual(sum(labels[i] == label for i in train), 4500)
            self.assertEqual(sum(labels[i] == label for i in validation), 500)

    def test_split_rejects_incomplete_and_unbalanced_labels(self):
        from evaluation.train_audit import split_indices
        for labels in ([0] * 50000, [0] * 12):
            with self.assertRaises(ValueError):
                split_indices(labels)


if __name__ == "__main__":
    unittest.main()
