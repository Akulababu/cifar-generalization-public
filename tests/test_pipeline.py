"""Behavior fixtures only: no CIFAR files, download, real pilot, test, or HPC.
The existing standard-library CI skips these explicitly when ML deps are absent.
"""
import copy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ML_REASON = "requires root requirements.txt ML environment; contracts-only CI does not run model fixtures"
try:
    import numpy as np
    import torch
    import torchvision
except ModuleNotFoundError:
    ML_AVAILABLE = False
else:
    ML_AVAILABLE = True
    from cifar_project import common, data, models, pilot, predict


@unittest.skipUnless(ML_AVAILABLE, ML_REASON)
class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        common.seed_everything(0)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.root_patch = patch.object(common, "ROOT", self.root)
        self.root_patch.start()
        self.config = json.loads((ROOT / "configs/pilot.json").read_text())

    def tearDown(self):
        self.root_patch.stop()
        self.temp.cleanup()

    def test_fixed_45k_5k_split_balanced_complete_no_overlap(self):
        labels = [label for label in range(10) for _ in range(5000)]
        split = data.make_split(labels)
        data.validate_split(split, labels)
        self.assertEqual(len(split["train_indices"]), 45000)
        self.assertEqual(len(split["validation_indices"]), 5000)
        self.assertFalse(set(split["train_indices"]) & set(split["validation_indices"]))
        for label in range(10):
            self.assertEqual(sum(labels[i] == label for i in split["train_indices"]), 4500)
            self.assertEqual(sum(labels[i] == label for i in split["validation_indices"]), 500)
        self.assertEqual(data.make_split(labels), split)

    def test_split_tampering_and_test_labels_fail(self):
        labels = [label for label in range(10) for _ in range(5000)]
        split = data.make_split(labels)
        split["validation_indices"][0] = split["train_indices"][0]
        with self.assertRaises(ValueError):
            data.validate_split(split, labels)
        with self.assertRaises(ValueError):
            data.make_split(labels[:10000])

    def test_pilot_subset_is_inside_fixed_split_balanced(self):
        labels = [label for label in range(10) for _ in range(5000)]
        split = data.make_split(labels)
        train = data.pilot_indices(split["train_indices"], labels, 1000)
        val = data.pilot_indices(split["validation_indices"], labels, 200)
        self.assertTrue(set(train) <= set(split["train_indices"]))
        self.assertTrue(set(val) <= set(split["validation_indices"]))
        self.assertFalse(set(train) & set(val))
        for label in range(10):
            self.assertEqual(sum(labels[i] == label for i in train), 100)
            self.assertEqual(sum(labels[i] == label for i in val), 20)

    def test_chw_normalization_and_original_id(self):
        dataset = data.TrainSubset(np.full((2, 3, 32, 32), 255, dtype=np.uint8), [0, 1], [1])
        image, label, sample_id = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 32, 32))
        self.assertEqual(label, 1)
        self.assertEqual(sample_id, "cifar10_train:1")
        torch.testing.assert_close(image, torch.ones_like(image))
        with self.assertRaises(ValueError):
            data.TrainSubset(np.zeros((2, 3, 32, 32), dtype=np.uint8), [0, 1], [1, 1])

    def test_both_models_finite_logits_random_32px(self):
        inputs = torch.randn(2, 3, 32, 32)
        for name in ("small_cnn", "resnet18"):
            model = models.build_model(name).eval()
            with torch.inference_mode():
                logits = model(inputs)
            self.assertEqual(tuple(logits.shape), (2, 10))
            self.assertTrue(torch.isfinite(logits).all())
            if name == "resnet18":
                self.assertEqual(model.conv1.kernel_size, (3, 3))
                self.assertEqual(model.conv1.stride, (1, 1))
                self.assertIsInstance(model.maxpool, torch.nn.Identity)
                self.assertEqual(model.fc.out_features, 10)

    def test_optimizer_updates_and_strict_step_cap(self):
        model = models.build_model("small_cnn")
        loader = [(torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 2, 3]), [str(i) for i in range(4)])] * 4
        config = dict(self.config, max_steps=2)
        before = pilot.parameter_hash(model)
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=["step", "epoch", "loss"])
        writer.writeheader()
        checks = pilot.train_steps(model, loader, torch.device("cpu"), config, writer)
        self.assertEqual(checks["steps"], 2)
        self.assertEqual(checks["epochs_completed"], 0)
        self.assertNotEqual(pilot.parameter_hash(model), before)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(stream.getvalue())))), 2)

    def rows(self):
        dataset = data.TrainSubset(np.zeros((4, 3, 32, 32), dtype=np.uint8), [0, 1, 2, 3], [0, 1, 2, 3])
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)
        model = models.build_model("small_cnn")
        return model, loader, predict.predict_rows(model, loader, torch.device("cpu"), "pilot-small_cnn-s0")

    def test_predictions_probabilities_and_order_independent_alignment(self):
        _, _, rows = self.rows()
        ids = [f"cifar10_train:{i}" for i in range(4)]
        aligned = predict.validate_rows(list(reversed(rows)), ids, [0, 1, 2, 3])
        self.assertEqual([r["sample_id"] for r in aligned], ids)
        self.assertTrue(predict.compare_rows(rows, list(reversed(rows)), ids)["logits_allclose"])

    def test_duplicate_missing_invalid_id_and_label_rejected(self):
        _, _, rows = self.rows()
        ids = [f"cifar10_train:{i}" for i in range(4)]
        for bad in (rows[:-1], rows + [rows[0]], [dict(rows[0], sample_id="cifar10_test:0"), *rows[1:]],
                    [dict(rows[0], true_label=9), *rows[1:]]):
            with self.subTest(bad=bad[0]["sample_id"]):
                with self.assertRaises(ValueError):
                    predict.validate_rows(bad, ids, [0, 1, 2, 3])

    def test_nonfinite_probability_and_logits_mismatch_rejected(self):
        _, _, rows = self.rows()
        ids = [f"cifar10_train:{i}" for i in range(4)]
        for key, value in [("p0", float("nan")), ("p0", 2), ("logit0", float("inf"))]:
            with self.assertRaises(ValueError):
                predict.validate_rows([dict(rows[0], **{key: value}), *rows[1:]], ids)

    def test_real_checkpoint_reload_logits_and_argmax(self):
        model, loader, rows = self.rows()
        path = self.root / "artifacts/pilot/checkpoint.pt"
        path.parent.mkdir(parents=True)
        with path.open("xb") as stream:
            torch.save({"kind": "train_validation_pilot", "policy": "baseline", "model": "small_cnn",
                        "state_dict": model.state_dict()}, stream)
        reloaded, _ = predict.load_checkpoint(path, torch.device("cpu"))
        restored = predict.predict_rows(reloaded, loader, torch.device("cpu"), "pilot-small_cnn-s0")
        checks = predict.compare_rows(restored, rows, [f"cifar10_train:{i}" for i in range(4)])
        self.assertEqual(checks["max_absolute_logit_error"], 0)
        changed = copy.deepcopy(restored)
        for i in range(10):
            changed[0][f"logit{i}"] += 0.1
        with self.assertRaisesRegex(ValueError, "tolerance"):
            predict.compare_rows(changed, rows, [f"cifar10_train:{i}" for i in range(4)])

    def test_formal_checkpoint_and_jitter_rejected(self):
        path = self.root / "fake.pt"
        torch.save({"kind": "formal", "policy": "baseline"}, path)
        with self.assertRaises(ValueError):
            predict.load_checkpoint(path, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "not implemented"):
            pilot.validate_config(dict(self.config, policy="color_jitter"))

    def test_config_excessive_bounds_or_nonformal_flag_rejected(self):
        for changes in [{"epochs": 3}, {"max_steps": 65}, {"formal_run": True}, {"validation_samples": 5001},
                        {"train_samples": 1001}, {"learning_rate": float("nan")}, {"seed": True}]:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    pilot.validate_config(dict(self.config, **changes))

    def test_exclusive_outputs_preserve_existing_and_reject_escape_alias(self):
        path = self.root / "artifacts/pilot/result.json"
        common.write_json(path, {"original": True})
        with self.assertRaises(FileExistsError):
            common.write_json(path, {"original": False})
        self.assertEqual(json.loads(path.read_text()), {"original": True})
        with self.assertRaises(ValueError):
            common.output_path(self.root / "src/result.json")
        with self.assertRaises(ValueError):
            common.preflight([path, path], allow_existing=True)
        with self.assertRaises(ValueError):
            common.preflight([path], inputs=[path], allow_existing=True)

    def test_prepare_identical_split_preserved_changed_split_rejected(self):
        path = self.root / "data/processed/split.json"
        common.write_json(path, {"indices": [1, 2]}, "processed", identical_ok=True)
        original = path.read_bytes()
        common.write_json(path, {"indices": [1, 2]}, "processed", identical_ok=True)
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            common.write_json(path, {"indices": [2, 1]}, "processed", identical_ok=True)

    def test_train_input_boundary_rejects_external_link_before_read(self):
        base = self.root / "data/raw/cifar-10-batches-py"
        external = self.root.parent / "outside-cifar-fixture"
        original_resolve = Path.resolve
        def redirected(path, *args, **kwargs):
            if path == base:
                return external
            return original_resolve(path, *args, **kwargs)
        with patch.object(Path, "resolve", redirected), patch.object(Path, "read_bytes") as read:
            with self.assertRaisesRegex(ValueError, "escapes"):
                data.load_train("data/raw")
            read.assert_not_called()

    def test_input_missing_or_wrong_checksum_never_unpickled(self):
        with self.assertRaises(FileNotFoundError):
            data.load_train("data/raw")
        base = self.root / "data/raw/cifar-10-batches-py"
        base.mkdir(parents=True)
        (base / "data_batch_1").write_bytes(b"fixture-not-official-data")
        with patch.object(data.pickle, "loads") as deserialize:
            with self.assertRaisesRegex(ValueError, "checksum"):
                data.load_train("data/raw")
            deserialize.assert_not_called()

    def test_pilot_preflight_checks_every_output_before_data(self):
        output_dir = self.root / "artifacts/pilot/existing"
        output_dir.mkdir(parents=True)
        sentinel = output_dir / "batch_loss.csv"
        sentinel.write_text("preserve")
        with patch.object(data, "load_train") as loader:
            with self.assertRaises(FileExistsError):
                pilot.run(self.config, "small_cnn", "data/raw", data.DEFAULT_SPLIT, output_dir)
            loader.assert_not_called()
        self.assertEqual(sentinel.read_text(), "preserve")

    def test_prediction_output_cannot_alias_reference_before_load(self):
        import argparse
        path = self.root / "artifacts/pilot/ref.csv"
        path.parent.mkdir(parents=True)
        path.write_text("preserve")
        args = argparse.Namespace(output=str(path), checkpoint="missing.pt", split=data.DEFAULT_SPLIT,
                                  reference=str(path), threads=2, device="cpu", data_root="data/raw")
        with patch.object(predict, "load_checkpoint") as loader:
            with self.assertRaises(ValueError):
                predict.run(args)
            loader.assert_not_called()
        self.assertEqual(path.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
