"""Synthetic controls and deliberately broken pair fixtures; never research results."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    import numpy as np
    import torch
    import torchvision
except ModuleNotFoundError:
    ML_AVAILABLE = False
else:
    ML_AVAILABLE = True
    from cifar_project import augmentation as aug, common, data, pair_check, pilot, predict


@unittest.skipUnless(ML_AVAILABLE, "requires isolated root ML environment")
class PairingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.config = json.loads((ROOT / "configs/pilot-paired-baseline.json").read_text())
        self.spec = self.config["paired_augmentation"]
        self.images = torch.linspace(0, 1, 4*3*32*32).reshape(4, 3, 32, 32)
        self.ids = [f"cifar10_train:{n}" for n in range(4)]

    def test_domains_and_initialization_isolate_global_rng_for_both_models(self):
        for seed in range(5):
            self.assertEqual(len({aug.stream_seed(seed, name) for name in aug.STREAMS}), len(aug.STREAMS))
        for model in ("small_cnn", "resnet18"):
            torch.manual_seed(8)
            state = torch.get_rng_state().clone()
            first = aug.initialized_model(model, 0)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            torch.rand(77)
            second = aug.initialized_model(model, 0)
            self.assertEqual(pilot.parameter_hash(first), pilot.parameter_hash(second))
            self.assertNotEqual(pilot.parameter_hash(first), pilot.parameter_hash(aug.initialized_model(model, 1)))

    def test_color_does_not_change_geometry_shuffle_or_global_rng(self):
        base_trace, jitter_trace = io.StringIO(), io.StringIO()
        base = aug.PairedAugmentation(0, "baseline", self.spec, base_trace)
        jitter = aug.PairedAugmentation(0, "color_jitter", self.spec, jitter_trace)
        state = torch.get_rng_state().clone()
        shuffle = aug.generator(0, "shuffle")
        before = shuffle.get_state().clone()
        x = base.batch(self.images, self.ids, 0, 1)
        y = jitter.batch(self.images, self.ids, 0, 1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(before, shuffle.get_state()))
        self.assertFalse(torch.equal(x, y))
        b, j = [json.loads(t.getvalue()) for t in (base_trace, jitter_trace)]
        for p, q in zip(b["samples"], j["samples"]):
            self.assertEqual(p["geometry"], q["geometry"])
            self.assertEqual(p["geometry_input_sha256"], q["geometry_input_sha256"])
        for epoch in (0, 1):
            for sample_id in reversed(self.ids):
                self.assertEqual(base.parameters(epoch, sample_id)[0], jitter.parameters(epoch, sample_id)[0])
        self.assertNotEqual([base.parameters(0, s)[0] for s in self.ids], [base.parameters(1, s)[0] for s in self.ids])

    def test_order_matches_explicit_functional_reference_before_normalization(self):
        transform = aug.PairedAugmentation(0, "color_jitter", self.spec, io.StringIO())
        shared = {"top": 2, "left": 3, "padding": 4, "flip": True}
        color = {"order": [3, 0, 2, 1], "brightness": 0.8, "contrast": 1.2, "saturation": 0.9, "hue": 0.04}
        F = torchvision.transforms.functional
        image = self.images[0]
        expected = F.hflip(F.crop(F.pad(image, [4]*4), 2, 3, 32, 32))
        expected = F.adjust_hue(expected, 0.04)
        expected = F.adjust_brightness(expected, 0.8)
        expected = F.adjust_saturation(expected, 0.9)
        expected = F.adjust_contrast(expected, 1.2)
        expected = F.normalize(expected, [0.5]*3, [0.5]*3)
        with patch.object(transform, "parameters", return_value=(shared, color)):
            actual = transform.batch(image[None], self.ids[:1], 0, 1)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "unnormalized"):
            transform.batch(self.images-0.5, self.ids, 0, 1)

    def test_zero_strength_identity_and_validation_is_deterministic(self):
        spec = copy.deepcopy(self.spec)
        spec["color_jitter"] = dict.fromkeys(spec["color_jitter"], 0)
        b = aug.PairedAugmentation(0, "baseline", spec, io.StringIO())
        j = aug.PairedAugmentation(0, "color_jitter", spec, io.StringIO())
        torch.testing.assert_close(b.batch(self.images, self.ids, 0, 1), j.batch(self.images, self.ids, 0, 1), rtol=0, atol=1e-6)
        raw = (self.images.numpy()*255).astype(np.uint8)
        val = data.TrainSubset(raw, [0, 1, 2, 3], range(4))
        torch.testing.assert_close(val[0][0], val[0][0], rtol=0, atol=0)
        torch.testing.assert_close(val[0][0], torch.from_numpy(raw[0].copy()).float()/255*2-1)

    def test_invalid_spec_and_formal_runs_still_rejected(self):
        for value in (float('nan'), -0.1, 0.51, True):
            spec = copy.deepcopy(self.spec); spec['color_jitter']['hue'] = value
            with self.assertRaises(ValueError):aug.validate_spec(spec)
        with self.assertRaises(ValueError):pilot.validate_config(dict(self.config, formal_run=True))

    def test_real_pipeline_fixture_and_negative_controls(self):
        # This is explicitly synthetic; real CIFAR evidence is recorded separately.
        labels = [label for label in range(10) for _ in range(5000)]
        raw = np.broadcast_to(np.arange(3072, dtype=np.uint8).reshape(1, 3, 32, 32), (50000, 3, 32, 32))
        config = dict(self.config, train_samples=20, validation_samples=10, batch_size=10, max_steps=3)
        with tempfile.TemporaryDirectory() as tmp, patch.object(common, "ROOT", Path(tmp)), patch.object(data, "load_train", return_value=(raw, labels, {"fixture": "synthetic"})):
            data.prepare()
            dirs = [Path(tmp)/"artifacts/pilot"/p for p in ("baseline", "color_jitter")]
            for policy, path in zip(("baseline", "color_jitter"), dirs):
                summary = pilot.run(dict(config, policy=policy), "small_cnn", "data/raw", data.DEFAULT_SPLIT, path)
                self.assertEqual(summary['reload_check']['max_absolute_logit_error'], 0)
            result = pair_check.compare(*dirs)
            self.assertEqual(result['sample_visits'], 30)
            target = dirs[1]/'augmentation_trace.jsonl'
            summary_path = dirs[1]/'summary.json'
            original_trace, original_summary = target.read_text(), summary_path.read_text()
            for field in ('sample_id', 'geometry', 'geometry_input_sha256'):
                rows = [json.loads(line) for line in original_trace.splitlines()]
                sample = rows[0]['samples'][0]
                if field == 'sample_id':sample[field] = 'cifar10_train:49999'
                elif field == 'geometry':sample[field]['top'] = (sample[field]['top']+1)%9
                else:sample[field] = '0'*64
                target.write_text(''.join(json.dumps(row)+'\n' for row in rows))
                summary = json.loads(original_summary)
                summary['pairing']['trace_sha256'] = common.file_hash(target)
                summary_path.write_text(json.dumps(summary))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'actual shared augmentation mismatch'):
                    pair_check.compare(*dirs)
            target.write_text(original_trace)
            for field in ('initialization_sha256', 'environment', 'config'):
                summary = json.loads(original_summary)
                if field == 'initialization_sha256':summary['training_checks'][field] = '0'*64
                elif field == 'environment':summary[field]['matmul_tf32'] = True
                else:
                    summary[field]['learning_rate'] *= 2
                    summary['config_sha256'] = common.json_hash(summary[field])
                summary_path.write_text(json.dumps(summary))
                with self.subTest(field=field), self.assertRaises(ValueError):pair_check.compare(*dirs)
            summary_path.write_text(original_summary)
            self.assertEqual(pair_check.compare(*dirs)['status'], 'passed')
            # Existing-output protection executes before any training/data access.
            with self.assertRaises(FileExistsError):pilot.run(config, 'small_cnn', 'data/raw', data.DEFAULT_SPLIT, dirs[0])


if __name__ == '__main__':
    unittest.main()
