"""Read-only comparison of paired pilot or full formal consumed augmentation traces."""
import argparse
import json
from itertools import zip_longest
from pathlib import Path

from . import common
from .augmentation import VERSION


def train_index(sample_id):
    if not isinstance(sample_id,str):
        raise ValueError('invalid original train row ID')
    prefix, _, value=sample_id.partition(':')
    if prefix!='cifar10_train' or not value.isascii() or not value.isdigit() or str(int(value))!=value or not 0<=int(value)<50000:
        raise ValueError('invalid original train row ID')
    return int(value)


def verify_epoch_indices(indices, expected_hash):
    if len(indices)!=45000 or common.json_hash(sorted(indices))!=expected_hash:
        raise ValueError('actual epoch indices differ from frozen training indices')


def compare(baseline_dir, jitter_dir):
    paths = [common.root_path(p) for p in (baseline_dir, jitter_dir)]
    summaries, traces = [], []
    formal_flags = []
    for path, policy in zip(paths, ("baseline", "color_jitter")):
        summary = json.loads((path / "summary.json").read_text())
        formal = summary.get("kind") == "formal_train_validation"
        if (summary.get("kind") not in ("train_validation_pilot", "formal_train_validation")
                or summary.get("status") != ("trained" if formal else "completed")
                or summary.get("formal_run") is not formal or summary.get("test_evaluated") is not False):
            raise ValueError("comparison requires trained formal or completed pilot train/validation attempts")
        if formal and (summary.get("protocol_frozen") is not True or summary.get("train_samples") != 45000 or summary.get("validation_samples") != 5000):
            raise ValueError("formal comparison requires frozen full 45k/5k attempts")
        formal_flags.append(formal)
        if summary["config"]["policy"] != policy or summary["pairing"]["version"] != VERSION:
            raise ValueError("expected baseline/color_jitter addon pair")
        if common.json_hash(summary["config"]) != summary["config_sha256"]:
            raise ValueError("config hash mismatch")
        for name, key in (("checkpoint.pt", "checkpoint_sha256"), ("validation_predictions.csv", "predictions_sha256"), ("batch_loss.csv", "batch_loss_sha256")):
            if common.file_hash(path / name) != summary[key]:
                raise ValueError(f"artifact hash mismatch: {name}")
        if common.file_hash(path / "augmentation_trace.jsonl") != summary["pairing"]["trace_sha256"]:
            raise ValueError("trace hash mismatch")
        trace = path / "augmentation_trace.jsonl"
        with trace.open() as stream:
            trace_steps = sum(1 for line in stream)
        if trace_steps != summary["training_checks"]["steps"] or not trace_steps:
            raise ValueError("trace must cover every optimizer step")
        full_steps = summary["config"]["epochs"] * ((summary["train_samples"] + summary["config"]["batch_size"]-1)//summary["config"]["batch_size"])
        if formal and (summary["config"]["max_steps"] != full_steps or summary["training_checks"]["epochs_completed"] != summary["config"]["epochs"]):
            raise ValueError("formal schedule must cover every full epoch")
        expected_steps = full_steps if formal else min(summary["config"]["max_steps"], full_steps)
        if trace_steps != expected_steps:
            raise ValueError("actual steps differ from bounded schedule")
        summaries.append(summary)
        traces.append(trace)
    if formal_flags[0] != formal_flags[1]:
        raise ValueError("cannot pair formal and pilot attempts")
    formal = formal_flags[0]
    left, right = summaries
    for field in ("model", "split_sha256", "data_sha256", "source_files_sha256", "train_indices_sha256", "validation_indices_sha256", "environment", "train_samples", "validation_samples"):
        if left[field] != right[field]:
            raise ValueError(f"pair mismatch: {field}")
    if left["code"]["source_sha256"] != right["code"]["source_sha256"]:
        raise ValueError("pair source files differ")
    configs = [{k: v for k, v in s["config"].items() if k not in ("policy", "run_id")} for s in summaries]
    if configs[0] != configs[1]:
        raise ValueError("pair configuration differs beyond policy")
    for field in ("initialization_sha256", "steps", "epochs_completed", "parameters_changed", "finite_loss_gradients_parameters"):
        if left["training_checks"][field] != right["training_checks"][field]:
            raise ValueError(f"training mismatch: {field}")
    for field in ("stream_seeds", "coordinates", "checkpoint_rule", "optimizer", "amp"):
        if left["pairing"][field] != right["pairing"][field]:
            raise ValueError(f"pairing mismatch: {field}")
    count, seen = 0, set()
    batches_per_epoch = (left["train_samples"] + configs[0]["batch_size"]-1)//configs[0]["batch_size"]
    def trace_pairs():
        with traces[0].open() as left_stream, traces[1].open() as right_stream:
            for a, b in zip_longest(left_stream, right_stream):
                if a is None or b is None:
                    raise ValueError("trace lengths differ")
                yield json.loads(a), json.loads(b)
    previous_epoch = None
    for step, (a, b) in enumerate(trace_pairs(), 1):
        epoch = (step-1)//batches_per_epoch
        if epoch != previous_epoch:
            if formal and previous_epoch is not None:
                verify_epoch_indices(seen,left["train_indices_sha256"])
            seen.clear()
            previous_epoch = epoch
        if a["step"] != step or b["step"] != step or a["epoch"] != epoch or b["epoch"] != epoch:
            raise ValueError("trace step/epoch mismatch")
        size = min(configs[0]["batch_size"], left["train_samples"] - ((step-1)%batches_per_epoch)*configs[0]["batch_size"])
        if len(a["samples"]) != size or len(b["samples"]) != size:
            raise ValueError("trace batch size mismatch")
        for x, y in zip(a["samples"], b["samples"]):
            for field in ("sample_id", "geometry", "geometry_input_sha256"):
                if x[field] != y[field]:
                    raise ValueError(f"actual shared augmentation mismatch: {field}")
            key = train_index(x["sample_id"])
            if key in seen:
                raise ValueError("repeated or nontrain sample")
            seen.add(key)
            if x["color"] is not None or y["color"] is None:
                raise ValueError("color policy trace mismatch")
            count += 1
    if formal:
        verify_epoch_indices(seen,left["train_indices_sha256"])
    return {"kind": "formal_pair_check" if formal else "bounded_pair_check", "status": "passed", "formal_run": formal, "test_evaluated": False,
            "steps": left["training_checks"]["steps"], "sample_visits": count, "initialization_sha256": left["training_checks"]["initialization_sha256"],
            "split_sha256": left["split_sha256"], "summary_sha256": [common.file_hash(p/"summary.json") for p in paths],
            "actual_batch_order_equal": True, "actual_crop_flip_equal": True, "geometry_tensor_hashes_equal": True,
            "environment_equal": True, "scope": "these full formal training attempts" if formal else "these bounded pilot attempts only; not human review or formal freeze"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--jitter-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        area = "formal" if common.root_path(args.output).resolve().is_relative_to(common.ROOT.resolve()/"artifacts/formal") else "pilot"
        common.preflight([args.output], inputs=[Path(args.baseline_dir)/"summary.json", Path(args.jitter_dir)/"summary.json"], area=area)
        result = compare(args.baseline_dir, args.jitter_dir)
        if result["formal_run"] != (area == "formal"):
            raise ValueError("pair report output area must match run kind")
        common.write_json(args.output, result, area)
        print(json.dumps(result, sort_keys=True))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Pair check failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
