"""Reload a pilot checkpoint and predict only its held-out TRAIN rows."""
import argparse
import csv
import json

import torch
from torch.utils.data import DataLoader

from . import common, data
from .models import build_model

COLUMNS = ["run_id", "sample_id", "dataset", "true_label", "pred_label"] + [f"p{i}" for i in range(10)] + [f"logit{i}" for i in range(10)]


def validate_rows(rows, expected_ids, labels=None):
    expected_ids = list(expected_ids)
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("duplicate expected IDs")
    mapped = {}
    for row in rows:
        if set(row) != set(COLUMNS) or row["dataset"] != "cifar10_train_validation":
            raise ValueError("pilot prediction schema/dataset mismatch")
        sample_id = row["sample_id"]
        prefix, _, index = sample_id.partition(":")
        if prefix != "cifar10_train" or not index.isdigit() or str(int(index)) != index or not 0 <= int(index) < 50000:
            raise ValueError("invalid original train row ID")
        if sample_id in mapped:
            raise ValueError("duplicate prediction ID")
        truth, predicted = int(row["true_label"]), int(row["pred_label"])
        probs = torch.tensor([float(row[f"p{i}"]) for i in range(10)], dtype=torch.float64)
        logits = torch.tensor([float(row[f"logit{i}"]) for i in range(10)], dtype=torch.float64)
        if not 0 <= truth < 10 or not 0 <= predicted < 10 or not torch.isfinite(probs).all() or not torch.isfinite(logits).all():
            raise ValueError("invalid labels or non-finite predictions")
        if not ((probs >= 0) & (probs <= 1)).all() or abs(float(probs.sum()) - 1) > 1e-5:
            raise ValueError("probabilities must be within0..1 and sum to1")
        if predicted != int(probs.argmax()) or predicted != int(logits.argmax()):
            raise ValueError("prediction argmax mismatch")
        if not torch.allclose(probs, torch.softmax(logits, dim=0), rtol=common.RTOL, atol=common.ATOL):
            raise ValueError("probabilities disagree with logits")
        if labels is not None and truth != int(labels[int(index)]):
            raise ValueError("true_label disagrees with original row")
        mapped[sample_id] = row
    if set(mapped) != set(expected_ids):
        raise ValueError("missing or unexpected prediction IDs")
    return [mapped[sample_id] for sample_id in expected_ids]


def predict_rows(model, loader, device, run_id):
    model.eval()
    rows = []
    with torch.inference_mode():
        for inputs, truths, ids in loader:
            logits = model(inputs.to(device)).cpu()
            if logits.shape != (len(ids), 10) or not torch.isfinite(logits).all():
                raise ValueError("model must produce finite Nx10 logits")
            probabilities = torch.softmax(logits, dim=1)
            for index, sample_id in enumerate(ids):
                row = {"run_id": run_id, "sample_id": sample_id, "dataset": "cifar10_train_validation",
                       "true_label": int(truths[index]), "pred_label": int(logits[index].argmax())}
                row.update({f"p{i}": float(probabilities[index, i]) for i in range(10)})
                row.update({f"logit{i}": float(logits[index, i]) for i in range(10)})
                rows.append(row)
    return rows


def compare_rows(current, reference, expected_ids, labels=None):
    current = validate_rows(current, expected_ids, labels)
    reference = validate_rows(reference, expected_ids, labels)
    max_error = 0.0
    for row, old in zip(current, reference):
        for field in ("run_id", "dataset"):
            if row[field] != old[field]:
                raise ValueError("reference run/dataset differs")
        if int(row["true_label"]) != int(old["true_label"]) or int(row["pred_label"]) != int(old["pred_label"]):
            raise ValueError("reload label/argmax mismatch")
        logits = torch.tensor([float(row[f"logit{i}"]) for i in range(10)], dtype=torch.float64)
        prior = torch.tensor([float(old[f"logit{i}"]) for i in range(10)], dtype=torch.float64)
        if not torch.allclose(logits, prior, rtol=common.RTOL, atol=common.ATOL):
            raise ValueError("reload logits outside tolerance")
        max_error = max(max_error, float((logits - prior).abs().max()))
    return {"argmax_equal": True, "logits_allclose": True, "rtol": common.RTOL,
            "atol": common.ATOL, "max_absolute_logit_error": max_error, "rows": len(current)}


def load_checkpoint(path, device):
    checkpoint = torch.load(common.root_path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("kind") not in ("train_validation_pilot", "formal_train_validation") or checkpoint.get("policy") not in ("baseline", "color_jitter"):
        raise ValueError("only train/validation checkpoints are supported")
    if checkpoint["kind"] == "formal_train_validation":
        from .train import validate_config
        validate_config(checkpoint.get("config", {}))
    if checkpoint["policy"] == "color_jitter":
        from .augmentation import validate_spec
        validate_spec(checkpoint.get("config", {}).get("paired_augmentation"))
    model = build_model(checkpoint["model"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device), checkpoint


def run(args):
    area = "formal" if common.root_path(args.output).resolve().is_relative_to(common.ROOT.resolve()/"artifacts/formal") else "pilot"
    output, summary_path = common.preflight([args.output, str(args.output) + ".summary.json"],
                                           inputs=[args.checkpoint, args.split, *([args.reference] if args.reference else [])], area=area)
    torch.set_num_threads(args.threads)
    common.seed_everything(0)
    device = common.resolve_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    formal = checkpoint.get("kind") == "formal_train_validation"
    if formal != (area == "formal"):
        raise ValueError("reload output area must match checkpoint kind")
    if checkpoint.get("config", {}).get("paired_augmentation"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    if common.environment(device) != checkpoint["environment"]:
        raise ValueError("reload verification requires the same recorded environment/device/threads")
    images, labels, hashes = data.load_train(args.data_root)
    split = data.read_split(args.split, labels)
    if common.json_hash(split) != checkpoint["split_sha256"] or common.json_hash(hashes) != checkpoint["data_sha256"]:
        raise ValueError("checkpoint data/split hash mismatch")
    indices = checkpoint["validation_indices"]
    expected_indices = split["validation_indices"] if formal else data.pilot_indices(split["validation_indices"], labels, checkpoint["config"]["validation_samples"])
    if indices != expected_indices:
        raise ValueError("checkpoint validation IDs differ from fixed pilot subset")
    ids = [f"cifar10_train:{index}" for index in indices]
    loader = DataLoader(data.TrainSubset(images, labels, indices), batch_size=checkpoint["config"]["batch_size"], shuffle=False)
    rows = validate_rows(predict_rows(model, loader, device, checkpoint["run_id"]), ids, labels)
    comparison = None
    if args.reference:
        with common.root_path(args.reference).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != COLUMNS:
                raise ValueError("reference header mismatch")
            comparison = compare_rows(rows, list(reader), ids, labels)
    common.write_csv(output, rows, COLUMNS, area)
    summary = {"kind": "formal_reload_check" if formal else "pilot_reload_check", "status": "completed", "rows": len(rows),
               "checkpoint_sha256": common.file_hash(common.root_path(args.checkpoint)),
               "predictions_sha256": common.file_hash(output), "comparison": comparison,
               "environment": common.environment(device), "test_evaluated": False, "formal_run": formal,
               "command": common.command_record(), "completed_at": common.now()}
    common.write_json(summary_path, summary, area)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--split", default=data.DEFAULT_SPLIT)
    parser.add_argument("--reference", help="previous pilot validation CSV for ID-aligned reload verification")
    parser.add_argument("--output", required=True, help="new CSV under artifacts/pilot/")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.threads <= 16:
            raise ValueError("threads must be1..16")
        print(json.dumps(run(args), sort_keys=True))
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Predict failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
