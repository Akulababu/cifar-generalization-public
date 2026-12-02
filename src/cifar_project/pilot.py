"""Bounded train/validation pilot with an opt-in paired addon; never a formal run."""
import argparse
import csv
import json
import math
import time
from contextlib import nullcontext

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from . import common, data, predict, augmentation
from .models import build_model


def validate_config(config):
    if config.get("kind") != "train_validation_pilot" or config.get("formal_run") is not False:
        raise ValueError("only explicitly non-formal pilot configs are accepted")
    paired = config.get("paired_augmentation")
    if paired is not None:
        augmentation.validate_spec(paired)
        if config.get("policy") not in ("baseline", "color_jitter"):
            raise ValueError("unknown paired policy")
    elif config.get("policy") != "baseline":
        raise ValueError("color_jitter without a versioned paired spec is not implemented; use the explicit addon config")
    for key, upper in [("epochs", 2), ("max_steps", 64), ("batch_size", 128), ("threads", 16)]:
        if type(config.get(key)) is not int or not 1 <= config[key] <= upper:
            raise ValueError(f"{key} must be1..{upper}")
    for key, maximum in [("train_samples", 45000), ("validation_samples", 5000)]:
        value = config.get(key)
        if type(value) is not int or not 10 <= value <= maximum or value % 10:
            raise ValueError(f"{key} must be a multiple of10 within its split")
    if type(config.get("seed")) is not int or not 0 <= config["seed"] <= 4:
        raise ValueError("seed must be0..4")
    if not isinstance(config.get("learning_rate"), (int, float)) or not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if config.get("momentum") != 0.9:
        raise ValueError("pilot momentum is0.9")
    common.resolve_device(config["device"])


def parameter_hash(model):
    import hashlib
    digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_steps(model, loader, device, config, writer=None, augment=None):
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"], momentum=config["momentum"])
    loss_fn, steps, epochs_completed = nn.CrossEntropyLoss(), 0, 0
    before = parameter_hash(model)
    model.train()
    for epoch in range(config["epochs"]):
        epoch_complete = True
        for images, labels, ids in loader:
            if steps >= config["max_steps"]:
                epoch_complete = False
                break
            if augment is not None:
                images = augment.batch(images, ids, epoch, steps + 1)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device))
            if logits.shape != (len(labels), 10) or not torch.isfinite(logits).all():
                raise ValueError("training logits must be finite Nx10")
            loss = loss_fn(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            loss.backward()
            grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            if not grads or not all(torch.isfinite(grad).all() for grad in grads) or not any(torch.count_nonzero(grad) for grad in grads):
                raise ValueError("gradients must be finite and nonzero")
            optimizer.step()
            if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
                raise ValueError("non-finite model parameters")
            steps += 1
            if writer:
                writer.writerow({"step": steps, "epoch": epoch + 1, "loss": float(loss.detach().cpu())})
        epochs_completed += int(epoch_complete)
        if steps >= config["max_steps"]:
            break
    if steps == 0 or parameter_hash(model) == before:
        raise ValueError("no optimizer update observed")
    return {"steps": steps, "epochs_completed": epochs_completed, "parameters_changed": True,
            "finite_loss_gradients_parameters": True, "initialization_sha256": before}


def run(config, model_name, data_root, split_path, output_dir):
    validate_config(config)
    paired = config.get("paired_augmentation") is not None
    output_dir = common.root_path(output_dir)
    summary_path, checkpoint_path, loss_path, predictions_path = common.preflight(
        [output_dir / name for name in ("summary.json", "checkpoint.pt", "batch_loss.csv", "validation_predictions.csv")],
        inputs=[split_path])
    trace_path = output_dir / "augmentation_trace.jsonl"
    if paired:
        common.preflight([trace_path], inputs=[split_path])
    started_at, clock = common.now(), time.perf_counter()
    output_dir = summary_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        torch.set_num_threads(config["threads"])
        common.seed_everything(config["seed"])
        if paired:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        device = common.resolve_device(config["device"])
        images, labels, hashes = data.load_train(data_root)
        split = data.read_split(split_path, labels)
        train_indices = data.pilot_indices(split["train_indices"], labels, config["train_samples"])
        validation_indices = data.pilot_indices(split["validation_indices"], labels, config["validation_samples"])
        if set(train_indices) & set(validation_indices):
            raise ValueError("pilot train/validation overlap")
        generator = torch.Generator().manual_seed(10000 + config["seed"])
        dataset = data.TrainSubset(images, labels, train_indices, normalize=not paired)
        if paired:
            sampler = RandomSampler(dataset, generator=augmentation.generator(config["seed"], "shuffle"))
            train_loader = DataLoader(dataset, batch_size=config["batch_size"], sampler=sampler,
                                      generator=augmentation.generator(config["seed"], "loader"), num_workers=0)
        else:
            train_loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, generator=generator, num_workers=0)
        validation_loader = DataLoader(data.TrainSubset(images, labels, validation_indices), batch_size=config["batch_size"], shuffle=False)
        model = (augmentation.initialized_model(model_name, config["seed"]) if paired else build_model(model_name)).to(device)
        run_id = f"pilot-{model_name}-s{config['seed']}"
        if paired:
            run_id += f"-{config['policy']}-paired"
        with loss_path.open("x", encoding="utf-8", newline="") as stream, \
                (trace_path.open("x", encoding="utf-8") if paired else nullcontext()) as trace:
            writer = csv.DictWriter(stream, fieldnames=["step", "epoch", "loss"])
            writer.writeheader()
            augment = augmentation.PairedAugmentation(config["seed"], config["policy"], config["paired_augmentation"], trace) if paired else None
            checks = train_steps(model, train_loader, device, config, writer, augment)
        checkpoint = {"kind": "train_validation_pilot", "model": model_name, "policy": config["policy"], "run_id": run_id,
                      "config": config, "environment": common.environment(device),
                      "split_sha256": common.json_hash(split), "data_sha256": common.json_hash(hashes),
                      "validation_indices": validation_indices, "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}}
        with checkpoint_path.open("xb") as stream:
            torch.save(checkpoint, stream)
        ids = [f"cifar10_train:{index}" for index in validation_indices]
        rows = predict.validate_rows(predict.predict_rows(model, validation_loader, device, run_id), ids, labels)
        reloaded, _ = predict.load_checkpoint(checkpoint_path, device)
        restored = predict.predict_rows(reloaded, validation_loader, device, run_id)
        reload_check = predict.compare_rows(restored, rows, ids, labels)
        common.write_csv(predictions_path, rows, predict.COLUMNS)
        summary = {"kind": "train_validation_pilot", "status": "completed", "formal_run": False,
                   "test_evaluated": False, "protocol_frozen": False, "paired_augmentation_verified": False,
                   "model": model_name, "run_id": run_id, "config": config, "config_sha256": common.json_hash(config),
                   "split_sha256": common.json_hash(split), "source_files_sha256": hashes,
                   "data_sha256": common.json_hash(hashes), "train_samples": len(train_indices),
                   "validation_samples": len(validation_indices), "train_indices_sha256": common.json_hash(train_indices),
                   "validation_indices_sha256": common.json_hash(validation_indices), "training_checks": checks,
                   "reload_check": reload_check, "environment": common.environment(device), "code": common.source_record(),
                   "checkpoint_sha256": common.file_hash(checkpoint_path), "predictions_sha256": common.file_hash(predictions_path),
                   "batch_loss_sha256": common.file_hash(loss_path), "command": common.command_record(),
                   "started_at": started_at, "ended_at": common.now(), "runtime_seconds": time.perf_counter() - clock,
                   "preprocessing": "fixed tutorial (x/255-0.5)/0.5; not fitted on test",
                   "note": "bounded pilot subset; not full45k training, not complete5k validation, not research evidence"}
        if paired:
            summary["preprocessing"] = "train: RGB/255 -> shared crop/flip -> optional color -> (x-0.5)/0.5; validation: RGB/255 -> (x-0.5)/0.5"
            summary["pairing"] = {"version": augmentation.VERSION,
                "stream_seeds": {name: augmentation.stream_seed(config["seed"], name) for name in augmentation.STREAMS},
                "coordinates": "geometry/color keyed by epoch and original sample ID; zero-based epoch",
                "trace_sha256": common.file_hash(trace_path), "checkpoint_rule": "last completed bounded pilot step",
                "optimizer": "SGD; momentum0.9; weight_decay0; no scheduler", "amp": False,
                "comparison_status": "requires independent pair comparison"}
        common.write_json(summary_path, summary)
        return summary
    except Exception as exc:
        failure = {"kind": "train_validation_pilot", "status": "failed", "formal_run": False,
                   "test_evaluated": False, "error": f"{type(exc).__name__}: {exc}",
                   "started_at": started_at, "ended_at": common.now(), "runtime_seconds": time.perf_counter() - clock,
                   "command": common.command_record()}
        if not summary_path.exists():
            common.write_json(summary_path, failure)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot.json")
    parser.add_argument("--model", choices=["small_cnn", "resnet18"], default="small_cnn")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--split", default=data.DEFAULT_SPLIT)
    parser.add_argument("--output-dir", help="new files under artifacts/pilot/; default artifacts/pilot/<model>")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], help="explicit override recorded in resolved config")
    args = parser.parse_args(argv)
    try:
        config = json.loads(common.root_path(args.config).read_text(encoding="utf-8"))
        if args.device:
            config["device"] = args.device
        summary = run(config, args.model, args.data_root, args.split, args.output_dir or f"artifacts/pilot/{args.model}")
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Pilot failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
