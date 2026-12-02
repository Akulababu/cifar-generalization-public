"""Small shared helpers; all generated files are exclusive, local artifacts."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
RTOL, ATOL = 1e-5, 1e-6


def root_path(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output_path(path, area="pilot"):
    areas = {"pilot": "artifacts/pilot", "formal": "artifacts/formal", "processed": "data/processed"}
    if area not in areas:
        raise ValueError("unknown output area")
    boundary = ROOT.resolve() / areas[area]
    resolved = root_path(path).resolve()
    if resolved == boundary or not resolved.is_relative_to(boundary):
        raise ValueError(f"output must stay inside {boundary}")
    if area == "formal":
        parts = resolved.relative_to(boundary).parts
        if len(parts) < 3 or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", parts[0]) or not re.fullmatch(r"attempt-[1-9][0-9]*", parts[1]):
            raise ValueError("formal output requires <run_id>/attempt-<positive integer>/<file>")
    return resolved


def preflight(paths, inputs=(), area="pilot", allow_existing=False):
    outputs = [output_path(path, area) for path in paths]
    if len(set(outputs)) != len(outputs):
        raise ValueError("output paths alias each other")
    for path in outputs:
        for source in inputs:
            source = root_path(source).resolve()
            if path == source or (path.exists() and source.exists() and path.samefile(source)):
                raise ValueError("output aliases input")
        if path.exists() and not allow_existing:
            raise FileExistsError(f"preserve existing output: {path}")
    return outputs


def write_json(path, value, area="pilot", identical_ok=False):
    path = output_path(path, area)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except FileExistsError:
        if not identical_ok or json.loads(path.read_text(encoding="utf-8")) != value:
            raise FileExistsError(f"preserve existing output: {path}")


def write_csv(path, rows, columns, area="pilot"):
    path = output_path(path, area)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(value):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value not in {"cpu", "cuda"} or (value == "cuda" and not torch.cuda.is_available()):
        raise ValueError("device must be available cpu/cuda, or auto")
    return torch.device(value)


def environment(device):
    import torchvision
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "platform": platform.platform(),
            "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "cuda_build": torch.version.cuda, "threads": torch.get_num_threads(),
            "precision": "float32", "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "amp": False, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_version": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic}


def source_record():
    def git(*args):
        try:
            result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        except OSError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None
    files = sorted(Path(__file__).parent.glob("*.py"))
    dirty = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "working_tree_dirty": None if dirty is None else bool(dirty),
            "source_sha256": {path.name: file_hash(path) for path in files}}


def now():
    return datetime.now(timezone.utc).isoformat()


def command_record():
    return [sys.executable, *sys.orig_argv[1:]]
