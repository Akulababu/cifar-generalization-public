"""Only official CIFAR-10 TRAIN batches; no test constructor or downloads."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from . import common

# Official Toronto files, also recorded by torchvision.datasets.CIFAR10.train_list.
TRAIN_FILES = [("data_batch_1", "c99cafc152244af753f735de768cd75f"),
               ("data_batch_2", "d4bba439e000b95fd0a9bffe97cbabec"),
               ("data_batch_3", "54ebc095f3ab1f0389bbae665268c751"),
               ("data_batch_4", "634d18415352ddfa80567beed471001a"),
               ("data_batch_5", "482c414d41f54cd18b22e5b47cb7c3cb")]
SOURCE_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
DEFAULT_SPLIT = "data/processed/train_validation_split.json"


def raw_paths(data_root):
    # A lexical input boundary stays fixed even if a directory is an external link.
    literal = Path(os.path.abspath(common.root_path(data_root)))
    root = literal.resolve()
    if not root.is_relative_to(common.ROOT.resolve()) or root != literal:
        raise ValueError("data-root must be an ordinary directory inside this project")
    base = literal / "cifar-10-batches-py"
    paths = [base / name for name, _ in TRAIN_FILES]
    for path in [base, *paths]:
        if not path.resolve().is_relative_to(literal):
            raise ValueError("CIFAR train path escapes data-root")
    return paths


def load_train(data_root="data/raw"):
    paths = raw_paths(data_root)
    arrays, labels, hashes = [], [], {}
    for path, (name, expected) in zip(paths, TRAIN_FILES):
        if not path.is_file():
            raise FileNotFoundError(f"missing official train file {path}; no automatic download")
        payload = path.read_bytes()
        if hashlib.md5(payload).hexdigest() != expected:
            raise ValueError(f"official train checksum mismatch: {name}")
        # Only deserialize the verified official train payload, never arbitrary input.
        item = pickle.loads(payload, encoding="latin1")
        images = np.asarray(item["data"])
        batch_labels = list(item["labels"])
        if images.shape != (10000, 3072) or images.dtype != np.uint8 or len(batch_labels) != 10000:
            raise ValueError("official train layout mismatch")
        arrays.append(images)
        labels.extend(batch_labels)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    if Counter(labels) != Counter({label: 5000 for label in range(10)}):
        raise ValueError("official train label counts mismatch")
    images = np.concatenate(arrays).reshape(50000, 3, 32, 32)
    return images, labels, hashes


def make_split(labels):
    if len(labels) != 50000 or Counter(labels) != Counter({label: 5000 for label in range(10)}):
        raise ValueError("split requires all 50,000 official train labels")
    rng = random.Random(0)
    train, validation = [], []
    for label in range(10):
        indices = [index for index, value in enumerate(labels) if value == label]
        rng.shuffle(indices)
        validation.extend(indices[:500])
        train.extend(indices[500:])
    return {"kind": "train_validation_candidate", "status": "unreviewed", "source": "cifar10_train",
            "seed": 0, "algorithm": "python.Random(0); class 0..9; shuffle; first500 validation",
            "train_indices": sorted(train), "validation_indices": sorted(validation)}


def validate_split(split, labels):
    expected = make_split(labels)
    if split != expected:
        raise ValueError("split differs from fixed seed0 45k/5k original-row IDs")
    train, val = set(split["train_indices"]), set(split["validation_indices"])
    if train & val or train | val != set(range(50000)):
        raise ValueError("split is duplicated, missing, or overlapping")


def prepare(data_root="data/raw", split_path=DEFAULT_SPLIT):
    path = common.output_path(split_path, "processed")
    manifest_path = path.with_name(path.stem + "_source.json")
    common.preflight([path, manifest_path], area="processed", allow_existing=True)
    _, labels, hashes = load_train(data_root)
    split = make_split(labels)
    source = {"kind": "train_only_source", "status": "unreviewed", "source_url": SOURCE_URL,
              "source_files_sha256": hashes, "source_sha256": common.json_hash(hashes),
              "split_sha256": common.json_hash(split), "train_count": 45000, "validation_count": 5000,
              "per_class_train": 4500, "per_class_validation": 500,
              "test_files_read": False, "formal_contract_updated": False}
    common.write_json(path, split, "processed", identical_ok=True)
    common.write_json(manifest_path, source, "processed", identical_ok=True)
    return source


def read_split(path, labels):
    path = common.root_path(path)
    split = json.loads(path.read_text(encoding="utf-8"))
    validate_split(split, labels)
    return split


def pilot_indices(indices, labels, count):
    if type(count) is not int or count < 10 or count % 10 or count > len(indices):
        raise ValueError("pilot sample count must be a multiple of10 within its split")
    selected = []
    for label in range(10):
        eligible = [index for index in indices if labels[index] == label]
        selected.extend(eligible[:count // 10])
    if len(selected) != count or len(set(selected)) != count:
        raise ValueError("pilot indices missing or duplicated")
    return sorted(selected)


class TrainSubset(Dataset):
    def __init__(self, images, labels, indices, normalize=True):
        self.images, self.labels, self.indices = images, labels, list(indices)
        self.normalize = normalize
        if len(set(self.indices)) != len(self.indices) or any(type(i) is not int or not 0 <= i < len(labels) for i in self.indices):
            raise ValueError("invalid or repeated original train row ID")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        image = torch.from_numpy(self.images[index].copy()).float().div(255)
        if self.normalize:
            image = image.sub(0.5).div(0.5)
        if image.shape != (3, 32, 32) or not torch.isfinite(image).all():
            raise ValueError("input must be finite CHW 3x32x32")
        return image, self.labels[index], f"cifar10_train:{index}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare"])
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prepare(args.data_root, args.split), sort_keys=True))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Prepare failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
