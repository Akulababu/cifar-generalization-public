"""Score the 20 retrained checkpoints with the frozen prediction and resampling methods."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

from evaluation import analysis
from evaluation import statistics as stats


EXPECTED_LABEL_ORDER_SHA256 = {"cifar10_test": "a5df9ed6f395827dd69906fe5ac740be70395ca9d841974d4351818628b48bb6",
                               "cifar10_1_v6": "2b1636e92dc42ddc27bf84f4aa6bfba816ceb71844af81bbd0eff6d6474e5b72"}


TEST_FILES = {"test_batch": "cifar-10-batches-py/test_batch",
              "cifar10.1_v6_data.npy": "cifar10.1/cifar10.1_v6_data.npy",
              "cifar10.1_v6_labels.npy": "cifar10.1/cifar10.1_v6_labels.npy"}


TEST_FILE_DATASETS = {"test_batch": "cifar10_test", "cifar10.1_v6_data.npy": "cifar10_1_v6",
                      "cifar10.1_v6_labels.npy": "cifar10_1_v6"}


PREDICTION_COLUMNS = stats.COLUMNS


FULL_COLUMNS = PREDICTION_COLUMNS + [f"logit{i}" for i in range(10)]


class ExportError(ValueError):
    """A refused or failed selfcheck, precheck or export; main reports it and exits 1."""


def label_order_sha256(labels):
    """author_score.py:112: sha256 of the compact JSON of the labels, a list of Python ints in original row order."""
    if type(labels) is not list or any(type(value) is not int for value in labels):
        raise ExportError("the label order hash needs a list of int labels")
    return hashlib.sha256(json.dumps(labels, separators=(",", ":")).encode()).hexdigest()


def check_labels(labels, dataset):
    """N exact ints in 0..9 with N // 10 per class (author_score.py:33-40); N is read at call time."""
    count = stats.DATASET_COUNTS[dataset]
    if not (type(labels) is list and len(labels) == count and all(type(value) is int and 0 <= value < 10
                                                                  for value in labels)):
        raise ExportError(f"{dataset} labels must be {count} ints in 0..9")
    if Counter(labels) != Counter({label: count // 10 for label in range(10)}):
        raise ExportError(f"{dataset} labels are not {count // 10} per class")
    return labels


def lowest_max_index(values):
    # The first maximum, as statistics.py:73-74 and validate_contracts.py:216 compute pred_label.
    return max(range(len(values)), key=values.__getitem__)


def convert_rows(rows, run_id, dataset):
    """predict_rows output -> (15-column prediction rows, logit rows, rows whose pred_label changed).

    pred_label is recomputed from the probabilities that will be written (floats, written as their repr, so the
    file gives back the same values); predict_rows took it from the logits (predict.py:59).
    """
    count = stats.DATASET_COUNTS[dataset]
    if len(rows) != count:
        raise ExportError(f"{run_id}/{dataset}: {len(rows)} rows, expected {count}")
    predictions, logits, disagreements = [], [], 0
    for index, row in enumerate(rows):
        if not (isinstance(row, dict) and set(row) == set(FULL_COLUMNS)):
            raise ExportError(f"{run_id}/{dataset}: row {index} does not have the {len(FULL_COLUMNS)} prediction columns")
        if row["run_id"] != run_id:
            raise ExportError(f"{run_id}/{dataset}: row {index} has run_id {row['run_id']}")
        if row["sample_id"] != f"{dataset}:{index}":
            raise ExportError(f"{run_id}/{dataset}: row {index} is {row['sample_id']}")
        probabilities = [row[f"p{i}"] for i in range(10)]
        values = [row[f"logit{i}"] for i in range(10)]
        if not (type(row["true_label"]) is int and all(type(value) is float for value in probabilities + values)):
            raise ExportError(f"{run_id}/{dataset}: row {index} needs an int true_label and float probabilities and logits")
        predicted = lowest_max_index(probabilities)
        disagreements += predicted != row["pred_label"]
        base = {"run_id": run_id, "sample_id": row["sample_id"], "dataset": dataset}
        predictions.append(dict(base, true_label=row["true_label"], pred_label=predicted,
                                **{f"p{i}": probabilities[i] for i in range(10)}))
        logits.append(dict(base, **{f"logit{i}": values[i] for i in range(10)}))
    return predictions, logits, disagreements


class PrefixedDataset:
    """Gives TrainSubset rows the sample_id prefix of another dataset; the image conversion stays in TrainSubset.

    A plain map-style dataset (DataLoader needs only __len__ and __getitem__), so this module never imports torch.
    """

    def __init__(self, base, prefix):
        self.base, self.prefix = base, prefix

    def __len__(self):
        return len(self.base)

    def __getitem__(self, item):
        image, label, sample_id = self.base[item]
        head, _, index = sample_id.partition(":")
        if head != "cifar10_train":
            raise ExportError(f"unexpected TrainSubset sample_id {sample_id}")
        return image, label, f"{self.prefix}:{index}"


def _ml():
    """torch, numpy and cifar_project, imported only when a subcommand runs (scripts/prefreeze_pilot.py:63-66)."""
    try:
        import numpy
        import torch
        from torch.utils.data import DataLoader
        from cifar_project import common, data, predict, train
    except ImportError as exc:
        raise ExportError(f'cannot import the training code ({exc}); run from the clone root with PYTHONPATH="$PWD/src"') from exc
    return SimpleNamespace(np=numpy, torch=torch, DataLoader=DataLoader, common=common, data=data, predict=predict,
                           train=train)


def read_test_files(test_root, contract):
    """T1, T2: the three files are regular files whose sha256 equals the contract; all checked, none deserialized."""
    paths = {key: Path(test_root) / relpath for key, relpath in TEST_FILES.items()}
    for path in paths.values():
        if not path.is_file():
            raise ExportError(f"missing test file: {path}")
    payloads, files = {}, {}
    for key, path in paths.items():
        payload = path.read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        if sha != contract[TEST_FILE_DATASETS[key]]["files_sha256"][key]:
            raise ExportError(f"{key} sha256 differs from the data contract")
        payloads[key] = payload
        files[key] = {"path": path.resolve().as_posix(), "bytes": len(payload), "sha256": sha}
    return payloads, files


def test_images(payloads, ml):
    """T3, T4: uint8 NCHW images of both test sets. Only the data of test_batch is kept; the v6 labels stay bytes."""
    count = stats.DATASET_COUNTS["cifar10_test"]
    # One expression: the unpickled batch is never bound, so its labels, filenames and batch_label are never reached.
    data = ml.np.asarray(pickle.loads(payloads["test_batch"], encoding="latin1")["data"])
    if data.shape != (count, 3072) or data.dtype != ml.np.uint8:
        raise ExportError(f"cifar10_test data must be ({count}, 3072) uint8, got {data.shape} {data.dtype}")
    count_v6 = stats.DATASET_COUNTS["cifar10_1_v6"]
    array = ml.np.load(io.BytesIO(payloads["cifar10.1_v6_data.npy"]), allow_pickle=False)
    if array.shape != (count_v6, 32, 32, 3) or array.dtype != ml.np.uint8:
        raise ExportError(f"cifar10_1_v6 data must be ({count_v6}, 32, 32, 3) uint8, got {array.shape} {array.dtype}")
    return {"cifar10_test": data.reshape(count, 3, 32, 32),
            "cifar10_1_v6": ml.np.ascontiguousarray(array.transpose(0, 3, 1, 2))}


def _test_labels(payload, encoding):
    # data.py:51 decodes official batches with latin1, author_score.py:69 with bytes.
    if encoding == "latin1":
        return list(pickle.loads(payload, encoding="latin1")["labels"])
    return list(pickle.loads(payload, encoding="bytes")[b"labels"])


def _v6_labels(payload, count, ml):
    array = ml.np.load(io.BytesIO(payload), allow_pickle=False)
    if array.shape != (count,) or array.dtype.kind not in "iu":
        raise ExportError(f"cifar10_1_v6 labels must have shape ({count},) and an integer dtype")
    return array.tolist()


def read_labels(payloads, ml):
    """G1-G4, only after unseal: both label lists, checked and hashed against the registered label hashs."""
    latin1 = _test_labels(payloads["test_batch"], "latin1")
    if latin1 != _test_labels(payloads["test_batch"], "bytes"):
        raise ExportError("test_batch labels differ between latin1 and bytes decoding")
    labels = {"cifar10_test": latin1,
              "cifar10_1_v6": _v6_labels(payloads["cifar10.1_v6_labels.npy"], stats.DATASET_COUNTS["cifar10_1_v6"], ml)}
    for dataset, values in labels.items():
        check_labels(values, dataset)
    hashes = {dataset: label_order_sha256(values) for dataset, values in labels.items()}
    # Both are compared before any file of G5 is written.
    for dataset, value in hashes.items():
        if value != EXPECTED_LABEL_ORDER_SHA256[dataset]:
            raise ExportError(f"{dataset} label order sha256 {value} differs from the registered label hash "
                              f"{EXPECTED_LABEL_ORDER_SHA256[dataset]}; no prediction written")
    return labels, hashes


def predict_dataset(ml, model, checkpoint, images, labels, dataset, device):
    """I1, I2: predict_rows over one test set in original row order."""
    count = stats.DATASET_COUNTS[dataset]
    loader = ml.DataLoader(PrefixedDataset(ml.data.TrainSubset(images, labels, list(range(count))), dataset),
                           batch_size=checkpoint["config"]["batch_size"], shuffle=False)
    return ml.predict.predict_rows(model, loader, device, checkpoint["run_id"])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    ml = _ml()
    root = ml.common.ROOT
    manifest = json.loads((root / "configs/experiment_manifest.json").read_bytes())
    ml.train.verify_frozen_source(manifest["frozen_commit"])
    plans = manifest["runs"]
    checkpoints = {p["run_id"]: root / "artifacts/formal" / p["run_id"] / f"attempt-{args.attempt}/checkpoint.pt" for p in plans}
    if not all(path.is_file() for path in checkpoints.values()):
        parser.error("all 20 selected local checkpoints must exist before opening the test sets")
    contract = json.loads((root / "configs/data_contract.json").read_bytes())
    payloads, _ = read_test_files(args.data_root, contract)
    images = test_images(payloads, ml)
    labels, _ = read_labels(payloads, ml)
    rows = []
    ml.torch.set_num_threads(2)
    ml.common.seed_everything(0)
    ml.torch.backends.cuda.matmul.allow_tf32 = False
    ml.torch.backends.cudnn.allow_tf32 = False
    ml.torch.set_float32_matmul_precision("highest")
    device = ml.common.resolve_device("cuda")
    for plan in plans:
        run_id = plan["run_id"]
        model, checkpoint = ml.predict.load_checkpoint(checkpoints[run_id], device)
        if checkpoint["run_id"] != run_id or checkpoint["config"] != json.loads((root / plan["config_ref"]).read_bytes()):
            raise ValueError(f"checkpoint identity differs from manifest for {run_id}")
        for dataset in stats.DATASET_COUNTS:
            scored = predict_dataset(ml, model, checkpoint, images[dataset], labels[dataset], dataset, device)
            predictions, _, _ = convert_rows(scored, run_id, dataset)
            rows.extend(predictions)
    result = analysis.resample(rows, formal=True)
    result["evidence"] = {"source": "independent local retraining", "checkpoint_sha256": {rid: ml.common.file_hash(path) for rid, path in checkpoints.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
