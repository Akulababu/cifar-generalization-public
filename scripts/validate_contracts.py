"""只读检查清单和记录契约；不导入训练库、不下载、不执行作业。"""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys

MODELS = {"small_cnn": "cnn", "resnet18": "r18"}
POLICIES = {"baseline": "base", "color_jitter": "jitter"}
DATASETS = {"cifar10_test": 10000, "cifar10_1_v6": 2000}
PRED_COLUMNS = ["run_id", "sample_id", "dataset", "true_label", "pred_label"] + [f"p{i}" for i in range(10)]
RUN_COLUMNS = ["run_id", "model", "policy", "seed", "paired_run_id", "owner_module", "reviewer_module", "purpose", "status", "config_ref"]
RECORD_FIELDS = ["run_id", "attempt", "status", "retry_of_attempt", "code_commit", "config_sha256", "data_sha256", "split_sha256", "initialization_sha256", "environment", "device", "precision", "hpc_job_id", "requested_resources", "started_at", "ended_at", "queue_seconds", "runtime_seconds", "checkpoint_selection", "log_ref", "checkpoint_ref", "checkpoint_sha256", "predictions", "test_unsealed_at", "error"]


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def hash_ok(value, length=64):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def timestamp(value, label):
    require(nonempty(value), f"{label} 缺少时间")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ContractError(f"{label} 不是 ISO 8601 时间") from exc
    require(parsed.utcoffset() is not None, f"{label} 必须含时区")
    return parsed


def validate_manifest(manifest, csv_rows):
    require(isinstance(manifest, dict) and manifest.get("schema_version") == 1, "manifest 版本或类型错误")
    scope = manifest.get("scope", {})
    require(isinstance(scope, dict), "scope须为对象")
    require(scope.get("models") == list(MODELS), "核心模型必须是 small_cnn/resnet18")
    require(scope.get("policies") == list(POLICIES), "核心政策必须是 baseline/color_jitter")
    require(scope.get("seeds") == list(range(5)), "核心 seed 必须为 0–4")
    require(scope.get("formal_training_count") == 20 and scope.get("main_baseline_count") == 10 and scope.get("supplement_count") == 10, "核心数量必须为 20=10+10")
    require(scope.get("eval_datasets") == list(DATASETS), "评价数据集错误")
    runs = manifest.get("runs")
    require(isinstance(runs, list) and len(runs) == 20, "核心必须有且仅有20行")
    expected = {(model, policy, seed) for model in MODELS for policy in POLICIES for seed in range(5)}
    seen, ids = set(), set()
    for run in runs:
        require(isinstance(run, dict) and set(run) == set(RUN_COLUMNS), "run 字段缺失或出现未知字段")
        key = (run["model"], run["policy"], run["seed"])
        require(type(run["seed"]) is int and key in expected, "run 条件不属于核心设计")
        require(key not in seen and run["run_id"] not in ids, "重复 run/条件")
        seen.add(key)
        ids.add(run["run_id"])
        model, policy, seed = key
        short = MODELS[model]
        require(run["run_id"] == f"cf-{short}-{POLICIES[policy]}-s{seed}", "run ID 与执行表映射不一致")
        other = "color_jitter" if policy == "baseline" else "baseline"
        require(run["paired_run_id"] == f"cf-{short}-{POLICIES[other]}-s{seed}", "paired_run_id 必须互指同模型同 seed 的另一政策")
        wanted = ("B", "C", "main_gap") if policy == "baseline" else ("C", "B", "supplement_color")
        require((run["owner_module"], run["reviewer_module"], run["purpose"]) == wanted, "负责人/复核人或主检验用途错配")
        require(run["status"] == "planned", "设计清单只存 planned；实际状态写运行记录")
        require(run["config_ref"] is None or nonempty(run["config_ref"]), "config_ref 必须为真实路径或 null")
    require(seen == expected, "漏失正式组合")
    require(isinstance(csv_rows, list) and len(csv_rows) == 20, "CSV行数不等于20")
    for run, row in zip(runs, csv_rows):
        require(list(row) == RUN_COLUMNS, "CSV列/顺序错误")
        normalized = {key: "" if value is None else str(value) for key, value in run.items()}
        require(row == normalized, f"JSON/CSV不一致：{run['run_id']}")
    status = manifest.get("freeze_status")
    require(status in {"draft", "approved"}, "freeze_status 非法")
    if status == "approved":
        require("A" in set(manifest.get("approved_by", [])), "正式冻结要有 A 的记录")
        require(hash_ok(manifest.get("frozen_commit"), 40), "冻结commit必须为真实40位hash")
        timestamp(manifest.get("frozen_at"), "frozen_at")
        require(all(nonempty(run["config_ref"]) for run in runs), "正式冻结前缺训练配置")
    else:
        require(not manifest.get("approved_by") and manifest.get("frozen_commit") is None and manifest.get("frozen_at") is None, "draft不能伪装已经批准冻结")
    return {run["run_id"]: run for run in runs}


def validate_data(data):
    require(isinstance(data, dict) and data.get("schema_version") == 1, "数据契约类型/版本错误")
    for name in ("cifar10_train", *DATASETS, "split", "preprocessing"):
        require(isinstance(data.get(name), dict), f"{name}须为对象")
    require(data.get("label_values") == list(range(10)) and data.get("image_shape") == [32, 32, 3], "类别或目标图像形状错误")
    require(data.get("cifar10_train", {}).get("sample_count") == 50000, "原train数量错误")
    for dataset, count in DATASETS.items():
        item = data.get(dataset, {})
        require(item.get("sample_count") == count and item.get("per_class") == count // 10 and item.get("id_prefix") == dataset, f"{dataset} 数量/类别/ID契约错误")
    require(data.get("cifar10_1_v6", {}).get("required_files") == ["cifar10.1_v6_data.npy", "cifar10.1_v6_labels.npy"], "v6文件名错误")
    split = data.get("split", {})
    require(split.get("source") == "cifar10_train" and split.get("stratified") is True, "划分不得使用test且必须分层")
    require(split.get("train_count") == 45000 and split.get("validation_count") == 5000, "train/validation必须为45k/5k")
    preprocessing = data.get("preprocessing", {})
    require(preprocessing.get("train_only_statistics") is True and preprocessing.get("test_deterministic") is True, "预处理统计/测试增强可能泄漏")
    for name in ("cifar10_train", *DATASETS):
        hashes = data[name].get("files_sha256")
        require(isinstance(hashes, dict) and all(nonempty(k) and hash_ok(v) for k, v in hashes.items()), f"{name} 文件hash非法")
    require(data.get("freeze_status") in {"draft", "approved"}, "数据冻结状态非法")
    if data["freeze_status"] == "approved":
        require(all(data[name]["files_sha256"] for name in ("cifar10_train", *DATASETS)), "已冻结数据缺文件hash")
        require(set(data["cifar10_1_v6"]["files_sha256"]) == set(data["cifar10_1_v6"]["required_files"]), "v6每个文件须有hash")
        require(type(split.get("seed")) is int and nonempty(split.get("indices_ref")) and hash_ok(split.get("indices_sha256")), "已冻结划分缺索引/seed/hash")
        require(nonempty(preprocessing.get("statistics_ref")) and hash_ok(preprocessing.get("statistics_sha256")), "已冻结预处理缺统计证据")
        require("D" in set(data.get("verified_by", [])), "数据要有 D 的核验记录")


def validate_prediction_schema(schema):
    require(isinstance(schema, dict) and isinstance(schema.get("properties"), dict), "预测schema及properties须为对象")
    require(schema.get("csv_columns") == PRED_COLUMNS and schema.get("required") == PRED_COLUMNS, "预测字段或顺序错误")
    require(set(schema.get("properties", {})) == set(PRED_COLUMNS), "预测schema properties与列不一致")
    require(schema.get("additionalProperties") is False and schema.get("type") == "object", "预测schema允许未知列")
    require(schema.get("expected_rows") == DATASETS and schema.get("argmax_tie_rule") == "lowest_index", "预测计数/argmax规则错误")
    require(schema.get("probability_sum_tolerance") == 1e-5, "预测概率容差被改变，需重新审定")
    for name in ("true_label", "pred_label"):
        require(schema["properties"][name] == {"type": "integer", "minimum": 0, "maximum": 9}, "标签域错误")
    for name in [f"p{i}" for i in range(10)]:
        require(schema["properties"][name] == {"type": "number", "minimum": 0, "maximum": 1}, "概率域错误")


def validate_records(records, manifest, contract):
    require(isinstance(contract, dict), "记录契约须为对象")
    require(contract.get("schema_version") == 1 and contract.get("required_fields") == RECORD_FIELDS, "记录契约字段被改变")
    require(contract.get("statuses") == ["submitted", "running", "failed", "completed"] and contract.get("completed_prediction_datasets") == list(DATASETS), "记录状态或预测集错误")
    require(isinstance(records, list), "运行记录须为数组")
    if not records:
        return
    require(manifest["freeze_status"] == "approved", "正式运行记录不能早于协议批准")
    frozen = timestamp(manifest["frozen_at"], "frozen_at")
    run_ids = {run["run_id"] for run in manifest["runs"]}
    seen = {}
    for record in records:
        require(isinstance(record, dict) and set(record) == set(RECORD_FIELDS), "运行记录缺字段/有未知字段")
        run_id, attempt = record["run_id"], record["attempt"]
        require(run_id in run_ids and type(attempt) is int and attempt >= 1, "未知run或attempt非法")
        key = (run_id, attempt)
        require(key not in seen, "重复run/attempt")
        previous = record["retry_of_attempt"]
        if attempt == 1:
            require(previous is None, "首个attempt不应关联重跑")
        else:
            require(previous == attempt - 1 and seen.get((run_id, previous), {}).get("status") == "failed", "重跑只能关联紧邻已失败attempt；不得择优重跑")
        require(record["status"] in contract["statuses"], "运行状态非法")
        require(hash_ok(record["code_commit"], 40), "缺真实代码commit")
        for field in ("config_sha256", "data_sha256", "split_sha256", "initialization_sha256"):
            require(hash_ok(record[field]), f"缺真实 {field}")
        for field in ("environment", "device", "precision", "hpc_job_id"):
            require(nonempty(record[field]), f"缺 {field}")
        require(isinstance(record["requested_resources"], dict) and bool(record["requested_resources"]), "缺请求资源")
        for field in ("queue_seconds", "runtime_seconds"):
            value = record[field]
            require(value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0), f"{field}非法")
        start = timestamp(record["started_at"], "started_at") if record["started_at"] is not None else None
        end = timestamp(record["ended_at"], "ended_at") if record["ended_at"] is not None else None
        require(start is None or start >= frozen, "正式运行时间早于冻结")
        if end is not None:
            if start is not None:
                require(end >= start, "结束时间早于开始")
            else:
                require(record["status"] == "failed" and end >= frozen, "仅排队中失败可无开始时间且结束不得早于冻结")
                require(record["runtime_seconds"] is None, "未开始的失败不能伪填运行时长")
        if record["status"] in {"running", "completed"}:
            require(start is not None, "运行/完成状态缺开始时间")
        if record["status"] == "failed":
            require(nonempty(record["error"]) and nonempty(record["log_ref"]), "失败记录缺错误和日志")
        if record["status"] == "completed":
            require(end is not None and record["error"] is None, "完成状态缺结束时间或仍有错误")
            require(all(nonempty(record[field]) for field in ("checkpoint_selection", "log_ref", "checkpoint_ref")), "完成记录缺选checkpoint证据或产物")
            require(hash_ok(record["checkpoint_sha256"]), "完成记录缺checkpoint hash")
            require(record["runtime_seconds"] is not None and record["queue_seconds"] is not None, "完成记录缺运行/队列计时")
            require(timestamp(record["test_unsealed_at"], "test_unsealed_at") >= frozen, "test揭晓早于冻结")
            predictions = record["predictions"]
            require(isinstance(predictions, list) and len(predictions) == 2, "完成记录必须有旧/新两份预测")
            require(all(isinstance(item, dict) for item in predictions), "预测索引须为对象")
            require({item.get("dataset") for item in predictions} == set(DATASETS), "预测数据集漏失/重复")
            for item in predictions:
                require(set(item) == {"dataset", "storage_ref", "sha256", "sample_count"}, "预测索引字段错误")
                require(nonempty(item["storage_ref"]) and hash_ok(item["sha256"]) and item["sample_count"] == DATASETS[item["dataset"]], "预测位置/hash/数量错误")
        else:
            require(record["checkpoint_ref"] is None and record["checkpoint_sha256"] is None and record["predictions"] == [], "未完成记录不应伪填正式产物；部分日志可记录")
        seen[key] = record


def validate_predictions(rows, run_id, dataset, schema):
    require(dataset in DATASETS, "未知评价数据集")
    count = DATASETS[dataset]
    seen, class_counts = set(), [0] * 10
    for row_number, row in enumerate(rows, start=2):
        require(list(row) == PRED_COLUMNS and None not in row.values(), f"预测CSV第{row_number}行字段错误")
        require(row["run_id"] == run_id and row["dataset"] == dataset, "预测run/dataset混用")
        sample_id = row["sample_id"]
        require(sample_id.startswith(dataset + ":") and sample_id not in seen, "预测sample ID域错误或重复")
        suffix = sample_id[len(dataset) + 1:]
        require(suffix.isdigit() and str(int(suffix)) == suffix and 0 <= int(suffix) < count, "预测ID不在已登记原始行范围")
        seen.add(sample_id)
        try:
            truth, predicted = int(row["true_label"]), int(row["pred_label"])
            probabilities = [float(row[f"p{i}"]) for i in range(10)]
        except (TypeError, ValueError) as exc:
            raise ContractError("标签/概率格式非法") from exc
        require(0 <= truth < 10 and 0 <= predicted < 10, "预测标签超出0–9")
        require(all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities), "概率非有限或超出0–1")
        require(abs(sum(probabilities) - 1) <= schema["probability_sum_tolerance"], "概率和不为1；可能误用logits")
        require(predicted == max(range(10), key=probabilities.__getitem__), "pred_label与概率argmax不一致")
        class_counts[truth] += 1
    require(len(seen) == count, f"预测须覆盖{count}个不同sample ID")
    require(class_counts == [count // 10] * 10, "测试集标签计数不符合类别平衡契约")


def validate_csv_header(reader, columns):
    require(reader.fieldnames == columns, "CSV表头列缺失/重复/顺序错误")


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def check_repository(root):
    manifest = read_json(root / "configs/experiment_manifest.json")
    with (root / "configs/experiment_manifest.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        validate_csv_header(reader, RUN_COLUMNS)
        rows = list(reader)
    run_map = validate_manifest(manifest, rows)
    data = read_json(root / "configs/data_contract.json")
    validate_data(data)
    schema = read_json(root / "configs/prediction_schema.json")
    validate_prediction_schema(schema)
    validate_records(read_json(root / "results/run_records.json"), manifest, read_json(root / "configs/run_record_contract.json"))
    if manifest["freeze_status"] == "approved":
        require(data["freeze_status"] == "approved", "正式协议批准但数据仍未验收")
        for run in manifest["runs"]:
            require(not Path(run["config_ref"]).is_absolute(), "config_ref须为仓库内相对路径")
            target = (root / run["config_ref"]).resolve()
            require(target.is_relative_to(root.resolve()) and target.is_file(), "配置必须是仓库内已存在文件")
    return run_map, schema, manifest["freeze_status"]


def main():
    # Windows redirected streams may default to cp1252; retain readable errors.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--dataset", choices=list(DATASETS))
    args = parser.parse_args()
    try:
        run_map, schema, status = check_repository(args.root)
        if args.predictions:
            require(args.run_id in run_map and args.dataset is not None, "预测检查需有效 --run-id 和 --dataset")
            with args.predictions.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                validate_csv_header(reader, PRED_COLUMNS)
                validate_predictions(reader, args.run_id, args.dataset, schema)
        else:
            require(args.run_id is None and args.dataset is None, "run/dataset参数需与--predictions一起使用")
    except (ContractError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Contract check failed: {exc}", file=sys.stderr)
        return 1
    print(f"Contract check passed: 20 planned runs = 10 baseline + 10 color supplement; freeze_status={status}. No experiments performed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
