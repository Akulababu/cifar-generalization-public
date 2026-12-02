"""Recompute the registered probit residuals from the frozen saved-prediction analysis.
Run with python -I scripts/recht_residuals.py results/analysis/formal_saved_prediction_analysis.json.
"""
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", newline="\n")


def stop(where, want, got):
    print("停在 " + where + " | 应得 " + repr(want) + " | 实际 " + repr(got) + " | " + sys.version)
    sys.exit(1)


def need(cond, where, want, got):
    if not cond:
        stop(where, want, got)


try:
    path = Path(sys.argv[1])
    raw = path.read_bytes()  # read once; the hash and the parse both use these bytes
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    kind, mode = data["kind"], data["summary"]["mode"]
    ev = data["evidence"]
    runs, groups, pdeltas = data["summary"]["runs"], data["summary"]["groups"], data["summary"]["paired_deltas"]
    index_sha, count = ev["index_sha256"], ev["verified_prediction_count"]
except Exception as exc:  # any missing key or bad JSON stops here
    stop("输入 2", "可解析且有所需键", repr(exc))
need(kind == "formal_saved_prediction_analysis", "输入 2", "formal_saved_prediction_analysis", kind)
need(mode == "formal", "输入 2", "formal", mode)
need(index_sha == "401dfa7233630962f6238c43a97c9a093fdb5990ce0813c713b1991d8f3d8e76", "输入 2",
     "401dfa7233630962f6238c43a97c9a093fdb5990ce0813c713b1991d8f3d8e76", index_sha)
need(count == 40, "输入 2", 40, count)

MODELS, POLICIES, SEEDS = ("cnn", "r18"), ("base", "jitter"), range(5)
expected = {f"cf-{m}-{p}-s{s}" for m in MODELS for p in POLICIES for s in SEEDS}
need(set(runs) == expected, "输入 3", sorted(expected), sorted(runs))
for rid in sorted(expected):
    try:
        run, g = runs[rid], groups[rid]
        x, y = run["old_accuracy"], run["new_accuracy"]
    except Exception as exc:
        stop("输入 3 " + rid, "有 old_accuracy、new_accuracy 和 groups", repr(exc))
    need(g == {"cifar10_test": 10000, "cifar10_1_v6": 2000}, "输入 3 " + rid, {"cifar10_test": 10000, "cifar10_1_v6": 2000}, g)
    for name, val, n in (("x", x, 10000), ("y", y, 2000)):
        need(type(val) is float and 0.0 < val < 1.0, "输入 3 " + rid + " " + name, "0 和 1 之间的浮点数", val)
        need(round(val * n) / n == val, "输入 3 " + rid + " " + name, "k/" + str(n), val)

a = float("-0.3811420563302923")
b = float("0.9496302343455397")
probit = statistics.NormalDist().inv_cdf


def residual(run):
    x = run["old_accuracy"]
    y = run["new_accuracy"]
    u = probit(x)
    v = probit(y)
    return v - (a + b * u)


t1 = residual({"old_accuracy": 0.9, "new_accuracy": 0.8})
t2 = residual({"old_accuracy": 0.9123, "new_accuracy": 0.8115})
need(abs(t1 - 0.005763176389194213) <= 1e-14, "计算 1", 0.005763176389194213, t1)
need(abs(t2 - -0.02222185987186398) <= 1e-14, "计算 1", -0.02222185987186398, t2)

r = {rid: residual(runs[rid]) for rid in expected}
grp = {}
for m in MODELS:
    for p in POLICIES:
        vals = [r[f"cf-{m}-{p}-s{s}"] for s in SEEDS]
        grp[m + "-" + p] = (vals, statistics.mean(vals), statistics.stdev(vals))
pair = {}
for m in MODELS:
    ds = []
    for s in SEEDS:
        jid, bid = f"cf-{m}-jitter-s{s}", f"cf-{m}-base-s{s}"
        ds.append(r[jid] - r[bid])
    pair[m] = (ds, statistics.mean(ds), statistics.stdev(ds))

# 计算 5: mean and SD again by definition with math.fsum
for name, (vals, mu, sd) in list(grp.items()) + [("pair " + k, v) for k, v in pair.items()]:
    n = len(vals)
    m2 = math.fsum(vals) / n
    sd2 = math.sqrt(math.fsum((v - m2) ** 2 for v in vals) / (n - 1))
    need(n == 5 and abs(mu - m2) <= 1e-12 and abs(sd - sd2) <= 1e-12, "计算 5 " + name, (m2, sd2), (mu, sd))

# 计算 6: rebuild every run_id literally, recompute, compare with ==
for mdl in ["cnn", "r18"]:
    for pol in ["base", "jitter"]:
        again = []
        for sd_ in [0, 1, 2, 3, 4]:
            rid2 = "cf-" + mdl + "-" + pol + "-s" + str(sd_)
            val2 = residual(runs[rid2])
            need(r[rid2] == val2, "计算 6 " + rid2, val2, r[rid2])
            again.append(val2)
        need(grp[mdl + "-" + pol][0] == again, "计算 6 group " + mdl + "-" + pol, again, grp[mdl + "-" + pol][0])
    dl = [residual(runs["cf-" + mdl + "-jitter-s" + str(k)]) - residual(runs["cf-" + mdl + "-base-s" + str(k)])
          for k in [0, 1, 2, 3, 4]]
    need(pair[mdl][0] == dl, "计算 6 pair " + mdl, dl, pair[mdl][0])

# 计算 7: paired raw deltas against summary.paired_deltas
for mdl in ["cnn", "r18"]:
    for k in [0, 1, 2, 3, 4]:
        j, bb = runs["cf-" + mdl + "-jitter-s" + str(k)], runs["cf-" + mdl + "-base-s" + str(k)]
        key = mdl + "-s" + str(k)
        try:
            pd_old = pdeltas[key]["delta_old_jitter_minus_baseline"]
            pd_new = pdeltas[key]["delta_new_jitter_minus_baseline"]
        except Exception as exc:
            stop("计算 7 " + key, "paired_deltas 里有这一项", repr(exc))
        need(j["old_accuracy"] - bb["old_accuracy"] == pd_old, "计算 7 " + key + " old", pd_old, j["old_accuracy"] - bb["old_accuracy"])
        need(j["new_accuracy"] - bb["new_accuracy"] == pd_new, "计算 7 " + key + " new", pd_new, j["new_accuracy"] - bb["new_accuracy"])

# 计算 8: build the lines, parse them back, compare, then print
lines = [sys.version, "input " + path.name + " sha256 " + digest, "evidence.index_sha256 " + index_sha,
         "a " + repr(a) + " b " + repr(b), "trial " + repr(t1) + " " + repr(t2)]
res_lines = ["residual " + rid + " " + repr(float(r[rid])) for rid in sorted(expected)]
grp_lines = ["group " + g + " n=" + str(len(grp[g][0])) + " mean=" + repr(float(grp[g][1])) + " sd=" + repr(float(grp[g][2]))
             for g in ["cnn-base", "cnn-jitter", "r18-base", "r18-jitter"]]
pair_lines = ["pair " + m + " n=" + str(len(pair[m][0])) + " mean=" + repr(float(pair[m][1])) + " sd=" + repr(float(pair[m][2]))
              for m in ["cnn", "r18"]]
need(len(res_lines) == 20 and len(grp_lines) == 4 and len(pair_lines) == 2, "计算 8", (20, 4, 2),
     (len(res_lines), len(grp_lines), len(pair_lines)))
order = sorted(["cf-" + mm + "-" + pp + "-s" + str(k) for mm in ["cnn", "r18"] for pp in ["base", "jitter"] for k in range(5)])
try:
    for line, want_rid in zip(res_lines, order):
        lab, rid, txt = line.split(" ")
        need(lab == "residual" and rid == want_rid and float(txt) == r[rid], "计算 8 " + want_rid, r[want_rid], line)
    for line, g in zip(grp_lines, ["cnn-base", "cnn-jitter", "r18-base", "r18-jitter"]):
        lab, name, n_t, m_t, s_t = line.split(" ")
        need(lab == "group" and name == g and n_t.startswith("n=") and m_t.startswith("mean=") and s_t.startswith("sd=")
             and int(n_t[2:]) == 5 and float(m_t[5:]) == grp[g][1] and float(s_t[3:]) == grp[g][2],
             "计算 8 group " + g, grp[g][1:], line)
    for line, m in zip(pair_lines, ["cnn", "r18"]):
        lab, name, n_t, m_t, s_t = line.split(" ")
        need(lab == "pair" and name == m and n_t.startswith("n=") and m_t.startswith("mean=") and s_t.startswith("sd=")
             and int(n_t[2:]) == 5 and float(m_t[5:]) == pair[m][1] and float(s_t[3:]) == pair[m][2],
             "计算 8 pair " + m, pair[m][1:], line)
except ValueError as exc:  # a line that does not split or parse as built
    stop("计算 8", "能按格式拆开的结果行", repr(exc))
for line in lines + res_lines + grp_lines + pair_lines:
    print(line)
print("核对全过")
