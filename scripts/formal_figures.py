"""Rebuild the frozen report tables and figures from aggregate results and author-model counts."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import statistics
from pathlib import Path

MODELS = ("cnn", "r18")
POLICIES = ("base", "jitter")
SEEDS = (0, 1, 2, 3, 4)
GROUPS = tuple(m + "-" + p for m in MODELS for p in POLICIES)
MODEL_NAME = {"cnn": "Small CNN", "r18": "ResNet-18"}
POLICY_NAME = {"base": "baseline", "jitter": "ColorJitter"}
# Registered fit to the 30 public author models.
FIT_A = float("-0.3811420563302923")
FIT_B = float("0.9496302343455397")
COLOR = {"cnn": "#2a78d6", "r18": "#eb6834"}  # categorical slots 1 and 2
AUTHOR_COLOR, FIT_COLOR, DIAG_COLOR, INK = "#b5b4ae", "#52514e", "#c3c2b7", "#0b0b0b"
MARKER = {"base": "o", "jitter": "^"}


class FigureError(Exception):
    pass


def need(cond, message):
    if not cond:
        raise FigureError(message)


def run_id(model, policy, seed):
    return "cf-" + model + "-" + policy + "-s" + str(seed)


def load_analysis(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    need(data.get("kind") == "formal_saved_prediction_analysis", "analysis: wrong kind")
    need(data["summary"]["mode"] == "formal", "analysis: not formal mode")
    need(data["evidence"]["verified_prediction_count"] == 40, "analysis: expected 40 verified predictions")
    want = {run_id(m, p, s) for m in MODELS for p in POLICIES for s in SEEDS}
    need(set(data["summary"]["runs"]) == want, "analysis: run ids differ from the 20 planned runs")
    return data, hashlib.sha256(raw).hexdigest()


def load_residuals(path, analysis_sha):
    lines = path.read_text(encoding="utf-8").splitlines()
    need(len(lines) == 32 and lines[-1] == "核对全过", "residuals: not the 32-line output ending with 核对全过")
    # Line 2 is "input <file name> sha256 <sha>"; only the hash has to match, the file may have any name.
    need(lines[1].startswith("input ") and lines[1].endswith(" sha256 " + analysis_sha),
         "residuals: computed from different analysis bytes")
    need(lines[3] == "a " + repr(FIT_A) + " b " + repr(FIT_B), "residuals: different fit coefficients")
    per_run, group, pair = {}, {}, {}
    for line in lines[5:-1]:
        parts = line.split(" ")
        if parts[0] == "residual" and len(parts) == 3:
            per_run[parts[1]] = float(parts[2])
        elif parts[0] in ("group", "pair") and len(parts) == 5:
            stats = {k: v for k, v in (x.split("=") for x in parts[2:])}
            entry = {"n": int(stats["n"]), "mean": float(stats["mean"]), "sd": float(stats["sd"])}
            (group if parts[0] == "group" else pair)[parts[1]] = entry
        else:
            raise FigureError("residuals: unexpected line " + line[:40])
    want = {run_id(m, p, s) for m in MODELS for p in POLICIES for s in SEEDS}
    need(set(per_run) == want and set(group) == set(GROUPS) and set(pair) == set(MODELS), "residuals: incomplete")
    # The six registered lines must follow from the 20 per-run residuals.
    for name, entry in list(group.items()) + list(pair.items()):
        if name in MODELS:
            vals = [per_run[run_id(name, "jitter", s)] - per_run[run_id(name, "base", s)] for s in SEEDS]
        else:
            m, p = name.split("-")
            vals = [per_run[run_id(m, p, s)] for s in SEEDS]
        need(entry["n"] == 5 and abs(entry["mean"] - statistics.mean(vals)) <= 1e-12
             and abs(entry["sd"] - statistics.stdev(vals)) <= 1e-12, "residuals: summary line " + name)
    return per_run, group, pair


def load_authors(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    need(len(rows) == 30 and len({r["model"] for r in rows}) == 30, "authors: expected 30 distinct models")
    pts = []
    for row in rows:
        n_old, n_new = int(row["n_old"]), int(row["n_new"])
        need((n_old, n_new) == (10000, 2000), "authors: wrong denominator")
        pts.append((int(row["correct_old"]) / n_old, int(row["correct_new"]) / n_new))
    pts.sort()
    # The coefficients must be the least-squares line of probit(v6) on probit(old) over these 30 models.
    probit = statistics.NormalDist().inv_cdf
    u = [probit(x) for x, _ in pts]
    v = [probit(y) for _, y in pts]
    mu, mv = math.fsum(u) / len(u), math.fsum(v) / len(v)
    b = math.fsum((x - mu) * (y - mv) for x, y in zip(u, v)) / math.fsum((x - mu) ** 2 for x in u)
    a = mv - b * mu
    need(abs(a - FIT_A) <= 1e-9 * abs(FIT_A) and abs(b - FIT_B) <= 1e-9 * abs(FIT_B),
         "authors: refit (%r, %r) differs from the registered coefficients" % (a, b))
    return pts


def interval(data, key):
    lo, hi = data["finite_image_intervals"][key]
    need(lo <= hi, "interval " + key + " is reversed")
    return lo, hi


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(header)
        for row in rows:
            out.writerow([repr(x) if isinstance(x, float) else x for x in row])


def pp(x):
    return "%.2f" % (100 * x)


def md_minus(text):
    # A minus sign in front of a number, for the Markdown tables (names such as ResNet-18 are not passed here).
    return text.replace("-", "−")


def tex_minus(text):
    return text.replace("-", "$-$")


def build_rows(data, res_run, res_group, res_pair):
    runs, pdel = data["summary"]["runs"], data["summary"]["paired_deltas"]
    cond, pol = data["seed_variation"]["conditions"], data["seed_variation"]["policy_pairs"]
    matched = data["matched_old_subsampling"]
    run_rows = []
    for m in MODELS:
        for p in POLICIES:
            for s in SEEDS:
                rid = run_id(m, p, s)
                r = runs[rid]
                need(r["gap_old_minus_new"] == r["old_accuracy"] - r["new_accuracy"], rid + ": gap is not old - new")
                mg = matched["runs"][rid + "/gap"]
                run_rows.append([rid, m, p, s, r["old_accuracy"], r["new_accuracy"], r["gap_old_minus_new"],
                                 *interval(data, rid + "/cifar10_test"), *interval(data, rid + "/cifar10_1_v6"),
                                 *interval(data, rid + "/gap"), mg["mean"], mg["sample_sd"], *mg["central_95_range"],
                                 res_run[rid]])
    group_rows = []
    for g in GROUPS:
        m, p = g.split("-")
        c = cond[g]
        vals = [runs[run_id(m, p, s)] for s in SEEDS]
        for key in ("old_accuracy", "new_accuracy", "gap_old_minus_new"):
            need(c[key]["n"] == 5, g + ": n is not 5")
            want = [v[key] for v in vals]
            need(abs(c[key]["mean"] - statistics.mean(want)) <= 1e-12, g + ": mean " + key)
            need(abs(c[key]["sample_sd"] - statistics.stdev(want)) <= 1e-12, g + ": sd " + key)
        group_rows.append([g, m, p, 5, c["old_accuracy"]["mean"], c["old_accuracy"]["sample_sd"],
                           c["new_accuracy"]["mean"], c["new_accuracy"]["sample_sd"],
                           c["gap_old_minus_new"]["mean"], c["gap_old_minus_new"]["sample_sd"],
                           *interval(data, "mean-" + g + "/cifar10_test"), *interval(data, "mean-" + g + "/cifar10_1_v6"),
                           *interval(data, "mean-" + g + "/gap"), res_group[g]["mean"], res_group[g]["sd"]])
    pair_rows, seed_rows = [], []
    names = (("delta_old_jitter_minus_baseline", "delta_old"), ("delta_new_jitter_minus_baseline", "delta_new"),
             ("delta_gap", "delta_gap"))
    for m in MODELS:
        c = pol[m]
        for full, short in names:
            want = [pdel[m + "-s" + str(s)][full] for s in SEEDS]
            need(c[full]["n"] == 5 and abs(c[full]["mean"] - statistics.mean(want)) <= 1e-12
                 and abs(c[full]["sample_sd"] - statistics.stdev(want)) <= 1e-12, m + ": paired " + full)
        pair_rows.append([m, 5] + [c[f][k] for f, _ in names for k in ("mean", "sample_sd")]
                         + [x for _, s in names for x in interval(data, "mean-" + m + "-paired/" + s)]
                         + [res_pair[m]["mean"], res_pair[m]["sd"]])
        for s in SEEDS:
            key = m + "-s" + str(s)
            d = pdel[key]
            jr, br = runs[run_id(m, "jitter", s)], runs[run_id(m, "base", s)]
            need(d["delta_old_jitter_minus_baseline"] == jr["old_accuracy"] - br["old_accuracy"], key + ": delta old")
            need(d["delta_new_jitter_minus_baseline"] == jr["new_accuracy"] - br["new_accuracy"], key + ": delta new")
            need(abs(d["delta_gap"] - (d["delta_old_jitter_minus_baseline"] - d["delta_new_jitter_minus_baseline"])) <= 1e-15,
                 key + ": delta gap")
            mg = matched["paired_delta_gap"][key]
            seed_rows.append([m, s] + [d[f] for f, _ in names]
                             + [x for _, short in names for x in interval(data, key + "/" + short)]
                             + [mg["mean"], mg["sample_sd"], *mg["central_95_range"],
                                res_run[run_id(m, "jitter", s)] - res_run[run_id(m, "base", s)]])
    return run_rows, group_rows, pair_rows, seed_rows


MC_NOTE = ("Interval endpoints carry Monte Carlo error of up to about 0.3 percentage points (1,000 resamples).")
CAPTION_1 = ("Table 1. Accuracy on CIFAR-10 test (old, 10,000 images) and CIFAR-10.1 v6 (new, 2,000 images) in %, and "
             "the gap old minus new in percentage points. Mean ± sample SD over 5 training seeds (seed-to-seed variation "
             "only). Gap interval: 95% finite-image interval of the 5-seed mean gap (class-stratified bootstrap over test "
             "images, conditional on the saved checkpoints; it does not include seed variation). " + MC_NOTE)
CAPTION_2 = ("Table 2. Paired difference ColorJitter minus baseline within the same model and seed (5 pairs per model), in "
             "percentage points. Mean ± sample SD over the 5 pairs. ΔGap = ΔOld − ΔNew = gap(ColorJitter) − gap(baseline). "
             "ΔGap interval: 95% finite-image interval of the mean ΔGap, conditional on the saved checkpoints. " + MC_NOTE)
CAPTION_3 = ("Table 3. Exploratory analysis, registered before the test sets were unsealed: signed residual "
             "r = probit(new) − (a + b · probit(old)) from the least-squares line on the probit scale fitted to the 30 "
             "models whose predictions Recht et al. released (a = −0.381, b = 0.950, coefficients at full precision in "
             "the repository). r > 0 means the CIFAR-10.1 accuracy lies above the fitted line at that CIFAR-10 accuracy. "
             "Mean ± sample SD over 5 seeds (rows 1 to 4) or over 5 pairs ColorJitter − baseline (rows 5 and 6). The "
             "Small CNN runs lie below the accuracy range of the 30 models (old accuracy 81.98% and above), so their "
             "residuals are measured against the extrapolated part of the line.")


def tables_text(group_rows, pair_rows):
    def pm(mean, sd):
        return pp(mean) + " ± " + pp(sd)

    def iv(lo, hi):
        return "[" + pp(lo) + ", " + pp(hi) + "]"

    def emit(name_cells, number_cells):
        md.append("| " + " | ".join(name_cells + [md_minus(c) for c in number_cells]) + " |")
        tex.append(" & ".join(name_cells + [tex_minus(c).replace(" ± ", " $\\pm$ ") for c in number_cells]) + " \\\\")

    md = [CAPTION_1, "", "| Model | Training | Old acc. | New acc. | Gap | Gap finite-image interval |",
          "|---|---|---|---|---|---|"]
    tex = ["% Needs \\usepackage{booktabs}. Captions are in the comment lines.", "% " + CAPTION_1,
           "\\begin{tabular}{llcccc}", "\\toprule",
           "Model & Training & Old acc. (\\%) & New acc. (\\%) & Gap (pp) & Gap finite-image 95\\% interval \\\\",
           "\\midrule"]
    for row in group_rows:
        _, m, p, _, om, osd, nm, nsd, gm, gsd, _, _, _, _, glo, ghi, _, _ = row
        emit([MODEL_NAME[m], POLICY_NAME[p]], [pm(om, osd), pm(nm, nsd), pm(gm, gsd), iv(glo, ghi)])
    tex += ["\\bottomrule", "\\end{tabular}", ""]
    md += ["", CAPTION_2, "", "| Model | ΔOld | ΔNew | ΔGap | ΔGap finite-image interval |", "|---|---|---|---|---|"]
    tex += ["% " + CAPTION_2, "\\begin{tabular}{lcccc}", "\\toprule",
            "Model & $\\Delta$Old (pp) & $\\Delta$New (pp) & $\\Delta$Gap (pp) & $\\Delta$Gap finite-image 95\\% interval \\\\",
            "\\midrule"]
    for row in pair_rows:
        m, _, dom, dosd, dnm, dnsd, dgm, dgsd, _, _, _, _, glo, ghi, _, _ = row
        emit([MODEL_NAME[m]], [pm(dom, dosd), pm(dnm, dnsd), pm(dgm, dgsd), iv(glo, ghi)])
    tex += ["\\bottomrule", "\\end{tabular}", ""]
    md += ["", CAPTION_3, "", "| Model | Training | Residual (probit units) |", "|---|---|---|"]
    tex += ["% " + CAPTION_3, "\\begin{tabular}{llc}", "\\toprule", "Model & Training & Residual (probit units) \\\\",
            "\\midrule"]
    third = [(MODEL_NAME[r[1]], POLICY_NAME[r[2]], r[16], r[17]) for r in group_rows]
    third += [(MODEL_NAME[r[0]], "ColorJitter minus baseline", r[14], r[15]) for r in pair_rows]
    for model, training, mean, sd in third:
        emit([model, training], ["%.3f ± %.3f" % (mean, sd)])
    tex += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(md) + "\n", "\n".join(tex)


CAPTIONS = """# Figure captions

fig_old_vs_new: (a) CIFAR-10.1 v6 accuracy against CIFAR-10 test accuracy for our 20 runs (Small CNN and ResNet-18,
baseline and ColorJitter, 5 seeds each) and for the 30 models whose predictions Recht et al. released (gray;
accuracies recomputed from those predictions). Solid line: least-squares fit on the probit scale to those 30 models,
mapped back to accuracy; dotted where it extrapolates outside their CIFAR-10 accuracy range. Dashed line: y = x.
(b) enlarges the region marked by the box in (a), where the ResNet-18 runs lie.

fig_gap: (a) Gap, CIFAR-10 test minus CIFAR-10.1 v6 accuracy in percentage points, for each run (small markers) and
the 5-seed mean with sample SD (large marker and bar). (b) Paired ΔGap, ColorJitter minus baseline within the same
model and seed, for each seed and the mean with sample SD. The bars show seed-to-seed variation only; the
finite-image intervals are in Tables 1 and 2.
"""


def figures(out, data, authors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": FIT_COLOR, "axes.labelcolor": INK,
                         "xtick.color": FIT_COLOR, "ytick.color": FIT_COLOR, "xtick.labelcolor": INK,
                         "ytick.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "pdf.fonttype": 42})
    runs = data["summary"]["runs"]
    probit, cdf = statistics.NormalDist().inv_cdf, statistics.NormalDist().cdf

    fig, (ax, az) = plt.subplots(1, 2, figsize=(6.2, 3.3), gridspec_kw={"width_ratios": [2.1, 1]})
    xs = [x for x, _ in authors] + [r["old_accuracy"] for r in runs.values()]
    ys = [y for _, y in authors] + [r["new_accuracy"] for r in runs.values()]
    lo, hi = min(xs + ys) - 0.02, min(max(xs + ys) + 0.02, 0.995)
    grid = [lo + (hi - lo) * i / 200 for i in range(201)]
    ax.plot([100 * g for g in grid], [100 * g for g in grid], ls="--", lw=0.8, color=DIAG_COLOR, zorder=1)
    # Solid only over the old-accuracy range of the 30 models the line was fitted to; dotted where it extrapolates.
    fit_lo, fit_hi = authors[0][0], authors[-1][0]
    inside = [fit_lo + (fit_hi - fit_lo) * i / 200 for i in range(201)]
    below = [lo + (fit_lo - lo) * i / 100 for i in range(101)]
    above = [fit_hi + (hi - fit_hi) * i / 100 for i in range(101)] if hi > fit_hi else []
    for seg, style in ((inside, "-"), (below, ":"), (above, ":")):
        if seg:
            ax.plot([100 * g for g in seg], [100 * cdf(FIT_A + FIT_B * probit(g)) for g in seg], ls=style, lw=1.2,
                    color=FIT_COLOR, zorder=2)
    ax.scatter([100 * x for x, _ in authors], [100 * y for _, y in authors], s=14, color=AUTHOR_COLOR, lw=0, zorder=3)
    for m in MODELS:
        for p in POLICIES:
            pts = [runs[run_id(m, p, s)] for s in SEEDS]
            ax.scatter([100 * r["old_accuracy"] for r in pts], [100 * r["new_accuracy"] for r in pts], s=30,
                       marker=MARKER[p], color=COLOR[m], edgecolors="white", linewidths=0.8, zorder=4)
    ax.set_xlim(100 * lo, 100 * hi)
    ax.set_ylim(100 * lo, 100 * hi)
    ax.set_xlabel("CIFAR-10 test accuracy (%)")
    ax.set_ylabel("CIFAR-10.1 v6 accuracy (%)")
    ax.grid(True, lw=0.4, color="#e8e7e3", zorder=0)
    handles = [Line2D([], [], ls="", marker="o", ms=4.5, color=AUTHOR_COLOR, label="Recht et al. released models (30)")]
    handles += [Line2D([], [], ls="", marker=MARKER[p], ms=5.5, color=COLOR[m], markeredgecolor="white",
                       label=MODEL_NAME[m] + ", " + POLICY_NAME[p] + " (5 seeds)") for m in MODELS for p in POLICIES]
    handles += [Line2D([], [], lw=1.2, color=FIT_COLOR, label="Probit fit to those 30 models"),
                Line2D([], [], ls=":", lw=1.2, color=FIT_COLOR, label="Same fit, extrapolated"),
                Line2D([], [], ls="--", lw=0.8, color=DIAG_COLOR, label="y = x")]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=6.8, labelcolor=INK)
    ax.set_title("(a) All runs", fontsize=7.5, color=INK, loc="left")
    # (b): the ResNet-18 runs sit among the author models; enlarge them so baseline and ColorJitter can be told apart.
    # A separate panel, so nothing in (a) is covered; the box in (a) marks the enlarged region.
    r18 = [runs[run_id("r18", p, s)] for p in POLICIES for s in SEEDS]
    x0, x1 = min(r["old_accuracy"] for r in r18) - 0.004, max(r["old_accuracy"] for r in r18) + 0.004
    y0, y1 = min(r["new_accuracy"] for r in r18) - 0.008, max(r["new_accuracy"] for r in r18) + 0.008
    ax.add_patch(Rectangle((100 * x0, 100 * y0), 100 * (x1 - x0), 100 * (y1 - y0), fill=False, lw=0.6,
                           edgecolor=FIT_COLOR, zorder=5))
    zoom = [x0 + (x1 - x0) * i / 50 for i in range(51)]
    az.plot([100 * g for g in zoom], [100 * cdf(FIT_A + FIT_B * probit(g)) for g in zoom], lw=1.2, color=FIT_COLOR, zorder=2)
    az.scatter([100 * x for x, _ in authors], [100 * y for _, y in authors], s=14, color=AUTHOR_COLOR, lw=0, zorder=3)
    for p in POLICIES:
        pts = [runs[run_id("r18", p, s)] for s in SEEDS]
        az.scatter([100 * r["old_accuracy"] for r in pts], [100 * r["new_accuracy"] for r in pts], s=30,
                   marker=MARKER[p], color=COLOR["r18"], edgecolors="white", linewidths=0.8, zorder=4)
    az.set_xlim(100 * x0, 100 * x1)
    az.set_ylim(100 * y0, 100 * y1)
    az.set_xlabel("CIFAR-10 test accuracy (%)")
    az.set_title("(b) ResNet-18 runs, enlarged", fontsize=7.5, color=INK, loc="left")
    az.grid(True, lw=0.4, color="#e8e7e3", zorder=0)
    fig.tight_layout()
    save(fig, out, "fig_old_vs_new")
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.5), gridspec_kw={"width_ratios": [2, 1]})
    cond, pol, pdel = data["seed_variation"]["conditions"], data["seed_variation"]["policy_pairs"], data["summary"]["paired_deltas"]
    for i, g in enumerate(GROUPS):
        m, p = g.split("-")
        vals = [100 * runs[run_id(m, p, s)]["gap_old_minus_new"] for s in SEEDS]
        a1.scatter([i - 0.22 + 0.06 * s for s in SEEDS], vals, s=12, marker=MARKER[p], color=COLOR[m], lw=0, alpha=0.85, zorder=3)
        c = cond[g]["gap_old_minus_new"]
        a1.errorbar([i + 0.18], [100 * c["mean"]], yerr=[100 * c["sample_sd"]], fmt=MARKER[p], ms=5.5, color=COLOR[m],
                    mec="white", mew=0.8, elinewidth=1.0, capsize=2.5, zorder=4)
    a1.set_xticks(range(len(GROUPS)))
    a1.set_xticklabels([MODEL_NAME[g.split("-")[0]] + "\n" + POLICY_NAME[g.split("-")[1]] for g in GROUPS])
    a1.set_ylabel("Gap, old − new (pp)")
    a1.set_title("(a) Gap per run; 5-seed mean ± SD", fontsize=7.5, color=INK, loc="left")
    a1.grid(True, axis="y", lw=0.4, color="#e8e7e3", zorder=0)
    for i, m in enumerate(MODELS):
        vals = [100 * pdel[m + "-s" + str(s)]["delta_gap"] for s in SEEDS]
        a2.scatter([i - 0.22 + 0.06 * s for s in SEEDS], vals, s=12, marker="D", color=COLOR[m], lw=0, alpha=0.85, zorder=3)
        c = pol[m]["delta_gap"]
        a2.errorbar([i + 0.18], [100 * c["mean"]], yerr=[100 * c["sample_sd"]], fmt="D", ms=5, color=COLOR[m],
                    mec="white", mew=0.8, elinewidth=1.0, capsize=2.5, zorder=4)
    a2.axhline(0, lw=0.8, color=FIT_COLOR, zorder=2)
    a2.set_xticks(range(len(MODELS)))
    a2.set_xticklabels([MODEL_NAME[m] for m in MODELS])
    a2.set_xlim(-0.6, 1.6)
    a2.set_ylabel("Paired ΔGap (pp)")
    a2.set_title("(b) ColorJitter − baseline", fontsize=7.5, color=INK, loc="left")
    a2.grid(True, axis="y", lw=0.4, color="#e8e7e3", zorder=0)
    fig.tight_layout()
    save(fig, out, "fig_gap")
    plt.close(fig)


def save(fig, out, stem):
    # No creation date in the PDF, so rerunning gives the same bytes.
    fig.savefig(out / (stem + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(out / (stem + ".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--residuals", type=Path, required=True)
    parser.add_argument("--authors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, sha = load_analysis(args.analysis)
    res_run, res_group, res_pair = load_residuals(args.residuals, sha)
    authors = load_authors(args.authors)
    run_rows, group_rows, pair_rows, seed_rows = build_rows(data, res_run, res_group, res_pair)
    need(importlib.util.find_spec("matplotlib") is not None, "drawing the figures needs matplotlib; nothing was written")
    args.out.mkdir(parents=False, exist_ok=False)
    iv = lambda name: [name + "_fii95_lo", name + "_fii95_hi"]
    write_csv(args.out / "runs.csv", ["run_id", "model", "policy", "seed", "old_accuracy", "new_accuracy", "gap_old_minus_new",
                                      *iv("old"), *iv("new"), *iv("gap"), "matched_old_gap_mean", "matched_old_gap_sd",
                                      "matched_old_gap_central95_lo", "matched_old_gap_central95_hi", "residual_probit"], run_rows)
    write_csv(args.out / "groups.csv", ["group", "model", "policy", "n", "old_mean", "old_sd", "new_mean", "new_sd", "gap_mean",
                                        "gap_sd", *iv("old_mean"), *iv("new_mean"), *iv("gap_mean"), "residual_mean",
                                        "residual_sd"], group_rows)
    write_csv(args.out / "pairs.csv", ["model", "n", "delta_old_mean", "delta_old_sd", "delta_new_mean", "delta_new_sd",
                                       "delta_gap_mean", "delta_gap_sd", *iv("delta_old_mean"), *iv("delta_new_mean"),
                                       *iv("delta_gap_mean"), "delta_residual_mean", "delta_residual_sd"], pair_rows)
    write_csv(args.out / "pair_seeds.csv", ["model", "seed", "delta_old", "delta_new", "delta_gap", *iv("delta_old"),
                                            *iv("delta_new"), *iv("delta_gap"), "matched_old_delta_gap_mean",
                                            "matched_old_delta_gap_sd", "matched_old_delta_gap_central95_lo",
                                            "matched_old_delta_gap_central95_hi", "delta_residual_probit"], seed_rows)
    md, tex = tables_text(group_rows, pair_rows)
    (args.out / "tables.md").write_text(md, encoding="utf-8", newline="\n")
    (args.out / "tables.tex").write_text(tex, encoding="utf-8", newline="\n")
    (args.out / "captions.md").write_text(CAPTIONS, encoding="utf-8", newline="\n")
    figures(args.out, data, authors)
    print("Saved tables and figures: " + str(args.out))


if __name__ == "__main__":
    try:
        main()
    except FigureError as exc:
        raise SystemExit("Figures failed: " + str(exc))
