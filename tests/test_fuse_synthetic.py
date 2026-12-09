"""End-to-end test of scripts/10_fuse_evaluate.py on synthetic scores with a KNOWN structure.

Truth planted in the data:
  * direct ArcFace separates genuine/impostor well for small gaps, poorly for large gaps
  * SAM score = direct + noise (adds NO information)            -> must NOT show a supported gain
  * AFN score carries independent identity information          -> SHOULD show a supported gain (esp. large gap)
  * AgeDB has unknown ages (category 'unknown', gap NaN)
Run: python tests/test_fuse_synthetic.py
"""
import os
import sys
import subprocess
import tempfile

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.tableio import write_table  # noqa: E402


def make_pairs(name, n_per_cat, rng, with_age=True, split="x"):
    rows = []
    for cat, (lo, hi) in {"small": (3, 5), "medium": (6, 15), "large": (16, 30)}.items():
        for lab in (1, 0):
            for _ in range(n_per_cat):
                g = rng.uniform(lo, hi) if with_age else np.nan
                pid = int(rng.integers(0, 400))
                rows.append(dict(label=lab, img1=f"{name}_a{len(rows)}", img2=f"{name}_b{len(rows)}", person1=str(pid),
                                 person2=str(pid if lab else pid + 1000), age1=30.0 if with_age else np.nan,
                                 age2=30.0 + g if with_age else np.nan, gap=g, category=cat if with_age else "unknown",
                                 cluster=str(pid), split=split))
    p = pd.DataFrame(rows)
    p["pair_id"] = [f"{name}_{i}" for i in range(len(p))]
    return p


def make_scores(p, rng, shift=0.0):
    y = p.label.values
    cat = p.category.map({"small": 0, "medium": 1, "large": 2, "unknown": 2}).values
    sep = np.array([1.6, 1.1, 0.5])[cat] - shift                      # direct separation shrinks with gap
    direct = 0.04 + 0.1 * rng.normal(size=len(p)) + y * sep * 0.1
    sam = direct + 0.05 * rng.normal(size=len(p))                     # no new information
    afn = 0.0 + 0.1 * rng.normal(size=len(p)) + y * 0.12              # independent information, gap-robust
    d = pd.DataFrame({"pair_id": p.pair_id, "direct_arc": direct})
    s = pd.DataFrame({"pair_id": p.pair_id, "sam_arc_mean": sam, "sam_ips": 0.4 + 0.05 * rng.normal(size=len(p))})
    f = pd.DataFrame({"pair_id": p.pair_id, "afn_id_cos": afn})
    return d, s, f


def main():
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp()
    wd = os.path.join(tmp, "work")
    os.makedirs(os.path.join(wd, "scores"))
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    cfg["paths"].update(work_dir=wd, log_dir=os.path.join(tmp, "logs"))
    cpath = os.path.join(tmp, "config.yaml")
    yaml.safe_dump(cfg, open(cpath, "w"))
    sets = {"morph_fusion_fit": (500, 0.0, True), "morph_calib": (600, 0.0, True), "morph_calib_hard": (600, 0.3, True),
            "morph_test": (500, 0.0, True), "morph_test_hard": (500, 0.3, True), "fgnet": (200, 0.2, True), "agedb": (500, 0.2, False)}
    for name, (n, shift, ages) in sets.items():
        p = make_pairs(name, n, rng, ages)
        p.to_csv(os.path.join(wd, f"pairs_{name}.csv"), index=False)
        d, s, f = make_scores(p, rng, shift)
        write_table(d, os.path.join(wd, "scores", f"direct__{name}.parquet"))
        write_table(s, os.path.join(wd, "scores", f"sam__{name}.parquet"))
        write_table(f, os.path.join(wd, "scores", f"afn_afn__{name}.parquet"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "10_fuse_evaluate.py"), "--config", cpath, "--n-boot", "150",
                        "--combos", "direct", "direct+sam", "direct+afn", "direct+sam+afn"],
                       capture_output=True, text=True)
    print(r.stdout[-1500:])
    assert r.returncode == 0, r.stderr[-3000:]
    out = os.path.join(wd, "results")
    for f in ("results_all.csv", "auc_ci.csv", "paired_tests_vs_arcface.csv", "thresholds.csv", "calibration.csv",
              "coefficients_bootstrap.csv", "risk_coverage.csv", "coverage.csv", "shortcut_checks.csv", "report.md"):
        assert os.path.exists(os.path.join(out, f)), f"missing {f}"
    pt = pd.read_csv(os.path.join(out, "paired_tests_vs_arcface.csv"))
    assert {"dataset", "n_clusters"} <= set(pt.columns)
    pk = pt[(pt.dataset == "morph_test") & (pt.model == "per_category")].set_index(["category", "combo"])
    afn_gain = pk.loc[("large", "direct+afn"), "auc_diff_vs_arcface"]
    sam_gain = pk.loc[("large", "direct+sam"), "auc_diff_vs_arcface"]
    print(f"large-gap AUC gain vs ArcFace: +afn={afn_gain:.3f}  +sam={sam_gain:.3f}")
    assert afn_gain > 0.05 and bool(pk.loc[("large", "direct+afn"), "supported_gain"]), "AFN planted gain must be detected"
    assert not bool(pk.loc[("large", "direct+sam"), "supported_gain"]), "SAM (no info) must NOT show a supported gain"
    res = pd.read_csv(os.path.join(out, "results_all.csv"))
    # zero-shot and recalibrated both present for agedb (unknown ages -> only global models can score it)
    ag = res[res.dataset == "agedb"]
    assert (ag.setting == "recalibrated_20pct").any() and set(ag.model) <= {"arcface_raw", "global"}, set(ag.model)
    # NP calibration: calib-std thresholds on std test should land near the targets
    a = res[(res.dataset == "morph_test") & (res.setting == "zero_shot[std]") & (res.model == "per_category")
            & (res.combo == "direct+afn") & (res.category == "all")].iloc[0]
    print(f"morph_test all-category: FAR={a.far:.4f} FRR={a.frr:.4f} review={a.review_rate:.3f}")
    assert a.far < 0.03 and a.frr < 0.09
    # hard impostors must be harder for a std-calibrated threshold than std impostors
    h = res[(res.dataset == "morph_test_hard") & (res.setting == "zero_shot[std->hard]") & (res.model == "per_category")
            & (res.combo == "direct+afn") & (res.category == "all")].iloc[0]
    assert h.far >= a.far - 0.005, (h.far, a.far)
    sc = pd.read_csv(os.path.join(out, "shortcut_checks.csv"))
    assert (sc.gap_only_auc.sub(0.5).abs() < 0.1).all(), sc
    print("SYNTHETIC EVALUATION TEST PASSED; outputs in", out)


if __name__ == "__main__":
    main()
