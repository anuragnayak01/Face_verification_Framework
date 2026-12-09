#!/usr/bin/env python
"""Step 14 - the analyses the reviewers asked for that steps 10/12/13 do not cover. CPU only; reads saved pairs and scores.

  dedupe     hard-impostor lists repeat image pairs: re-score AUC/EER/TAR@1%FAR and the paired AUC differences on UNIQUE pairs,
             next to the full lists                                                          [R6.4, R8 stats, R12.3, R10]
  onesided   SAM isolation: edit-the-younger-face-only, edit-the-older-face-only, both; each against direct alone, and both
             against each one-sided edit (paired AUC difference, person-cluster CI, Holm)     [R5 'bidirectional not isolated', R9.1]
  rf         Random Forest fusion on the same inputs as the logistic model (direct [+SAM] + gap), same paired tests
                                                                                            [R8 'Random Forest vs logistic regression']
  wrongway   how often the SAM edit moves a score the wrong way (impostor up, genuine down) + a figure with original and edited
             faces for the worst cases                                                      [R10 Q4 and Q10, R14.9]
  calibration  Platt calibration shown, not assumed: ECE, Brier and a reliability diagram on every test set, zero-shot (Platt fitted on the
             MORPH calibration split) and recalibrated (Platt refitted on a cluster-disjoint 20% of the target)   [R5.6, R8]
  cost       cost-sensitive threshold: choose the threshold on the calibration set for cost ratios C_FA/C_FR, evaluate on the test set
                                                                                            [R14.8]

Usage: python scripts/14_closeout.py [--n-boot 1000] [--sections dedupe onesided rf wrongway calibration cost] [--fit-hard] [--out DIR]
Outputs: work/results_closeout/{dedupe.csv, dedupe_paired.csv, onesided_sam.csv, rf_fusion.csv, wrongway_summary.csv,
         wrongway_cases.csv, wrongway_cases.png, calibration.csv, reliability_bins.csv, reliability.png, cost_sensitive.csv}
Settings are fixed (nothing is tuned on a test set): RF 300 trees, depth 6, 50 samples per leaf, seed 0.
"""
import os
import sys
import argparse
import importlib

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import env  # noqa: E402,F401
from common import metrics as M  # noqa: E402
from common.tableio import read_table  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common.editors import edit_key  # noqa: E402

F = importlib.import_module("10_fuse_evaluate")
X = importlib.import_module("12_extra_analyses")
CATS = ["small", "medium", "large"]
ALL_SECTIONS = ["dedupe", "onesided", "rf", "wrongway", "calibration", "cost"]
HARD_SETS = ["morph_test_hard", "fgnet_hard"]


class RFModel:
    """Random Forest on the same inputs as the logistic gap-aware model (view scores + gap)."""

    def __init__(self, cols):
        self.cols = cols
        self.m = None

    def _X(self, d):
        return np.c_[d[self.cols].values.astype(float), d["gap"].values.astype(float)]

    def fit(self, d):
        from sklearn.ensemble import RandomForestClassifier
        d = d[d["_valid"] & d["gap"].notna()]
        self.m = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=50, n_jobs=-1, random_state=0)
        self.m.fit(self._X(d), d["label"].values)
        return self

    def score(self, d):
        s = np.full(len(d), np.nan)
        ok = d["_valid"].values & d["gap"].notna().values
        if ok.any():
            s[ok] = self.m.predict_proba(self._X(d[ok]))[:, 1]
        return s


def add_young_old(d):
    """fwd edits img1 to age2, bwd edits img2 to age1. Re-express them as 'younger face edited' / 'older face edited'."""
    if "sam_arc_fwd" not in d or "sam_arc_bwd" not in d:
        return
    y1 = d.age1.values.astype(float) <= d.age2.values.astype(float)          # img1 is the younger face
    for a in ("arc", "ips"):
        f, b = d[f"sam_{a}_fwd"].values, d[f"sam_{a}_bwd"].values
        d[f"sam_{a}_young"] = np.where(y1, f, b)                              # younger face edited up to the older age
        d[f"sam_{a}_old"] = np.where(y1, b, f)                                # older face edited down to the younger age


def build(wd, log, fit_hard=False):
    names = ["morph_fusion_fit", "morph_fusion_fit_hard", "morph_calib", "morph_calib_hard"] + X.TEST_SETS
    raw = {n: F.load_set(wd, n, log) for n in names}
    raw = {k: v for k, v in raw.items() if v is not None}
    if "morph_fusion_fit" not in raw:
        raise SystemExit("need pairs/scores for morph_fusion_fit (steps 01, 02, 06)")
    for d in raw.values():
        add_young_old(d)
    c_dir, c_sam = F.view_cols("direct"), F.view_cols("direct+sam")
    c_young, c_old = c_dir + ["sam_arc_young", "sam_ips_young"], c_dir + ["sam_arc_old", "sam_ips_old"]
    union = sorted(set(c_sam + c_young + c_old))
    prep = {k: F.prepare(v, union) for k, v in raw.items()}
    fit = prep["morph_fusion_fit"]
    if fit_hard and "morph_fusion_fit_hard" in prep:
        h = prep["morph_fusion_fit_hard"]
        fit = pd.concat([fit, h[(h.label == 0) & h._valid]], ignore_index=True)
        log.info("fusion fitted on standard + hard impostors (--fit-hard)")
    models = {"lr_direct": F.Model("global_gap", c_dir, log=log).fit(fit),
              "lr_sam_both": F.Model("global_gap", c_sam, log=log).fit(fit),
              "lr_sam_young": F.Model("global_gap", c_young, log=log).fit(fit),
              "lr_sam_old": F.Model("global_gap", c_old, log=log).fit(fit),
              "rf_direct": RFModel(c_dir).fit(fit), "rf_sam": RFModel(c_sam).fit(fit)}
    S = {k: {n: m.score(d) for n, m in models.items()} for k, d in prep.items()}
    for k, d in prep.items():
        S[k]["arcface_raw"] = F.Model("arcface_raw", c_dir).score(d)
    return raw, prep, S


def paired_table(raw, S, pairs, fname, out, n_boot, log, sets=None):
    """Paired person-cluster AUC difference a - b for every (a, b), dataset and gap category, Holm within dataset x pair."""
    rows = []
    for ds in (sets or X.TEST_SETS):
        if ds not in raw:
            continue
        d = raw[ds]
        for cat in ["all"] + CATS:
            m = X.cat_mask(d, cat)
            for a, b in pairs:
                k = m & np.isfinite(S[ds][a]) & np.isfinite(S[ds][b])
                y = d.label.values[k].astype(int)
                if not X.usable(y):
                    continue
                diff, lo, hi, p, _ = F.paired_auc_diff(y, S[ds][a][k], S[ds][b][k], d.cluster.astype(str).values[k], n_boot, 42)
                rows.append(dict(dataset=ds, category=cat, model_a=a, model_b=b, auc_a=M.auc(y, S[ds][a][k]), auc_b=M.auc(y, S[ds][b][k]),
                                 auc_diff=diff, lo=lo, hi=hi, p=p, n_pairs=int(k.sum()), n_genuine=int((y == 1).sum()), n_impostor=int((y == 0).sum())))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = np.nan
        for _, g in df.groupby(["dataset", "model_a", "model_b"]):
            df.loc[g.index, "p_holm"] = F.holm(g["p"].values)
        df["supported_gain"] = (df.lo > 0) & (df.p_holm < 0.05)
        df["supported_loss"] = (df.hi < 0) & (df.p_holm < 0.05)
    df.to_csv(os.path.join(out, fname), index=False)
    log.info(f"{fname} (all categories):\n" + (df[df.category == "all"].round(4).to_string(index=False) if len(df) else "(empty)"))
    return df


# ----------------------------------------------------------------------------- unique pairs
def unique_mask(d):
    """True for the first occurrence of every unordered image pair."""
    key = [tuple(sorted(t)) for t in zip(d.img1.astype(str), d.img2.astype(str))]
    return ~pd.Series(key).duplicated().values


def sec_dedupe(raw, S, out, n_boot, log):
    rows, prow = [], []
    for ds in HARD_SETS:
        if ds not in raw:
            continue
        d = raw[ds]
        u = unique_mask(d)
        log.info(f"{ds}: {len(d)} rows, {int(u.sum())} unique image pairs ({100 * (1 - u.mean()):.1f}% repeated)")
        for version, keep in (("full_list", np.ones(len(d), bool)), ("unique_pairs", u)):
            for cat in ["all"] + CATS:
                m = keep & X.cat_mask(d, cat)
                for name in ("arcface_raw", "lr_direct", "lr_sam_both"):
                    s = S[ds][name]
                    k = m & np.isfinite(s)
                    y = d.label.values[k].astype(int)
                    if not X.usable(y):
                        continue
                    r = X.boot(y, s[k], d.cluster.astype(str).values[k], X.roc_stats, n_boot)
                    rows.append(dict(dataset=ds, version=version, category=cat, score=name, n_rows=int(k.sum()), n_genuine=int((y == 1).sum()),
                                     n_impostor=int((y == 0).sum()), **{f"{kk}": v[0] for kk, v in r.items()},
                                     auc_lo=r["auc"][1], auc_hi=r["auc"][2], eer_lo=r["eer"][1], eer_hi=r["eer"][2]))
                for a, b in (("lr_direct", "arcface_raw"), ("lr_sam_both", "lr_direct")):
                    k = m & np.isfinite(S[ds][a]) & np.isfinite(S[ds][b])
                    y = d.label.values[k].astype(int)
                    if not X.usable(y):
                        continue
                    diff, lo, hi, p, _ = F.paired_auc_diff(y, S[ds][a][k], S[ds][b][k], d.cluster.astype(str).values[k], n_boot, 42)
                    prow.append(dict(dataset=ds, version=version, category=cat, model_a=a, model_b=b, auc_diff=diff, lo=lo, hi=hi, p=p, n_rows=int(k.sum())))
    pd.DataFrame(rows).to_csv(os.path.join(out, "dedupe.csv"), index=False)
    pr = pd.DataFrame(prow)
    if len(pr):
        pr["p_holm"] = np.nan
        for _, g in pr.groupby(["dataset", "version", "model_a", "model_b"]):
            pr.loc[g.index, "p_holm"] = F.holm(g["p"].values)
        pr["supported_gain"] = (pr.lo > 0) & (pr.p_holm < 0.05)
    pr.to_csv(os.path.join(out, "dedupe_paired.csv"), index=False)
    df = pd.DataFrame(rows)
    if len(df):
        log.info("full list vs unique pairs (AUC, all categories):\n" + df[df.category == "all"][["dataset", "version", "score", "n_rows", "auc", "auc_lo", "auc_hi", "eer"]].round(4).to_string(index=False))


# ----------------------------------------------------------------------------- one-sided SAM edits
def sec_onesided(raw, S, out, n_boot, log):
    have = [ds for ds in X.TEST_SETS if ds in raw and "sam_arc_young" in raw[ds]]
    if not have:
        log.warning("onesided: no sam_arc_fwd / sam_arc_bwd columns (run steps 03, 02 --set sam, 06)")
        return
    pairs = [("lr_sam_young", "lr_direct"), ("lr_sam_old", "lr_direct"), ("lr_sam_both", "lr_direct"),
             ("lr_sam_both", "lr_sam_young"), ("lr_sam_both", "lr_sam_old")]
    paired_table(raw, S, pairs, "onesided_sam.csv", out, n_boot, log, sets=have)


# ----------------------------------------------------------------------------- Random Forest
def sec_rf(raw, S, out, n_boot, log):
    pairs = [("rf_direct", "lr_direct"), ("rf_sam", "lr_sam_both"), ("rf_direct", "arcface_raw"), ("lr_direct", "arcface_raw")]
    paired_table(raw, S, pairs, "rf_fusion.csv", out, n_boot, log)


# ----------------------------------------------------------------------------- wrong-way edits
def sec_wrongway(raw, S, out, wd, log, n_each=4, dataset="fgnet_hard"):
    rows = []
    for ds in X.TEST_SETS:
        if ds not in raw or "sam_arc_mean" not in raw[ds]:
            continue
        d = raw[ds]
        delta = d.sam_arc_mean.values.astype(float) - d.direct_arc.values.astype(float)
        for lab, lname in ((0, "impostor"), (1, "genuine")):
            for cat in ["all"] + CATS:
                k = np.isfinite(delta) & (d.label.values == lab) & X.cat_mask(d, cat)
                if k.sum() < 10:
                    continue
                dd = delta[k]
                wrong = (dd > 0) if lab == 0 else (dd < 0)                    # impostor up or genuine down = the edit hurt
                rows.append(dict(dataset=ds, pair_type=lname, category=cat, n=int(k.sum()), frac_wrong_way=float(wrong.mean()),
                                 mean_change=float(dd.mean()), p05_change=float(np.quantile(dd, 0.05)), p95_change=float(np.quantile(dd, 0.95))))
    pd.DataFrame(rows).to_csv(os.path.join(out, "wrongway_summary.csv"), index=False)
    log.info("score change after the SAM edit (sam_arc_mean - direct_arc):\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    ds = dataset if dataset in raw and "sam_arc_mean" in raw[dataset] else next((x for x in X.TEST_SETS if x in raw and "sam_arc_mean" in raw[x]), None)
    if ds is None:
        log.warning("wrongway figure: no dataset with SAM scores")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    d = raw[ds].copy()
    d["delta"] = d.sam_arc_mean - d.direct_arc
    d = d[np.isfinite(d.delta)]
    d = d[unique_mask(d)]
    imp = d[d.label == 0].nlargest(n_each, "delta").assign(kind="impostor: edit RAISED the score")
    gen = d[d.label == 1].nsmallest(n_each, "delta").assign(kind="genuine: edit LOWERED the score")
    cases = pd.concat([imp, gen])
    cases[["pair_id", "img1", "img2", "age1", "age2", "gap", "label", "direct_arc", "sam_arc_mean", "delta", "kind"]].to_csv(
        os.path.join(out, "wrongway_cases.csv"), index=False)
    imgs = read_table(os.path.join(wd, "images.parquet")).drop_duplicates("image_id").set_index("image_id")

    def load(path, size=128):
        try:
            return np.asarray(Image.open(path).convert("RGB").resize((size, size)))
        except Exception:
            return np.full((size, size, 3), 255, np.uint8)
    fig, axes = plt.subplots(2, n_each, figsize=(4.6 * n_each, 6.2))
    for ax, r in zip(np.array(axes).ravel(), cases.itertuples()):
        e1 = os.path.join(wd, "edits", "sam", edit_key("sam", r.img1, r.age2) + ".png")
        e2 = os.path.join(wd, "edits", "sam", edit_key("sam", r.img2, r.age1) + ".png")
        strip = np.concatenate([load(imgs.loc[r.img1, "path"]), load(e1), load(e2), load(imgs.loc[r.img2, "path"])], axis=1)
        ax.imshow(strip)
        ax.set_title(f"{r.kind}\ndirect {r.direct_arc:.2f} -> after edit {r.sam_arc_mean:.2f}; ages {r.age1:.0f} / {r.age2:.0f}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"{ds}: original 1 | edited 1 (to age of 2) | edited 2 (to age of 1) | original 2", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "wrongway_cases.png"), dpi=200)
    plt.close(fig)
    log.info(f"wrong-way edit cases: {len(cases)} pairs -> wrongway_cases.png / wrongway_cases.csv ({ds})")


# ----------------------------------------------------------------------------- calibration
def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return [dict(bin=b, mean_predicted=float(p[idx == b].mean()), observed_rate=float(y[idx == b].mean()), n=int((idx == b).sum()))
            for b in range(bins) if (idx == b).any()]


def sec_calibration(raw, S, out, log, seed=42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss
    rows, bins = [], []
    rng = np.random.default_rng(seed)
    for ds in X.TEST_SETS:
        calib = X.CALIB_FOR.get(ds)
        if ds not in raw or calib not in raw:
            continue
        d = raw[ds]
        cl = d.cluster.astype(str).values
        uniq = np.unique(cl)
        recal_clusters = set(rng.permutation(uniq)[: max(1, int(0.2 * len(uniq)))])
        in_recal = np.array([c in recal_clusters for c in cl])
        for name in ("arcface_raw", "lr_direct"):
            sc, st = S[calib][name], S[ds][name]
            kc, kt = np.isfinite(sc), np.isfinite(st)
            yc = raw[calib].label.values[kc].astype(int)
            if len(np.unique(yc)) < 2:
                continue
            for mode in ("zero_shot", "recalibrated"):
                if mode == "zero_shot":
                    fit_s, fit_y, ev = sc[kc], yc, kt
                else:
                    kr = kt & in_recal
                    if len(np.unique(d.label.values[kr])) < 2:
                        continue
                    fit_s, fit_y, ev = st[kr], d.label.values[kr].astype(int), kt & ~in_recal
                yt = d.label.values[ev].astype(int)
                if len(np.unique(yt)) < 2:
                    continue
                platt = LogisticRegression(C=1e6, max_iter=1000).fit(fit_s.reshape(-1, 1), fit_y)
                p = platt.predict_proba(st[ev].reshape(-1, 1))[:, 1]
                rows.append(dict(dataset=ds, score=name, platt=mode, n_pairs=int(ev.sum()), positive_rate=float(yt.mean()),
                                 ece=F.ece(yt, p), brier=brier_score_loss(yt, p), brier_prevalence_only=float(yt.mean() * (1 - yt.mean()))))
                for b in reliability(yt, p):
                    bins.append(dict(dataset=ds, score=name, platt=mode, **b))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "calibration.csv"), index=False)
    pd.DataFrame(bins).to_csv(os.path.join(out, "reliability_bins.csv"), index=False)
    log.info("calibration (Brier of a constant prevalence predictor given for reference):\n" + df.round(4).to_string(index=False))
    if not bins:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = pd.DataFrame(bins)
    sets = [x for x in X.TEST_SETS if x in set(b.dataset)]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], sets):
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        for mode, mk in (("zero_shot", "o-"), ("recalibrated", "s--")):
            g = b[(b.dataset == ds) & (b.score == "lr_direct") & (b.platt == mode)]
            ax.plot(g.mean_predicted, g.observed_rate, mk, ms=4, label=mode.replace("_", " "))
        ax.set_title(ds, fontsize=9)
        ax.set_xlabel("predicted probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("observed genuine rate")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Reliability of the gap-conditioned fusion (Platt-calibrated)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "reliability.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- cost-sensitive threshold
def best_threshold(y, s, ratio):
    """Threshold minimising ratio * FAR + FRR on the calibration pairs (accept when score >= t)."""
    ts = np.unique(np.quantile(s, np.linspace(0, 1, 2001)))
    imp, gen = np.sort(s[y == 0]), np.sort(s[y == 1])
    far = 1 - np.searchsorted(imp, ts, side="left") / len(imp)
    frr = np.searchsorted(gen, ts, side="left") / len(gen)
    return float(ts[int(np.argmin(ratio * far + frr))])


def sec_cost(raw, S, out, log, ratios=(1, 2, 5, 10, 20, 50, 100)):
    rows = []
    for ds in X.TEST_SETS:
        calib = X.CALIB_FOR.get(ds)
        if ds not in raw or calib not in raw:
            continue
        for name in ("arcface_raw", "lr_direct"):
            sc = S[calib][name]
            kc = np.isfinite(sc)
            yc = raw[calib].label.values[kc].astype(int)
            st = S[ds][name]
            kt = np.isfinite(st)
            yt = raw[ds].label.values[kt].astype(int)
            if len(np.unique(yc)) < 2 or len(np.unique(yt)) < 2:
                continue
            for r in ratios:
                t = best_threshold(yc, sc[kc], r)
                acc = st[kt] >= t
                n_imp, n_gen = int((yt == 0).sum()), int((yt == 1).sum())
                fa, fr = int((acc & (yt == 0)).sum()), int((~acc & (yt == 1)).sum())
                lo_a, hi_a = M.clopper_pearson(fa, n_imp)
                lo_r, hi_r = M.clopper_pearson(fr, n_gen)
                rows.append(dict(dataset=ds, calibration=calib, score=name, cost_ratio_FA_to_FR=r, threshold=t, far=fa / n_imp, far_lo=lo_a, far_hi=hi_a,
                                 frr=fr / n_gen, frr_lo=lo_r, frr_hi=hi_r, expected_cost=r * fa / n_imp + fr / n_gen))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "cost_sensitive.csv"), index=False)
    log.info("cost-sensitive operating points (zero-shot thresholds from the calibration set):\n" + df[df.cost_ratio_FA_to_FR.isin([1, 10, 100])].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--sections", nargs="+", default=ALL_SECTIONS, choices=ALL_SECTIONS)
    ap.add_argument("--fit-hard", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    log = get_logger("14_closeout", cfg["paths"]["log_dir"])
    out = a.out or os.path.join(wd, "results_closeout")
    os.makedirs(out, exist_ok=True)
    with step(log, "load sets and fit logistic, one-sided SAM and Random Forest fusion"):
        raw, prep, S = build(wd, log, fit_hard=a.fit_hard)
    X.RAW = raw
    jobs = [("dedupe", lambda: sec_dedupe(raw, S, out, a.n_boot, log)),
            ("onesided", lambda: sec_onesided(raw, S, out, a.n_boot, log)),
            ("rf", lambda: sec_rf(raw, S, out, a.n_boot, log)),
            ("wrongway", lambda: sec_wrongway(raw, S, out, wd, log)),
            ("calibration", lambda: sec_calibration(raw, S, out, log)),
            ("cost", lambda: sec_cost(raw, S, out, log))]
    for name, fn in jobs:
        if name in a.sections:
            with step(log, f"section {name}"):
                try:
                    fn()
                except Exception:
                    log.exception(f"section {name} FAILED (other sections continue)")
    log.info(f"done; outputs in {out}: {sorted(os.listdir(out))}")


if __name__ == "__main__":
    main()
