#!/usr/bin/env python
"""Step 13 - follow-up analyses promised in the review response. CPU only; needs steps 01, 02, 05, 06 (and 10 for nothing else).

  mcnemar_fused  binary accept decision at the calibration threshold: direct+SAM against direct alone in the SAME gap-aware
                 logistic fusion (exact McNemar + person-cluster bootstrap CI of the accuracy difference)      [reviewer: McNemar on fused models]
  gbm            gradient-boosting fusion (HistGradientBoosting on direct score + gap [+ SAM]) against the logistic
                 gap-aware model, paired AUC difference with person-cluster CI and Holm correction            [R8: Random Forest / flexible learner]
  failures       the most confident errors of the gap-aware model on FG-NET (false accepts / false rejects)   [R7: failure cases]

Usage: python scripts/13_followups.py [--n-boot 1000] [--fit-hard] [--sections mcnemar_fused gbm failures] [--out DIR]
Outputs: work/results_followups/{mcnemar_fused.csv, gbm_fusion.csv, failure_cases.csv, failure_cases.png}
Gradient boosting uses FIXED conservative settings (depth 3, 200 rounds, learning rate 0.05, L2 1.0, 50 samples per leaf); nothing is tuned
on a test set.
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
from common.tableio import read_table  # noqa: E402
from common.log import get_logger, step  # noqa: E402

F = importlib.import_module("10_fuse_evaluate")
X = importlib.import_module("12_extra_analyses")     # reuse fixed_threshold, boot, usable, cat_mask, CALIB_FOR, TEST_SETS
CATS = ["small", "medium", "large"]
ALL_SECTIONS = ["mcnemar_fused", "gbm", "failures"]


class GBMModel:
    """Gradient boosting on the same inputs as the logistic gap-aware model (view scores + gap)."""

    def __init__(self, cols):
        self.cols = cols
        self.m = None

    def _X(self, d):
        return np.c_[d[self.cols].values.astype(float), d["gap"].values.astype(float)]

    def fit(self, d):
        from sklearn.ensemble import HistGradientBoostingClassifier
        d = d[d["_valid"] & d["gap"].notna()]
        self.m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                                min_samples_leaf=50, early_stopping=False, random_state=0)
        self.m.fit(self._X(d), d["label"].values)
        return self

    def score(self, d):
        s = np.full(len(d), np.nan)
        ok = d["_valid"].values & d["gap"].notna().values
        if ok.any():
            s[ok] = self.m.decision_function(self._X(d[ok]))
        return s


def build(wd, log, fit_hard=False):
    names = ["morph_fusion_fit", "morph_fusion_fit_hard", "morph_calib", "morph_calib_hard"] + X.TEST_SETS
    raw = {n: F.load_set(wd, n, log) for n in names}
    raw = {k: v for k, v in raw.items() if v is not None}
    if "morph_fusion_fit" not in raw:
        raise SystemExit("need pairs/scores for morph_fusion_fit (steps 01, 02, 06)")
    c_dir, c_sam = F.view_cols("direct"), F.view_cols("direct+sam")
    prep = {k: F.prepare(v, c_sam) for k, v in raw.items()}
    fit = prep["morph_fusion_fit"]
    if fit_hard and "morph_fusion_fit_hard" in prep:
        h = prep["morph_fusion_fit_hard"]
        fit = pd.concat([fit, h[(h.label == 0) & h._valid]], ignore_index=True)
        log.info("fusion fitted on standard + hard impostors (--fit-hard)")
    models = {"lr_direct": F.Model("global_gap", c_dir, log=log).fit(fit), "lr_sam": F.Model("global_gap", c_sam, log=log).fit(fit),
              "gbm_direct": GBMModel(c_dir).fit(fit), "gbm_sam": GBMModel(c_sam).fit(fit)}
    S = {k: {name: m.score(d) for name, m in models.items()} for k, d in prep.items()}
    for k, d in prep.items():
        S[k]["arcface_raw"] = F.Model("arcface_raw", c_dir).score(d)
    return raw, prep, S


# ----------------------------------------------------------------------------- McNemar on fused models
def sec_mcnemar_fused(raw, S, out, n_boot, log):
    from scipy.stats import binomtest
    rows = []
    for ds in X.TEST_SETS:
        calib = X.CALIB_FOR.get(ds)
        if ds not in raw or calib not in raw:
            continue
        d = raw[ds]
        for a, b in [("lr_sam", "lr_direct"), ("lr_direct", "arcface_raw")]:
            ta, tb = X.fixed_threshold(S, calib, a)[1], X.fixed_threshold(S, calib, b)[1]
            sa, sb = S[ds][a], S[ds][b]
            for cat in ["all"] + CATS:
                k = np.isfinite(sa) & np.isfinite(sb) & X.cat_mask(d, cat)
                y = d.label.values[k].astype(int)
                if not X.usable(y):
                    continue
                ca = ((sa[k] >= ta) == (y == 1)).astype(float)
                cb = ((sb[k] >= tb) == (y == 1)).astype(float)
                n01, n10 = int(((ca == 1) & (cb == 0)).sum()), int(((ca == 0) & (cb == 1)).sum())
                p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else np.nan
                r = X.boot(y, ca - cb, d.cluster.values[k], lambda yy, dd: float(np.mean(dd)), n_boot)["v"]
                rows.append(dict(dataset=ds, category=cat, model_a=a, model_b=b, calibration=calib, n_pairs=int(k.sum()), acc_a=float(ca.mean()),
                                 acc_b=float(cb.mean()), a_right_b_wrong=n01, a_wrong_b_right=n10, mcnemar_exact_p=p, acc_diff=r[0],
                                 acc_diff_lo=r[1], acc_diff_hi=r[2]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "mcnemar_fused.csv"), index=False)
    log.info("McNemar, fused models, binary accept at the calibration threshold:\n" + df[df.category == "all"].round(4).to_string(index=False))


# ----------------------------------------------------------------------------- gradient boosting vs logistic fusion
def sec_gbm(raw, S, out, n_boot, log):
    rows = []
    for ds in X.TEST_SETS:
        if ds not in raw:
            continue
        d = raw[ds]
        for cat in ["all"] + CATS:
            m = X.cat_mask(d, cat)
            for a, b in [("gbm_direct", "lr_direct"), ("gbm_sam", "lr_sam"), ("gbm_direct", "arcface_raw"), ("lr_direct", "arcface_raw")]:
                k = m & np.isfinite(S[ds][a]) & np.isfinite(S[ds][b])
                y = d.label.values[k].astype(int)
                if not X.usable(y):
                    continue
                cl = d.cluster.astype(str).values[k]
                diff, lo, hi, p, _ = F.paired_auc_diff(y, S[ds][a][k], S[ds][b][k], cl, n_boot, 42)
                rows.append(dict(dataset=ds, category=cat, model_a=a, model_b=b, auc_a=F.M.auc(y, S[ds][a][k]), auc_b=F.M.auc(y, S[ds][b][k]),
                                 auc_diff=diff, lo=lo, hi=hi, p=p, n_pairs=int(k.sum())))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = np.nan
        for _, g in df.groupby(["dataset", "model_a", "model_b"]):
            df.loc[g.index, "p_holm"] = F.holm(g["p"].values)
        df["supported_gain"] = (df.lo > 0) & (df.p_holm < 0.05)
        df["supported_loss"] = (df.hi < 0) & (df.p_holm < 0.05)
    df.to_csv(os.path.join(out, "gbm_fusion.csv"), index=False)
    log.info("gradient boosting vs logistic fusion (all categories):\n" + df[df.category == "all"].round(4).to_string(index=False))


# ----------------------------------------------------------------------------- failure cases
def sec_failures(raw, S, out, wd, log, n_each=4, dataset="fgnet_hard"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    if dataset not in raw:
        log.warning(f"failures: {dataset} not available")
        return
    d = raw[dataset].copy()
    d["score"] = S[dataset]["lr_direct"]
    d = d[np.isfinite(d.score)]
    d = d.assign(_k=[tuple(sorted(t)) for t in zip(d.img1, d.img2)]).sort_values("score", ascending=False).drop_duplicates("_k")
    imgs = read_table(os.path.join(wd, "images.parquet")).drop_duplicates("image_id").set_index("image_id")
    big = d[d.category == "large"] if (d.category == "large").sum() >= 2 * n_each else d
    fa = big[big.label == 0].nlargest(n_each, "score").assign(kind="false accept (look-alike impostor)")
    fr = big[big.label == 1].nsmallest(n_each, "score").assign(kind="false reject (same person)")
    cases = pd.concat([fa, fr])
    cases[["pair_id", "img1", "img2", "age1", "age2", "gap", "label", "score", "kind"]].to_csv(os.path.join(out, "failure_cases.csv"), index=False)
    fig, axes = plt.subplots(2, n_each, figsize=(3.4 * n_each, 7.0))
    for ax, r in zip(np.array(axes).ravel(), cases.itertuples()):
        try:
            a = Image.open(imgs.loc[r.img1, "path"]).convert("RGB").resize((160, 160))
            b = Image.open(imgs.loc[r.img2, "path"]).convert("RGB").resize((160, 160))
            t = Image.new("RGB", (330, 160), "white")
            t.paste(a, (0, 0))
            t.paste(b, (170, 0))
            ax.imshow(t)
        except Exception as e:                       # missing file: keep the row in the CSV, blank in the figure
            log.warning(f"image missing for pair {r.pair_id}: {e}")
        ax.set_title(f"{r.kind}\nscore {r.score:.2f}, ages {r.age1:.0f} / {r.age2:.0f}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Most confident errors of the gap-aware model ({dataset}, large gaps where available)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "failure_cases.png"), dpi=200)
    plt.close(fig)
    log.info(f"failure cases: {len(cases)} pairs -> failure_cases.png / failure_cases.csv")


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
    log = get_logger("13_followups", cfg["paths"]["log_dir"])
    out = a.out or os.path.join(wd, "results_followups")
    os.makedirs(out, exist_ok=True)
    with step(log, "load sets and fit logistic and gradient-boosting fusion"):
        raw, prep, S = build(wd, log, fit_hard=a.fit_hard)
    X.RAW = raw                                      # fixed_threshold() of step 12 reads this module-level table
    jobs = [("mcnemar_fused", lambda: sec_mcnemar_fused(raw, S, out, a.n_boot, log)),
            ("gbm", lambda: sec_gbm(raw, S, out, a.n_boot, log)),
            ("failures", lambda: sec_failures(raw, S, out, wd, log))]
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
