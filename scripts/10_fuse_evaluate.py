#!/usr/bin/env python
"""Step 10 - fusion, calibration, three-class decisions and the full evaluation. CPU.

Protocol (notes/00, 06, 07, 08):
  fit   split  : fusion models trained here        (morph_fusion_fit)
  calib split  : NP thresholds + Platt calibration (morph_calib, morph_calib_hard)  -> OUT-OF-SAMPLE for the models
  test         : morph_test (+hard), fgnet (+hard), agedb   (never used for any fitting/tuning)
Models : arcface_raw (no fusion) | per_category LR | global LR | global_gap LR (gap as a feature)
Decision: per-category Neyman-Pearson thresholds from calib scores (same decision layer for EVERY model).
Settings: zero-shot (MORPH thresholds) and recalibrated (20% of the target, cluster-disjoint, pooled thresholds).
Impostor protocols: std (matched-gap random) and hard (look-alike); calib std/hard x test std/hard.
Reporting: person-cluster bootstrap CIs, paired AUC-difference tests vs ArcFace with Holm correction,
          Clopper-Pearson CIs on FAR/FRR, review rate, calibration (ECE/Brier), shortcut checks, impostor drift,
          coefficient bootstrap, risk-coverage curves. Evaluated on the COMMON pair set (valid for every view used).
Outputs: work/results/*.csv and work/results/report.md
"""
import os
import sys
import glob
import json
import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.tableio import read_table, glob_tables  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common import metrics as M  # noqa: E402

VIEWS = {
    "direct": ["direct_arc"],
    "sam": ["sam_arc_mean", "sam_ips"],
    "fading": ["fading_arc_mean", "fading_ips"],
    "afn": ["afn_id_cos"],
    "graph": ["graph_cos"],
    # controls (notes/09 D): learned head on same embeddings; AFN without HCR; graph without appearance / structure
    "linear": ["linear_cos"],
    "afn_nohcr": ["afn_nohcr_id_cos"],
    "geom": ["geom_cos"],
    "app": ["app_cos"],
}
DEFAULT_COMBOS = ["direct", "direct+sam", "direct+fading", "direct+sam+fading", "direct+afn", "direct+graph",
                  "direct+linear", "direct+afn_nohcr", "direct+geom", "direct+app", "direct+sam+fading+afn+graph"]
CATS = ["small", "medium", "large"]


# ----------------------------------------------------------------------------- data
def load_set(wd, name, log):
    f = os.path.join(wd, f"pairs_{name}.csv")
    if not os.path.exists(f):
        return None
    p = pd.read_csv(f)
    for sf in sorted(glob_tables(os.path.join(wd, "scores", f"*__{name}.parquet"))):
        s = read_table(sf)
        new = [c for c in s.columns if c == "pair_id" or c not in p.columns]
        p = p.merge(s[new], on="pair_id", how="left")
    log.info(f"loaded {name}: {len(p)} pairs, score columns: {[c for c in p.columns if c.endswith(('_cos', '_arc', '_mean', '_ips'))]}")
    return p


def view_cols(combo):
    cols = []
    for v in combo.split("+"):
        cols += VIEWS[v]
    return cols


def prepare(df, cols):
    """Fill missing view scores with the direct score (never 0) and flag rows with no direct score."""
    d = df.copy()
    d["_valid"] = d["direct_arc"].notna()
    for c in cols:
        if c not in d:
            d[c] = np.nan
        d[c] = d[c].fillna(d["direct_arc"])
    return d


def common_mask(df, all_cols):
    present = [c for c in all_cols if c in df and df[c].notna().any()]
    return df[present].notna().all(axis=1).values if present else np.ones(len(df), bool)


# ----------------------------------------------------------------------------- models
class Model:
    def __init__(self, kind, cols, C_grid=(0.01, 0.1, 1.0, 10.0), min_cls=30, log=None):
        self.kind, self.cols, self.C_grid, self.min_cls, self.log = kind, cols, C_grid, min_cls, log
        self.m, self.glob = {}, None

    def _X(self, d):
        X = d[self.cols].values.astype(float)
        if self.kind == "global_gap":
            X = np.c_[X, d["gap"].values.astype(float)]
        return X

    def _fit_lr(self, d):
        X, y, g = self._X(d), d["label"].values, d["cluster"].astype(str).values
        best_c, best = self.C_grid[2], -1
        if len(np.unique(g)) >= 6 and y.min() != y.max():
            for C in self.C_grid:
                aucs = []
                for tr, va in GroupKFold(5).split(X, y, g):
                    if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                        continue
                    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                    pipe.fit(X[tr], y[tr])
                    aucs.append(roc_auc_score(y[va], pipe.decision_function(X[va])))
                if aucs and np.mean(aucs) > best:
                    best, best_c = np.mean(aucs), C
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=2000))
        pipe.fit(X, y)
        return pipe, best_c

    def fit(self, d):
        d = d[d["_valid"]]
        if self.kind == "arcface_raw":
            return self
        if self.kind == "per_category":
            self.glob, _ = self._fit_lr(d)
            for c in CATS:
                s = d[d.category == c]
                if (s.label == 1).sum() < self.min_cls or (s.label == 0).sum() < self.min_cls:
                    if self.log:
                        self.log.warning(f"{self.cols}: category {c} has too few pairs -> global model used")
                    self.m[c] = self.glob
                else:
                    self.m[c], _ = self._fit_lr(s)
        else:
            self.glob, self.C = self._fit_lr(d)
        return self

    def score(self, d):
        s = np.full(len(d), np.nan)
        ok = d["_valid"].values
        if self.kind == "arcface_raw":
            s[ok] = d["direct_arc"].values[ok]
            return s
        if self.kind == "per_category":
            for c in CATS:
                k = ok & (d.category.values == c)
                if k.any():
                    s[k] = self.m[c].decision_function(self._X(d[k]))
            return s                                     # unknown categories (AgeDB without ages) stay NaN
        if self.kind == "global_gap":
            ok = ok & d["gap"].notna().values
        if ok.any():
            s[ok] = self.glob.decision_function(self._X(d[ok]))
        return s


# ----------------------------------------------------------------------------- decisions & metrics
def np_thr_per_cat(df, s, far_t, frr_t, min_imp=100, log=None):
    thr = {}
    for c in CATS:
        k = (df.category.values == c) & np.isfinite(s)
        y = df.label.values[k]
        if (y == 1).sum() < 20 or (y == 0).sum() < 20:
            continue
        thr[c] = M.np_thresholds(y, s[k], far_t, frr_t)
        if (y == 0).sum() < min_imp and log:
            log.warning(f"category {c}: only {(y == 0).sum()} calib impostors -> the {100 * (1 - far_t):.0f}th percentile is noisy")
    return thr


def np_thr_pooled(df, s, far_t, frr_t):
    k = np.isfinite(s)
    return M.np_thresholds(df.label.values[k], s[k], far_t, frr_t)


def decide(df, s, thr, pooled=None):
    d = np.full(len(df), np.nan)
    for c in CATS:
        k = (df.category.values == c) & np.isfinite(s)
        t = pooled if pooled is not None else thr.get(c)
        if t is not None and k.any():
            d[k] = M.three_class(s[k], t[0], t[1])
    return d


def eval_block(df, s, thr, category, pooled=None, far_t=0.01):
    k = np.isfinite(s) & (np.ones(len(df), bool) if category == "all" else (df.category.values == category))
    if k.sum() == 0 or len(np.unique(df.label.values[k])) < 2:
        return None
    y, sc = df.label.values[k], s[k]
    sub = df[k]
    dec = decide(sub, sc, thr, pooled)
    kd = np.isfinite(dec)
    row = dict(n_gen=int((y == 1).sum()), n_imp=int((y == 0).sum()), auc=M.auc(y, sc), eer=M.eer(y, sc)[0],
               tar_far1=M.tar_at_far(y, sc, 0.01), tar_far01=M.tar_at_far(y, sc, 0.001))
    if kd.any():
        r = M.three_class_report(y[kd], dec[kd])
        row.update(far=r["far"], far_lo=r["far_ci"][0], far_hi=r["far_ci"][1], frr=r["frr"], frr_lo=r["frr_ci"][0],
                   frr_hi=r["frr_ci"][1], review_rate=r["review_rate"], fdr=r["fdr_of_accepted"], accept_rate=r["accept_rate"],
                   n_decided_pairs=int(kd.sum()))
    return row


# ----------------------------------------------------------------------------- bootstrap
class ClusterIdx:
    def __init__(self, clusters):
        c = pd.Series(clusters.astype(str))
        self.groups = [g.values for _, g in c.groupby(c).groups.items()]

    def sample(self, rng):
        pick = rng.integers(0, len(self.groups), len(self.groups))
        return np.concatenate([self.groups[i] for i in pick])


def boot_auc(y, s, clusters, n_boot, seed):
    ci = ClusterIdx(clusters)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n_boot):
        i = ci.sample(rng)
        if len(np.unique(y[i])) == 2:
            v.append(M.auc(y[i], s[i]))
    lo, hi = np.quantile(v, [0.025, 0.975]) if v else (np.nan, np.nan)
    return M.auc(y, s), float(lo), float(hi)


def paired_auc_diff(y, s_a, s_b, clusters, n_boot, seed):
    """AUC(a) - AUC(b) with the SAME person-cluster resamples.
    Returns (diff, ci_lo, ci_hi, p_norm, p_boot):
      p_norm = 2*sf(|diff|/bootstrap_SE)  (no resolution floor, usable after Holm correction)
      p_boot = share-of-resamples p (floor 1/(n_boot+1); reported for transparency)"""
    from scipy.stats import norm
    ci = ClusterIdx(clusters)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = ci.sample(rng)
        if len(np.unique(y[i])) == 2:
            d.append(M.auc(y[i], s_a[i]) - M.auc(y[i], s_b[i]))
    d = np.array(d)
    d0 = M.auc(y, s_a) - M.auc(y, s_b)
    se = d.std(ddof=1) if len(d) > 2 else np.nan
    p_norm = float(2 * norm.sf(abs(d0) / se)) if se and np.isfinite(se) and se > 0 else (0.0 if d0 != 0 else 1.0)
    p_boot = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1.0 / (len(d) + 1))
    return d0, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), p_norm, float(p_boot)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def md_table(df, floatfmt=3):
    if df.empty:
        return "_(empty)_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if (isinstance(v, float) and not np.isfinite(v)) else str(v)) for v in r) + " |")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--combos", nargs="+", default=None)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--far", type=float, default=0.01)
    ap.add_argument("--frr", type=float, default=0.05)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fit-hard", action="store_true",
                    help="fit fusion on morph_fusion_fit + its hard impostors (needs pairs_morph_fusion_fit_hard.csv + scores)")
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    log = get_logger("10_fuse_eval", cfg["paths"]["log_dir"])
    out = a.out or os.path.join(wd, "results")
    os.makedirs(out, exist_ok=True)
    seed = cfg["seed"]
    combos_req = a.combos or cfg.get("evaluation", {}).get("combos") or DEFAULT_COMBOS

    with step(log, "load pairs + scores"):
        names = ["morph_fusion_fit", "morph_fusion_fit_hard", "morph_calib", "morph_calib_hard", "morph_test", "morph_test_hard", "fgnet", "fgnet_hard", "agedb"]
        D = {n: load_set(wd, n, log) for n in names}
        D = {k: v for k, v in D.items() if v is not None}
        if "morph_fusion_fit" not in D or "morph_calib" not in D or "morph_test" not in D:
            raise SystemExit("need morph_fusion_fit, morph_calib and morph_test pairs+scores (run steps 01, 02, 06)")

    def have(combo):
        return all(any(c in d.columns and d[c].notna().any() for d in D.values()) for c in view_cols(combo))
    combos = [c for c in combos_req if have(c)]
    skipped = [c for c in combos_req if c not in combos]
    if skipped:
        log.warning(f"combos skipped (view scores not available): {skipped}")
    all_cols = sorted({c for cb in combos for c in view_cols(cb)})
    log.info(f"combos evaluated: {combos}")

    # common pair set per dataset (valid for every view used) -----------------------------------
    cov = []
    for n, d in D.items():
        cm = common_mask(d, all_cols) & d["direct_arc"].notna().values
        cov.append(dict(set=n, n_pairs=len(d), common=int(cm.sum()), coverage=float(cm.mean())))
        D[n] = prepare(d[cm].reset_index(drop=True), all_cols)
    cov = pd.DataFrame(cov)
    cov.to_csv(os.path.join(out, "coverage.csv"), index=False)
    log.info("common-pair-set coverage:\n" + cov.to_string(index=False))

    # shortcut checks (label should NOT be predictable from the gap or the category) --------------
    sc = []
    for n, d in D.items():
        g = d["gap"].values.astype(float)
        k = np.isfinite(g)
        if k.sum() > 50 and len(np.unique(d.label[k])) == 2:
            sc.append(dict(set=n, gap_only_auc=M.auc(d.label.values[k], g[k]),
                           genuine_frac_by_cat=json.dumps({c: round(float(d[d.category == c].label.mean()), 3) for c in CATS if (d.category == c).any()})))
    pd.DataFrame(sc).to_csv(os.path.join(out, "shortcut_checks.csv"), index=False)
    log.info("shortcut checks (gap-only AUC should be ~0.5):\n" + pd.DataFrame(sc).to_string(index=False))

    # models ---------------------------------------------------------------------------------------
    specs = [("arcface_raw", "direct")]
    for cb in combos:
        specs += [("per_category", cb), ("global", cb), ("global_gap", cb)]
    rows, cal_rows, thr_rows = [], [], []
    scores = {}     # (kind, combo) -> {set: score array}
    models = {}
    fit_df = D["morph_fusion_fit"]
    if a.fit_hard:
        fh = D.get("morph_fusion_fit_hard")
        if fh is None:
            raise SystemExit("--fit-hard needs pairs_morph_fusion_fit_hard.csv and its scores (steps 05 --names morph_fusion_fit, 03, 02, 06)")
        extra = fh[(fh.label == 0) & fh._valid]
        fit_df = pd.concat([fit_df, extra], ignore_index=True)
        log.info(f"--fit-hard: fit set = {len(D['morph_fusion_fit'])} std pairs + {len(extra)} hard impostors")
    with step(log, "fit models on morph_fusion_fit" + (" + hard impostors" if a.fit_hard else "")):
        for kind, cb in specs:
            m = Model(kind, view_cols(cb), log=log).fit(fit_df)
            models[(kind, cb)] = m
            scores[(kind, cb)] = {n: m.score(d) for n, d in D.items()}

    settings = [("std", "morph_calib", "morph_test"), ("hard", "morph_calib_hard", "morph_test_hard"),
                ("std->hard", "morph_calib", "morph_test_hard")]
    with step(log, "thresholds + evaluation"):
        for (kind, cb) in specs:
            S = scores[(kind, cb)]
            for tag, cal, tst in settings:
                if cal not in D or tst not in D:
                    continue
                thr = np_thr_per_cat(D[cal], S[cal], a.far, a.frr, log=log)
                for c, t in thr.items():
                    thr_rows.append(dict(kind=kind, combo=cb, calib=cal, category=c, t_accept=t[0], t_reject=t[1]))
                for cat in ["all"] + CATS:
                    r = eval_block(D[tst], S[tst], thr, cat, far_t=a.far)
                    if r:
                        rows.append(dict(dataset=tst, setting=f"zero_shot[{tag}]", category=cat, model=kind, combo=cb, **r))
            # cross-domain: zero-shot with MORPH std thresholds, then recalibrated on 20% of the target
            thr = np_thr_per_cat(D["morph_calib"], S["morph_calib"], a.far, a.frr)
            for tgt in ("fgnet", "fgnet_hard", "agedb"):
                if tgt not in D:
                    continue
                known = D[tgt].category.isin(CATS).any()
                if known:
                    for cat in ["all"] + CATS:
                        r = eval_block(D[tgt], S[tgt], thr, cat, far_t=a.far)
                        if r:
                            rows.append(dict(dataset=tgt, setting="zero_shot[std]", category=cat, model=kind, combo=cb, **r))
                s_t = S[tgt]
                ok = np.isfinite(s_t)
                if ok.sum() < 100:
                    continue
                cl = D[tgt].cluster.astype(str).values
                rng = np.random.default_rng(seed)
                uc = np.unique(cl[ok])
                rec_c = set(rng.choice(uc, max(1, int(0.2 * len(uc))), replace=False))
                is_rec = np.array([c in rec_c for c in cl])
                cal_d, ev_d = D[tgt][is_rec & ok].reset_index(drop=True), D[tgt][~is_rec & ok].reset_index(drop=True)
                if len(np.unique(cal_d.label)) < 2 or len(np.unique(ev_d.label)) < 2:
                    continue
                pooled = np_thr_pooled(cal_d, s_t[is_rec & ok], a.far, a.frr)
                ev_df = ev_d.copy()
                if not known:
                    ev_df["category"] = "large"            # unknown-age pairs: one pooled category for AgeDB
                r = eval_block(ev_df, s_t[~is_rec & ok], {}, "all", pooled=pooled, far_t=a.far)
                if r:
                    rows.append(dict(dataset=tgt, setting="recalibrated_20pct", category="all", model=kind, combo=cb, **r))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "results_all.csv"), index=False)
    pd.DataFrame(thr_rows).to_csv(os.path.join(out, "thresholds.csv"), index=False)
    log.info(f"results rows: {len(res)}")

    # bootstrap CIs + paired tests vs ArcFace on EVERY test set (person clusters). morph_test (std) is saturated on clean
    # MORPH, so the informative sets are morph_test_hard, fgnet and fgnet_hard. Holm within (dataset, model family).
    with step(log, f"person-cluster bootstrap (n={a.n_boot})"):
        ci_rows, pt_rows, inc_rows = [], [], []
        base_all = scores[("arcface_raw", "direct")]
        for ds in [n for n in ("morph_test", "morph_test_hard", "fgnet", "fgnet_hard", "agedb") if n in D]:
            t = D[ds]
            y_all, cl_all = t.label.values, t.cluster.astype(str).values
            base = base_all[ds]
            cats = ["all", "large"] + (["medium", "small"] if ds != "morph_test" else [])
            for cat in cats:
                k = np.isfinite(base) & (np.ones(len(t), bool) if cat == "all" else (t.category.values == cat))
                if k.sum() < 50 or len(np.unique(y_all[k])) < 2:
                    log.info(f"bootstrap skipped: {ds}/{cat} has {int(k.sum())} usable pairs")
                    continue
                for (kind, cb) in specs:
                    s_ = scores[(kind, cb)][ds]
                    kk = k & np.isfinite(s_)
                    if kk.sum() < 50 or len(np.unique(y_all[kk])) < 2:
                        log.info(f"bootstrap skipped: {ds}/{cat}/{kind}/{cb} has {int(kk.sum())} finite-score pairs")
                        continue
                    p, lo, hi = boot_auc(y_all[kk], s_[kk], cl_all[kk], a.n_boot, seed)
                    ci_rows.append(dict(dataset=ds, category=cat, model=kind, combo=cb, auc=p, auc_lo=lo, auc_hi=hi, n_pairs=int(kk.sum()),
                                        n_clusters=int(len(np.unique(cl_all[kk])))))
                    if (kind, cb) != ("arcface_raw", "direct"):
                        d, lo, hi, pv, pb = paired_auc_diff(y_all[kk], s_[kk], base[kk], cl_all[kk], a.n_boot, seed)
                        pt_rows.append(dict(dataset=ds, category=cat, model=kind, combo=cb, auc_diff_vs_arcface=d, lo=lo, hi=hi, p=pv,
                                            p_boot=pb, n_pairs=int(kk.sum()), n_clusters=int(len(np.unique(cl_all[kk])))))
                    if cb != "direct" and (kind, "direct") in scores:
                        # incremental value of the added view over the SAME fusion model with only the direct view
                        sd = scores[(kind, "direct")][ds]
                        k2 = kk & np.isfinite(sd)
                        if k2.sum() >= 50 and len(np.unique(y_all[k2])) >= 2:
                            d2, lo2, hi2, pv2, pb2 = paired_auc_diff(y_all[k2], s_[k2], sd[k2], cl_all[k2], a.n_boot, seed)
                            inc_rows.append(dict(dataset=ds, category=cat, model=kind, combo=cb, auc_diff_vs_direct=d2, lo=lo2, hi=hi2, p=pv2,
                                                 p_boot=pb2, n_pairs=int(k2.sum()), n_clusters=int(len(np.unique(cl_all[k2])))))
        ci = pd.DataFrame(ci_rows)
        pt = pd.DataFrame(pt_rows)
        if not pt.empty:
            # Holm within each (dataset, model family): per_category / global / global_gap are corrected separately.
            pt["p_holm"] = np.nan
            for _, g in pt.groupby(["dataset", "model"]):
                pt.loc[g.index, "p_holm"] = holm(g["p"].values)
            pt["supported_gain"] = (pt["lo"] > 0) & (pt["p_holm"] < 0.05)
        ci.to_csv(os.path.join(out, "auc_ci.csv"), index=False)
        pt.to_csv(os.path.join(out, "paired_tests_vs_arcface.csv"), index=False)
        inc = pd.DataFrame(inc_rows)
        if not inc.empty:
            inc["p_holm"] = np.nan
            for _, g in inc.groupby(["dataset", "model"]):
                inc.loc[g.index, "p_holm"] = holm(g["p"].values)
            inc["supported_gain"] = (inc["lo"] > 0) & (inc["p_holm"] < 0.05)
            inc["supported_loss"] = (inc["hi"] < 0) & (inc["p_holm"] < 0.05)
        inc.to_csv(os.path.join(out, "paired_tests_increment_vs_direct.csv"), index=False)

    # calibration (Platt on calib, ECE/Brier on test) --------------------------------------------
    with step(log, "calibration"):
        for (kind, cb) in specs:
            if kind == "arcface_raw":
                continue
            S = scores[(kind, cb)]
            kc, kt = np.isfinite(S["morph_calib"]), np.isfinite(S["morph_test"])
            yc, yt = D["morph_calib"].label.values[kc], D["morph_test"].label.values[kt]
            if len(np.unique(yc)) < 2:
                continue
            raw = 1 / (1 + np.exp(-S["morph_test"][kt]))
            platt = LogisticRegression(C=1e6, max_iter=1000).fit(S["morph_calib"][kc].reshape(-1, 1), yc)
            cal = platt.predict_proba(S["morph_test"][kt].reshape(-1, 1))[:, 1]
            cal_rows.append(dict(model=kind, combo=cb, brier_raw=brier_score_loss(yt, raw), ece_raw=ece(yt, raw),
                                 brier_platt=brier_score_loss(yt, cal), ece_platt=ece(yt, cal)))
        pd.DataFrame(cal_rows).to_csv(os.path.join(out, "calibration.csv"), index=False)

    # impostor drift + IPS per category (editors) ------------------------------------------------
    with step(log, "impostor drift / identity preservation"):
        drift = []
        t = D["morph_test"]
        for e in ("sam", "fading"):
            col = f"{e}_arc_mean"
            if col not in t or t[col].isna().all():
                continue
            for cat in CATS:
                for lab in (0, 1):
                    k = (t.category == cat) & (t.label == lab)
                    if k.sum():
                        drift.append(dict(editor=e, category=cat, label=lab, n=int(k.sum()),
                                          direct=float(t.direct_arc[k].mean()), edited=float(t[col][k].mean()),
                                          drift=float((t[col] - t.direct_arc)[k].mean()),
                                          ips=float(t[f"{e}_ips"][k].mean()) if f"{e}_ips" in t else np.nan))
        pd.DataFrame(drift).to_csv(os.path.join(out, "impostor_drift.csv"), index=False)

    # coefficients (person-cluster bootstrap) for the richest per-category model ------------------
    with step(log, "coefficient bootstrap"):
        rich = max(combos, key=lambda c: len(view_cols(c)))
        cols = view_cols(rich)
        fit = D["morph_fusion_fit"]
        fit = fit[fit._valid]
        rng = np.random.default_rng(seed)
        coef_rows = []
        for c in CATS:
            s = fit[fit.category == c].reset_index(drop=True)
            if len(s) < 60 or len(np.unique(s.label)) < 2:
                continue
            ci_ = ClusterIdx(s.cluster.values)
            B = []
            for _ in range(min(a.n_boot, 300)):
                i = ci_.sample(rng)
                if len(np.unique(s.label.values[i])) < 2:
                    continue
                pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(s[cols].values[i], s.label.values[i])
                B.append(pipe[-1].coef_[0])
            B = np.array(B)
            for j, col in enumerate(cols):
                coef_rows.append(dict(combo=rich, category=c, feature=col, coef_mean=B[:, j].mean(),
                                      lo=np.quantile(B[:, j], .025), hi=np.quantile(B[:, j], .975),
                                      n_gen=int((s.label == 1).sum()), n_imp=int((s.label == 0).sum())))
        pd.DataFrame(coef_rows).to_csv(os.path.join(out, "coefficients_bootstrap.csv"), index=False)

    # risk-coverage curves (large gap) --------------------------------------------------------------
    with step(log, "risk-coverage curves"):
        rcs = []
        t = D["morph_test"]
        for (kind, cb) in specs:
            if kind not in ("arcface_raw", "per_category"):
                continue
            s = scores[(kind, cb)]["morph_test"]
            for cat in ["all", "large"]:
                k = np.isfinite(s) & (np.ones(len(t), bool) if cat == "all" else (t.category.values == cat))
                if k.sum() > 50 and len(np.unique(t.label.values[k])) == 2:
                    for r in M.risk_coverage(t.label.values[k], s[k]):
                        rcs.append(dict(model=kind, combo=cb, category=cat, **r))
        pd.DataFrame(rcs).to_csv(os.path.join(out, "risk_coverage.csv"), index=False)

    # report ----------------------------------------------------------------------------------------
    with step(log, "write report.md"):
        L = ["# Results (auto-generated by scripts/10_fuse_evaluate.py)\n",
             f"Thresholds: NP FAR<={a.far}, FRR<={a.frr}, per category, from calibration split. Bootstrap: person clusters, n={a.n_boot}.\n",
             "## Coverage of the common pair set\n", md_table(cov),
             "## Shortcut checks (gap-only AUC should be ~0.5)\n", md_table(pd.DataFrame(sc))]
        if not ci.empty:
            L += ["## AUC with person-cluster CI (morph_test, std impostors)\n", md_table(ci.sort_values(["category", "auc"], ascending=[True, False]))]
        if not pt.empty:
            L += ["## Paired AUC difference vs ArcFace-only (p = normal approximation from the bootstrap SE; Holm within each model family; supported_gain requires CI>0 and p_holm<0.05)\n",
                  md_table(pt.sort_values("auc_diff_vs_arcface", ascending=False))]
        if not res.empty:
            for ds, st in [("morph_test", "zero_shot[std]"), ("morph_test_hard", "zero_shot[hard]"), ("morph_test_hard", "zero_shot[std->hard]"),
                           ("fgnet", "zero_shot[std]"), ("fgnet", "recalibrated_20pct"), ("agedb", "zero_shot[std]"), ("agedb", "recalibrated_20pct")]:
                sub = res[(res.dataset == ds) & (res.setting == st) & (res.model.isin(["arcface_raw", "per_category"]))]
                if len(sub):
                    cols_ = ["category", "model", "combo", "n_gen", "n_imp", "auc", "eer", "far", "frr", "review_rate", "fdr"]
                    L += [f"## {ds} / {st}\n", md_table(sub[[c for c in cols_ if c in sub]].sort_values(["category", "auc"], ascending=[True, False]))]
        if cal_rows:
            L += ["## Calibration on morph_test (Platt fitted on calib)\n", md_table(pd.DataFrame(cal_rows))]
        if drift:
            L += ["## Impostor drift after editing (edited - direct)\n", md_table(pd.DataFrame(drift))]
        L += ["\nFiles: results_all.csv, auc_ci.csv, paired_tests_vs_arcface.csv, thresholds.csv, calibration.csv, "
              "impostor_drift.csv, coefficients_bootstrap.csv, risk_coverage.csv, coverage.csv, shortcut_checks.csv\n"]
        open(os.path.join(out, "report.md"), "w").write("\n".join(L))
        log.info(f"report: {os.path.join(out, 'report.md')}")


if __name__ == "__main__":
    main()
