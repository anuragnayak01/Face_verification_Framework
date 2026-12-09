#!/usr/bin/env python
"""Step 12 - extra analyses requested in the reviews. CPU only; reads saved pairs, scores, embeddings (no GPU, no retraining).

Sections (select with --sections; default = all):
  metrics   ROC-derived metrics per dataset x gap category x score: AUC, EER, TAR@1%FAR, TAR@0.1%FAR, d'  (person-cluster bootstrap CIs)
  curves    ROC and DET curve points (csv) + figure                                     [R5, R8, R10, editor: standard metrics]
  cosines   raw cosine distributions (genuine / impostor, by gap category) for ArcFace and the 2nd recogniser  [R6, R10 negative-cosine check]
  drift     effect of SAM editing on impostor/genuine scores and on FAR/TAR at fixed thresholds              [R10 Q4, R14]
  ips       identity preservation of the edits (ArcFace and 2nd recogniser)                                  [R1, R10, R14]
  groups    performance by gender (and race/ethnicity if the image table has it)                             [R10 Q8, R14]
  gapnoise  sensitivity of the gap-aware model to errors in the age gap                                      [R10 Q1, R12]
  agebins   AUC by the age of the younger face                                                               [R14 Q6]
  probe     age-leakage probe on RAW ArcFace embeddings (reference for the AFN claim)
  mcnemar   McNemar tests + cluster-bootstrap accuracy differences at the accept threshold                   [R5]

Thresholds for 'drift' and 'mcnemar' come from CALIBRATION impostors (99th percentile), never from the test set.
Outputs: <work>/results_extra/*.csv, figures *.png (if matplotlib is available), report_extra.md
"""
import os
import sys
import json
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
from common import metrics as M  # noqa: E402

F = importlib.import_module("10_fuse_evaluate")      # reuse the exact loaders and fusion models of the main evaluation
CATS = ["small", "medium", "large"]
TEST_SETS = ["morph_test", "morph_test_hard", "fgnet", "fgnet_hard"]
CALIB_FOR = {"morph_test": "morph_calib", "morph_test_hard": "morph_calib_hard", "fgnet": "morph_calib", "fgnet_hard": "morph_calib_hard"}
ALL_SECTIONS = ["metrics", "curves", "cosines", "drift", "ips", "groups", "gapnoise", "agebins", "probe", "mcnemar"]
MIN_CLASS = 25            # fewer genuine or impostor pairs than this -> category not reported (too unstable)


# ----------------------------------------------------------------------------- statistics helpers
def roc_stats(y, s):
    """AUC, EER, TAR@1%FAR, TAR@0.1%FAR (NaN when fewer than 5 impostor false accepts are resolvable), d'."""
    far, tar, th = M.roc_points(y, s)
    n_imp = int((np.asarray(y) == 0).sum())
    f0, t0 = np.r_[0, far], np.r_[0, tar]
    frr = 1 - tar
    i = int(np.argmin(np.abs(far - frr)))

    def tar_at(ft):
        ok = far <= ft
        return float(tar[ok].max()) if ok.any() else 0.0
    return dict(auc=float(np.trapezoid(t0, f0)), eer=float((far[i] + frr[i]) / 2), tar_far1pct=tar_at(0.01),
                tar_far01pct=tar_at(0.001) if n_imp * 0.001 >= 5 else np.nan, dprime=M.dprime(y, s))


def boot(y, s, cl, stat_fn, n_boot, seed=42, alpha=0.05):
    """Person-cluster bootstrap of stat_fn(y, s) -> dict (or float). Returns {key: (point, lo, hi)}."""
    point = stat_fn(y, s)
    scalar = not isinstance(point, dict)
    if scalar:
        point = {"v": point}
    codes, uniq = pd.factorize(pd.Series(cl).astype(str))
    order = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes))]
    idx_by = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in point}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ii = np.concatenate([idx_by[p] for p in pick])
        yy, ss = y[ii], s[ii]
        if yy.min() == yy.max():
            continue
        try:
            r = stat_fn(yy, ss)
        except Exception:
            continue
        r = {"v": r} if scalar else r
        for k in point:
            if np.isfinite(r[k]):
                vals[k].append(r[k])
    out = {}
    for k, p in point.items():
        v = np.array(vals[k])
        lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2]) if len(v) >= 20 else (np.nan, np.nan)
        out[k] = (float(p), float(lo), float(hi))
    return out


def table_exists(path):
    """True for the .parquet path or its CSV fallback (see common/tableio.py)."""
    return os.path.exists(path) or os.path.exists(path[:-len(".parquet")] + ".csv")


def cat_mask(d, cat):
    return np.ones(len(d), bool) if cat == "all" else (d.category.values == cat)


def usable(y):
    return (y == 1).sum() >= MIN_CLASS and (y == 0).sum() >= MIN_CLASS


# ----------------------------------------------------------------------------- loading
def build(wd, log, fit_hard=False):
    names = ["morph_fusion_fit", "morph_fusion_fit_hard", "morph_calib", "morph_calib_hard"] + TEST_SETS
    raw = {n: F.load_set(wd, n, log) for n in names}
    raw = {k: v for k, v in raw.items() if v is not None}
    if "morph_fusion_fit" not in raw:
        raise SystemExit("need pairs/scores for morph_fusion_fit (steps 01, 02, 06)")
    cols = ["direct_arc"]
    prep = {k: F.prepare(v, cols) for k, v in raw.items()}
    fit = prep["morph_fusion_fit"]
    if fit_hard and "morph_fusion_fit_hard" in prep:
        h = prep["morph_fusion_fit_hard"]
        fit = pd.concat([fit, h[(h.label == 0) & h._valid]], ignore_index=True)
        log.info("fusion fitted on standard + hard impostors (--fit-hard)")
    model = F.Model("global_gap", cols, log=log).fit(fit)
    S = {}
    for k, d in prep.items():
        sc = {"arcface_raw": F.Model("arcface_raw", cols).score(d), "global_gap": model.score(d)}
        if "sam_arc_mean" in raw[k]:
            sc["sam_arc_mean"] = raw[k]["sam_arc_mean"].values.astype(float)
        if "direct_arc2" in raw[k]:
            sc["direct_arc2"] = raw[k]["direct_arc2"].values.astype(float)
        S[k] = sc
    return raw, prep, S, model


# ----------------------------------------------------------------------------- sections
def sec_metrics(raw, S, out, n_boot, log):
    rows = []
    for ds in TEST_SETS:
        if ds not in raw:
            continue
        d = raw[ds]
        for cat in ["all"] + CATS:
            k0 = cat_mask(d, cat)
            for name, s in S[ds].items():
                kk = k0 & np.isfinite(s)
                y = d.label.values[kk].astype(int)
                if not usable(y):
                    continue
                r = boot(y, s[kk], d.cluster.values[kk], roc_stats, n_boot)
                row = dict(dataset=ds, category=cat, score=name, n_gen=int((y == 1).sum()), n_imp=int((y == 0).sum()),
                           n_clusters=len(set(d.cluster.values[kk].astype(str))))
                for m, (p, lo, hi) in r.items():
                    row.update({m: p, f"{m}_lo": lo, f"{m}_hi": hi})
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "verification_metrics.csv"), index=False)
    log.info("verification metrics (all gaps):\n" + df[df.category == "all"][["dataset", "score", "auc", "eer", "tar_far1pct", "tar_far01pct", "dprime"]].round(4).to_string(index=False))
    return df


def sec_curves(raw, S, out, log):
    pts = []
    for ds in TEST_SETS:
        if ds not in raw:
            continue
        d = raw[ds]
        for name in ("arcface_raw", "global_gap"):
            s = S[ds].get(name)
            if s is None:
                continue
            k = np.isfinite(s)
            y = d.label.values[k].astype(int)
            if not usable(y):
                continue
            far, tar, _ = M.roc_points(y, s[k])
            step_ = max(1, len(far) // 400)
            for f, t in list(zip(far, tar))[::step_]:
                pts.append(dict(dataset=ds, score=name, far=f, tar=t, frr=1 - t))
    df = pd.DataFrame(pts)
    df.to_csv(os.path.join(out, "roc_det_points.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sets = [s for s in TEST_SETS if s in set(df.dataset)] if len(df) else []
        if sets:
            fig, ax = plt.subplots(2, len(sets), figsize=(4 * len(sets), 7), squeeze=False)
            for j, ds in enumerate(sets):
                for name, ls in (("arcface_raw", "-"), ("global_gap", "--")):
                    g = df[(df.dataset == ds) & (df.score == name)]
                    ax[0, j].plot(g.far.clip(lower=1e-4), g.tar, ls, label=name)
                    ax[1, j].plot(g.far.clip(lower=1e-4), g.frr.clip(lower=1e-4), ls, label=name)
                ax[0, j].set_xscale("log"); ax[0, j].set_title(f"{ds}: ROC"); ax[0, j].set_xlabel("FAR"); ax[0, j].set_ylabel("TAR")
                ax[1, j].set_xscale("log"); ax[1, j].set_yscale("log"); ax[1, j].set_title(f"{ds}: DET"); ax[1, j].set_xlabel("FAR"); ax[1, j].set_ylabel("FRR")
                ax[0, j].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(out, "roc_det.png"), dpi=150)
            plt.close(fig)
    except Exception as e:
        log.warning(f"figure skipped: {e}")


def sec_cosines(raw, out, log):
    rows = []
    for ds, d in raw.items():
        for col in ("direct_arc", "direct_arc2"):
            if col not in d:
                continue
            for cat in ["all"] + CATS:
                k0 = cat_mask(d, cat) & d[col].notna().values
                for lab in (1, 0):
                    v = d[col].values[k0 & (d.label.values == lab)].astype(float)
                    if len(v) < 5:
                        continue
                    rows.append(dict(dataset=ds, score=col, category=cat, label="genuine" if lab else "impostor", n=len(v),
                                     mean=v.mean(), std=v.std(), q05=np.quantile(v, .05), q50=np.median(v), q95=np.quantile(v, .95),
                                     frac_negative=float((v < 0).mean())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "cosine_distributions.csv"), index=False)
    if len(df):
        g = df.pivot_table(index=["dataset", "score", "category"], columns="label", values="mean").reset_index()
        if {"genuine", "impostor"} <= set(g.columns):
            g["genuine_above_impostor"] = g.genuine > g.impostor
            g.to_csv(os.path.join(out, "cosine_genuine_vs_impostor_means.csv"), index=False)
            log.info("mean raw cosine, genuine vs impostor (genuine must be ABOVE impostor; negative genuine means would show here):\n"
                     + g.round(4).to_string(index=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sets = [s for s in TEST_SETS if s in raw and "direct_arc" in raw[s]]
        if sets:
            fig, ax = plt.subplots(2, len(sets), figsize=(4 * len(sets), 6), squeeze=False)
            for j, ds in enumerate(sets):
                d = raw[ds]
                for i, cat in enumerate(("all", "large")):
                    k0 = cat_mask(d, cat) & d["direct_arc"].notna().values
                    for lab, nm in ((1, "genuine"), (0, "impostor")):
                        v = d["direct_arc"].values[k0 & (d.label.values == lab)]
                        if len(v):
                            ax[i, j].hist(v, bins=50, alpha=0.55, density=True, label=nm)
                    ax[i, j].set_title(f"{ds} ({cat} gaps)"); ax[i, j].set_xlabel("raw ArcFace cosine"); ax[i, j].axvline(0, color="k", lw=0.5)
                    ax[i, j].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(out, "cosine_distributions.png"), dpi=150)
            plt.close(fig)
    except Exception as e:
        log.warning(f"figure skipped: {e}")


def fixed_threshold(S, calib, name, q=0.99):
    """Accept threshold = q-quantile of CALIBRATION impostor scores of THIS score."""
    s = S[calib].get(name)
    if s is None:
        return None
    return s, np.nanquantile(s[np.isfinite(s) & (RAW[calib].label.values == 0)], q)


def sec_drift(raw, S, out, log):
    rows, op = [], []
    for ds in TEST_SETS:
        if ds not in raw or "sam_arc_mean" not in raw[ds]:
            continue
        d = raw[ds]
        delta = (d["sam_arc_mean"] - d["direct_arc"]).values.astype(float)
        for cat in ["all"] + CATS:
            k0 = cat_mask(d, cat) & np.isfinite(delta)
            for lab in (0, 1):
                v = delta[k0 & (d.label.values == lab)]
                if len(v) < 20:
                    continue
                rows.append(dict(dataset=ds, category=cat, label="genuine" if lab else "impostor", n=len(v), mean_delta=v.mean(),
                                 median_delta=np.median(v), p95_delta=np.quantile(v, .95), frac_increased=float((v > 0).mean())))
        calib = CALIB_FOR[ds]
        if calib not in raw or "sam_arc_mean" not in S.get(calib, {}):
            continue
        for name in ("arcface_raw", "sam_arc_mean"):
            thr = fixed_threshold(S, calib, name)
            if thr is None:
                continue
            _, t = thr
            s = S[ds][name]
            for cat in ["all"] + CATS:
                k = cat_mask(d, cat) & np.isfinite(s)
                y = d.label.values[k]
                if not usable(y.astype(int)):
                    continue
                op.append(dict(dataset=ds, calibration=calib, category=cat, score=name, threshold=t, n_imp=int((y == 0).sum()),
                               far=float((s[k][y == 0] >= t).mean()), tar=float((s[k][y == 1] >= t).mean())))
    pd.DataFrame(rows).to_csv(os.path.join(out, "sam_impostor_drift.csv"), index=False)
    df = pd.DataFrame(op)
    df.to_csv(os.path.join(out, "sam_far_at_fixed_threshold.csv"), index=False)
    if len(df):
        log.info("FAR/TAR at the calibration 99th-percentile impostor threshold (ArcFace vs SAM score):\n"
                 + df[df.category == "all"][["dataset", "score", "far", "tar"]].round(4).to_string(index=False))


def sec_ips(raw, out, log):
    rows = []
    for ds in TEST_SETS:
        if ds not in raw:
            continue
        d = raw[ds]
        for col in ("sam_ips", "sam_ips2"):
            if col not in d:
                continue
            for cat in ["all"] + CATS:
                for lab in (1, 0):
                    v = d[col].values[cat_mask(d, cat) & d[col].notna().values & (d.label.values == lab)].astype(float)
                    if len(v) < 20:
                        continue
                    rows.append(dict(dataset=ds, recogniser="ArcFace (scoring model)" if col == "sam_ips" else "second recogniser (independent)",
                                     category=cat, label="genuine" if lab else "impostor", n=len(v), mean=v.mean(), q05=np.quantile(v, .05),
                                     q50=np.median(v), q95=np.quantile(v, .95)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "sam_identity_preservation.csv"), index=False)
    if len(df):
        log.info("identity preservation of SAM edits (cosine original vs edited):\n"
                 + df[df.category == "all"].round(3).to_string(index=False))


def sec_groups(raw, S, out, wd, n_boot, log):
    ip = os.path.join(wd, "images.parquet")
    if not table_exists(ip):
        log.warning("images.parquet missing -> groups skipped")
        return
    im = read_table(ip).drop_duplicates(["dataset", "image_id"])
    im["image_id"] = im["image_id"].astype(str)
    attrs = [c for c in ("gender", "race", "ethnicity") if c in im.columns]
    if not attrs:
        log.warning("no gender/race column in images.parquet -> groups skipped")
        return
    rows = []
    for ds in TEST_SETS:
        if ds not in raw:
            continue
        d = raw[ds]
        src = im[im.dataset == ("morph" if ds.startswith("morph") else "fgnet")].set_index("image_id")
        for a in attrs:
            val = d["img1"].astype(str).map(src[a]) if a in src else pd.Series(np.nan, index=d.index)
            for g in sorted(val.dropna().unique(), key=str):
                for name in ("arcface_raw", "global_gap"):
                    s = S[ds][name]
                    k = (val.values == g) & np.isfinite(s)
                    y = d.label.values[k].astype(int)
                    if not usable(y):
                        continue
                    r = boot(y, s[k], d.cluster.values[k], roc_stats, max(50, n_boot // 4))
                    row = dict(dataset=ds, attribute=a, group=g, score=name, n_gen=int((y == 1).sum()), n_imp=int((y == 0).sum()))
                    for m in ("auc", "eer", "tar_far1pct"):
                        row.update({m: r[m][0], f"{m}_lo": r[m][1], f"{m}_hi": r[m][2]})
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "performance_by_group.csv"), index=False)
    if len(df):
        log.info("performance by group:\n" + df[["dataset", "attribute", "group", "score", "n_gen", "auc", "eer", "tar_far1pct"]].round(4).to_string(index=False))


def sec_gapnoise(prep, model, out, log, draws=5):
    rows = []
    rng = np.random.default_rng(7)
    for ds in TEST_SETS:
        if ds not in prep:
            continue
        d = prep[ds]
        ok = d["_valid"].values & d["gap"].notna().values
        y = d.label.values[ok].astype(int)
        if not usable(y):
            continue
        base = M.auc(y, d["direct_arc"].values[ok])
        for sigma in (0, 1, 2, 5, 10):
            aucs = []
            for _ in range(1 if sigma == 0 else draws):
                d2 = d.copy()
                d2["gap"] = np.clip(d["gap"].values.astype(float) + rng.normal(0, sigma, len(d)), 0, None)
                s = model.score(d2)
                aucs.append(M.auc(y, s[ok]))
            rows.append(dict(dataset=ds, gap_error_sd_years=sigma, auc_gap_aware=float(np.mean(aucs)), auc_sd=float(np.std(aucs)),
                             auc_arcface_raw=base, diff_vs_arcface=float(np.mean(aucs) - base)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "gap_error_sensitivity.csv"), index=False)
    if len(df):
        log.info("gap-aware model under noisy age gaps:\n" + df.round(4).to_string(index=False))


def sec_agebins(raw, S, out, n_boot, log):
    bins = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 200)]
    rows = []
    for ds in TEST_SETS:
        if ds not in raw:
            continue
        d = raw[ds]
        young = np.minimum(d.age1.values.astype(float), d.age2.values.astype(float))
        for lo, hi in bins:
            for name in ("arcface_raw", "global_gap", "sam_arc_mean"):
                s = S[ds].get(name)
                if s is None:
                    continue
                k = (young >= lo) & (young < hi) & np.isfinite(s)
                y = d.label.values[k].astype(int)
                if not usable(y):
                    continue
                r = boot(y, s[k], d.cluster.values[k], lambda a, b: M.auc(a, b), max(50, n_boot // 2))["v"]
                rows.append(dict(dataset=ds, younger_age=f"{lo}-{hi}", score=name, n_gen=int((y == 1).sum()), n_imp=int((y == 0).sum()),
                                 auc=r[0], auc_lo=r[1], auc_hi=r[2]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "auc_by_younger_age.csv"), index=False)
    if len(df):
        log.info("AUC by age of the younger face:\n" + df.round(4).to_string(index=False))


def sec_probe(wd, out, log):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from common.embeds import load_embeddings
    ip, sp = os.path.join(wd, "images.parquet"), os.path.join(wd, "splits.json")
    if not (table_exists(ip) and os.path.exists(sp)):
        log.warning("images.parquet / splits.json missing -> probe skipped")
        return
    emb = load_embeddings(wd, "orig", "buffalo_l", "canonical")
    if not emb:
        log.warning("no canonical buffalo_l embeddings -> probe skipped")
        return
    im = read_table(ip).drop_duplicates(["dataset", "image_id"])
    im["image_id"] = im["image_id"].astype(str)
    test_persons = set(map(str, json.load(open(sp)).get("test", [])))
    rows = []
    for name, sub in (("morph_test_persons", im[(im.dataset == "morph") & im.person.astype(str).isin(test_persons)]),
                      ("fgnet", im[im.dataset == "fgnet"])):
        sub = sub[sub.image_id.isin(emb) & sub.age.notna()]
        if len(sub) < 100:
            log.warning(f"probe: {name} has only {len(sub)} images with embeddings and ages -> skipped")
            continue
        X = np.stack([emb[i] for i in sub.image_id]).astype(float)
        ok = np.isfinite(X).all(axis=1)
        X, age, g = X[ok], sub.age.values[ok].astype(float), sub.person.astype(str).values[ok]
        if len(np.unique(g)) < 10 or len(X) < 100:
            continue
        cv = GroupKFold(5)
        pred = cross_val_predict(Ridge(alpha=1.0), X, age, groups=g, cv=cv)
        r2 = 1 - ((age - pred) ** 2).sum() / ((age - age.mean()) ** 2).sum()
        rng = np.random.default_rng(0)
        age0 = rng.permutation(age)                       # control: the SAME shuffled target for fitting and scoring
        pred0 = cross_val_predict(Ridge(alpha=1.0), X, age0, groups=g, cv=cv)
        rows.append(dict(set=name, n_images=len(X), n_persons=len(np.unique(g)), ridge_r2_raw_arcface=float(r2),
                         pearson_r=float(np.corrcoef(age, pred)[0, 1]), ridge_r2_shuffled_age_control=float(
                             1 - ((age0 - pred0) ** 2).sum() / ((age0 - age0.mean()) ** 2).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "age_probe_raw_embeddings.csv"), index=False)
    log.info("age-leakage probe on RAW ArcFace embeddings (GroupKFold by person):\n" + df.round(4).to_string(index=False)
             if len(df) else "probe: no usable set")


def sec_mcnemar(raw, S, out, n_boot, log):
    from scipy.stats import binomtest
    pairs = [("global_gap", "arcface_raw"), ("sam_arc_mean", "arcface_raw")]
    rows = []
    rng = np.random.default_rng(11)
    for ds in TEST_SETS:
        calib = CALIB_FOR.get(ds)
        if ds not in raw or calib not in raw:
            continue
        d = raw[ds]
        for a, b in pairs:
            if a not in S[ds] or b not in S[ds] or a not in S[calib] or b not in S[calib]:
                continue
            ta = fixed_threshold(S, calib, a)[1]
            tb = fixed_threshold(S, calib, b)[1]
            sa, sb = S[ds][a], S[ds][b]
            k = np.isfinite(sa) & np.isfinite(sb)
            y = d.label.values[k].astype(int)
            if not usable(y):
                continue
            ca = ((sa[k] >= ta) == (y == 1)).astype(float)
            cb = ((sb[k] >= tb) == (y == 1)).astype(float)
            n01, n10 = int(((ca == 1) & (cb == 0)).sum()), int(((ca == 0) & (cb == 1)).sum())
            p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else np.nan
            # accuracy difference with person-cluster bootstrap (McNemar's p ignores shared persons -> trust this CI)
            diff = ca - cb
            r = boot(y, diff, d.cluster.values[k], lambda yy, dd: float(np.mean(dd)), n_boot)["v"]
            rows.append(dict(dataset=ds, model_a=a, model_b=b, calibration=calib, n_pairs=int(k.sum()), acc_a=float(ca.mean()), acc_b=float(cb.mean()),
                             a_right_b_wrong=n01, a_wrong_b_right=n10, mcnemar_exact_p=p, acc_diff=r[0], acc_diff_lo=r[1], acc_diff_hi=r[2]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "mcnemar_accept_threshold.csv"), index=False)
    if len(df):
        log.info("McNemar at the calibration accept threshold (binary accept decision):\n" + df.round(4).to_string(index=False))


# ----------------------------------------------------------------------------- main
RAW = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--sections", nargs="+", default=ALL_SECTIONS, choices=ALL_SECTIONS)
    ap.add_argument("--fit-hard", action="store_true", help="fusion fitted on standard + hard impostors (needs pairs_morph_fusion_fit_hard)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    log = get_logger("12_extra", cfg["paths"]["log_dir"])
    out = a.out or os.path.join(wd, "results_extra")
    os.makedirs(out, exist_ok=True)
    global RAW
    with step(log, "load pairs, scores and fit the gap-aware fusion"):
        RAW, prep, S, model = build(wd, log, fit_hard=a.fit_hard)
    secs = set(a.sections)
    jobs = [("metrics", lambda: sec_metrics(RAW, S, out, a.n_boot, log)),
            ("curves", lambda: sec_curves(RAW, S, out, log)),
            ("cosines", lambda: sec_cosines(RAW, out, log)),
            ("drift", lambda: sec_drift(RAW, S, out, log)),
            ("ips", lambda: sec_ips(RAW, out, log)),
            ("groups", lambda: sec_groups(RAW, S, out, wd, a.n_boot, log)),
            ("gapnoise", lambda: sec_gapnoise(prep, model, out, log)),
            ("agebins", lambda: sec_agebins(RAW, S, out, a.n_boot, log)),
            ("probe", lambda: sec_probe(wd, out, log)),
            ("mcnemar", lambda: sec_mcnemar(RAW, S, out, a.n_boot, log))]
    for name, fn in jobs:
        if name in secs:
            with step(log, f"section {name}"):
                try:
                    fn()
                except Exception:
                    log.exception(f"section {name} FAILED (other sections continue)")
    files = sorted(f for f in os.listdir(out) if f.endswith((".csv", ".png")))
    with open(os.path.join(out, "report_extra.md"), "w") as f:
        f.write("# Extra analyses (step 12)\n\n" + "\n".join(f"- {x}" for x in files) + "\n")
    log.info(f"done; outputs in {out}: {files}")


if __name__ == "__main__":
    main()
