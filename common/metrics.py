"""All metrics in one place. FAR/FRR/FDR are defined ONCE here.

FAR = FP/(FP+TN)   FRR = FN/(FN+TP)   FDR = FP/(#accepted)   (never call FDR 'FAR')
"""
import numpy as np
from scipy.stats import beta


def confusion(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return tp, tn, fp, fn


def rates(y, pred):
    tp, tn, fp, fn = confusion(y, pred)
    far = fp / (fp + tn) if (fp + tn) else np.nan
    frr = fn / (fn + tp) if (fn + tp) else np.nan
    fdr = fp / (fp + tp) if (fp + tp) else np.nan
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, far=far, frr=frr, fdr=fdr, acc=acc)


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def roc_points(y, score):
    """Return thresholds-sorted (far, tar) arrays; score higher = more genuine."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y_s = y[order]
    s_s = s[order]
    tp = np.cumsum(y_s)
    fp = np.cumsum(1 - y_s)
    P, N = max(y.sum(), 1), max((1 - y).sum(), 1)
    # TIES: one ROC point per DISTINCT threshold (last row of each tied block). Without this, tied scores are walked in
    # row order and the AUC depends on how rows happen to be sorted (e.g. integer age gaps gave AUC 0.68 for identical
    # genuine/impostor distributions).
    last = np.r_[np.flatnonzero(np.diff(s_s) != 0), len(s_s) - 1]
    return fp[last] / N, tp[last] / P, s_s[last]


def auc(y, score):
    far, tar, _ = roc_points(y, score)
    far = np.concatenate([[0], far])
    tar = np.concatenate([[0], tar])
    return float(np.trapezoid(tar, far))


def eer(y, score):
    far, tar, th = roc_points(y, score)
    frr = 1 - tar
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(th[i])


def tar_at_far(y, score, far_target: float):
    far, tar, _ = roc_points(y, score)
    ok = far <= far_target
    return float(tar[ok].max()) if ok.any() else 0.0


def np_thresholds(y, score, far_target: float = 0.01, frr_target: float = 0.05):
    """Neyman-Pearson dual thresholds from CALIBRATION scores (use out-of-sample scores!).
    T_accept: (1-far_target) quantile of impostor scores  -> FAR <= far_target on calib
    T_reject: frr_target quantile of genuine scores       -> FRR <= frr_target on calib
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    t_acc = float(np.quantile(s[y == 0], 1 - far_target))
    t_rej = float(np.quantile(s[y == 1], frr_target))
    return t_acc, t_rej


def three_class(score, t_acc, t_rej):
    """+1 accept, 0 review, -1 reject. If t_rej >= t_acc the review band is empty: collapse to one threshold."""
    s = np.asarray(score, dtype=float)
    if t_rej >= t_acc:
        t = (t_rej + t_acc) / 2
        return np.where(s >= t, 1, -1)
    out = np.zeros(len(s), dtype=int)
    out[s >= t_acc] = 1
    out[s <= t_rej] = -1
    return out


def three_class_report(y, decision):
    """FAR/FRR on DECIDED pairs, review rate, FDR of accepted; each with Clopper-Pearson CI."""
    y = np.asarray(y).astype(int)
    d = np.asarray(decision)
    imp, gen = (y == 0), (y == 1)
    fa = int(((d == 1) & imp).sum())
    fr = int(((d == -1) & gen).sum())
    n_imp, n_gen = int(imp.sum()), int(gen.sum())
    acc_n = int((d == 1).sum())
    return dict(
        n=len(y), review_rate=float((d == 0).mean()),
        far=fa / n_imp if n_imp else np.nan, far_ci=clopper_pearson(fa, n_imp), false_accepts=fa,
        frr=fr / n_gen if n_gen else np.nan, frr_ci=clopper_pearson(fr, n_gen), false_rejects=fr,
        fdr_of_accepted=(fa / acc_n if acc_n else np.nan), accept_rate=float((d == 1).mean()),
    )


def risk_coverage(y, score, n_points: int = 50):
    """Error on decided pairs vs review fraction, sweeping a symmetric review band around the EER threshold."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    _, t0 = eer(y, s)
    spread = np.abs(s - t0)
    out = []
    for q in np.linspace(0, 0.95, n_points):
        cut = np.quantile(spread, q)       # pairs closest to the threshold go to review
        dec = spread > cut
        if dec.sum() == 0:
            continue
        pred = (s[dec] >= t0).astype(int)
        r = rates(y[dec], pred)
        out.append(dict(review=float(1 - dec.mean()), far=r["far"], frr=r["frr"], acc=r["acc"]))
    return out


def cluster_bootstrap(df, cluster_col: str, stat_fn, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05):
    """Resample CLUSTERS (persons), not pairs. stat_fn(df_sample) -> float. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster_col)}
    keys = np.array(list(groups.keys()))
    point = stat_fn(df)
    vals = []
    import pandas as pd
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        sample = pd.concat([groups[k] for k in pick], ignore_index=True)
        try:
            vals.append(stat_fn(sample))
        except Exception:
            continue
    vals = np.array([v for v in vals if np.isfinite(v)])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if len(vals) else (np.nan, np.nan)
    return float(point), float(lo), float(hi)


def dprime(y, score):
    """Separation of genuine vs impostor scores in pooled-std units. Unlike AUC it does not saturate at 1.0, so it can
    still rank epochs / models once the pairs are 'perfectly' separated."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    g, i = s[y == 1], s[y == 0]
    return float((g.mean() - i.mean()) / np.sqrt(0.5 * (g.var() + i.var()) + 1e-12))
