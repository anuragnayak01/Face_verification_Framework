#!/usr/bin/env python
"""Step 08 - AFN-INSPIRED identity/age factorization on frozen ArcFace embeddings (view 4) + controls. torch.

NOT the original AFN: AFM + HCR re-implemented on frozen backbone embeddings (see coding_notes/04). Variants:
  afn        : attentive factorization + id loss + age loss + HCR (linear cross-cov + distance correlation)
  afn_nohcr  : same without HCR
  linear     : plain linear projection + id loss only  <- CONTROL: "a learned head on the same embeddings"
Score = cosine of the identity embeddings; columns afn_id_cos / afn_nohcr_id_cos / linear_cos (mean over seeds)
plus per-seed columns *_s<seed>. Training uses ONLY MORPH view_train persons (hold-out 10% persons for early stopping).
Probe: ridge regression of age from z_id on held-out persons (R^2 near 0 = no age leakage).
Run:  python scripts/08_train_afn.py [--variants afn afn_nohcr linear] [--seeds 0 1 2] [--epochs 40]
"""
import os
import sys
import glob
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.tableio import read_table  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common.embeds import load_embeddings  # noqa: E402
from common import metrics as M  # noqa: E402
from common.train_utils import (set_seed, torch_device, ArcMarginHead, pk_batches, distance_correlation_sq,  # noqa: E402
                                cross_cov_penalty, write_scores, holdout_persons, make_val_pairs_matched)


def build_model(variant, d_in=512, d_z=256):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class AFM(nn.Module):
        """Attentive factorization: a per-dimension gate splits the embedding into identity / age parts."""

        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(d_in)
            self.gate = nn.Sequential(nn.Linear(d_in, d_in), nn.ReLU(), nn.Linear(d_in, d_in))
            self.id_proj = nn.Linear(d_in, d_z)
            self.age_proj = nn.Linear(d_in, d_z)

        def forward(self, x):
            x = self.norm(x)
            a = torch.sigmoid(self.gate(x))
            return self.id_proj(a * x), self.age_proj((1 - a) * x)

    class Linear(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(d_in)
            self.id_proj = nn.Linear(d_in, d_z)

        def forward(self, x):
            return self.id_proj(self.norm(x)), None

    return Linear() if variant == "linear" else AFM()


def train_one(variant, seed, X, persons, ages, tr_persons, va_pairs, cfg_t, log, dev):
    import torch
    import torch.nn as nn
    set_seed(seed)
    rng = np.random.default_rng(seed)
    pid = {p: i for i, p in enumerate(sorted(tr_persons))}
    by_p = {}
    for i, p in enumerate(persons):
        if p in pid:
            by_p.setdefault(p, []).append(i)
    by_p = {p: v for p, v in by_p.items() if len(v) >= 2}
    labels = np.array([pid.get(p, -1) for p in persons])
    model = build_model(variant).to(dev)
    head = ArcMarginHead(256, len(pid)).to(dev)
    age_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)
    params = list(model.parameters()) + list(head.parameters()) + list(age_head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg_t["lr"], weight_decay=cfg_t["wd"])
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    yt = torch.tensor(labels, device=dev)
    at = torch.tensor(ages / 100.0, dtype=torch.float32, device=dev)
    best, best_state, bad = -1e9, None, 0
    for ep in range(cfg_t["epochs"]):
        model.train()
        tot = {"id": 0, "age": 0, "hcr": 0, "n": 0}
        for idx in pk_batches(by_p, ages, cfg_t["P"], cfg_t["K"], cfg_t["batches_per_epoch"], rng):
            idx_t = torch.tensor(idx, device=dev)
            z_id, z_age = model(Xt[idx_t])
            l_id, acc = head(z_id, yt[idx_t])
            loss = l_id
            l_age = l_hcr = torch.zeros((), device=dev)
            if variant != "linear":
                l_age = torch.nn.functional.smooth_l1_loss(age_head(z_age).squeeze(1), at[idx_t])
                loss = loss + cfg_t["w_age"] * l_age
            if variant == "afn":
                l_hcr = cross_cov_penalty(z_id, z_age) + distance_correlation_sq(z_id, z_age)
                loss = loss + cfg_t["w_hcr"] * l_hcr
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            tot["id"] += float(l_id); tot["age"] += float(l_age); tot["hcr"] += float(l_hcr); tot["n"] += 1
        va_d, va_auc = eval_pairs(model, Xt, va_pairs)
        log.info(f"{variant} seed {seed} ep {ep + 1}/{cfg_t['epochs']} id={tot['id'] / tot['n']:.3f} age={tot['age'] / tot['n']:.4f} "
                 f"hcr={tot['hcr'] / tot['n']:.4f} val_AUC={va_auc:.4f} val_d'={va_d:.3f}")
        if va_d > best + 1e-3:                       # select on d' (AUC saturates at 1.0 on clean MORPH)
            best, bad = va_d, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg_t["patience"]:
                log.info(f"early stop at epoch {ep + 1} (best val d' {best:.3f})")
                break
    if best_state is None:
        raise RuntimeError(f"{variant} seed {seed}: validation AUC never finite; check embeddings/labels")
    model.load_state_dict(best_state)
    return model.eval(), best


def eval_pairs(model, Xt, pairs):
    import torch
    model.eval()
    with torch.no_grad():
        z, _ = model(Xt)
        z = torch.nn.functional.normalize(z)
        a, b, y = pairs
        s = (z[a] * z[b]).sum(1).cpu().numpy()
    return M.dprime(y, s), M.auc(y, s)


def make_val_pairs(persons, ages, ids_idx, va_persons, rng, n=4000):
    """Genuine pairs (>=3y apart) from held-out persons + random impostors, as index arrays."""
    by_p = {}
    for i, p in enumerate(persons):
        if p in va_persons:
            by_p.setdefault(p, []).append(i)
    pos = []
    for p, v in by_p.items():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if abs(ages[v[i]] - ages[v[j]]) >= 3:
                    pos.append((v[i], v[j]))
    if not pos:
        raise RuntimeError("no validation genuine pairs; enlarge hold-out")
    pos = [pos[k] for k in rng.permutation(len(pos))[:n]]
    allv = np.array([i for v in by_p.values() for i in v])
    neg = []
    while len(neg) < len(pos):
        i, j = rng.choice(allv, 2)
        if persons[i] != persons[j]:
            neg.append((i, j))
    a = np.array([p[0] for p in pos + neg]); b = np.array([p[1] for p in pos + neg])
    return a, b, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--variants", nargs="+", default=["afn", "afn_nohcr", "linear"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--mode", default="canonical", choices=["canonical", "resize"])
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    log = get_logger("08_afn", cfg["paths"]["log_dir"])
    dev = torch_device()
    log.info(f"device: {dev}")
    cfg_t = dict(lr=1e-3, wd=1e-4, epochs=a.epochs, P=64, K=4, batches_per_epoch=60, w_age=1.0, w_hcr=0.5, patience=6)

    with step(log, "load embeddings + labels"):
        ec, er = load_embeddings(wd, "orig", "buffalo_l", "canonical"), load_embeddings(wd, "orig", "buffalo_l", "resize")
        emb = {k: (ec[k] if np.isfinite(ec[k]).all() else er[k]) for k in er}
        imgs = read_table(os.path.join(wd, "images.parquet")).drop_duplicates("image_id")
        imgs = imgs[imgs.image_id.isin(emb)].reset_index(drop=True)
        X = np.stack([emb[i] for i in imgs.image_id]).astype(np.float32)
        persons = imgs.dataset.astype(str) + ":" + imgs.person.astype(str)
        persons = persons.values
        ages = imgs.age.fillna(0).values.astype(float)
        splits = json.load(open(os.path.join(wd, "splits.json")))
        train_all = {f"morph:{p}" for p in splits["view_train"]}
        va_p, tr_p = holdout_persons(train_all & set(persons), 0.20, 123)
        log.info(f"view_train persons: train={len(tr_p)} heldout={len(va_p)}; images={len(imgs)}")
        rng = np.random.default_rng(0)
        genders = imgs.gender.fillna("").astype(str).values
        va_pairs = make_val_pairs_matched(persons, ages, genders, va_p, rng)
        log.info(f"validation pairs (same-gender, gap-matched impostors): genuine={int(va_pairs[2].sum())} impostor={int((1 - va_pairs[2]).sum())}")

    pair_files = sorted(glob.glob(os.path.join(wd, "pairs_*.csv")))
    idx = {i: k for k, i in enumerate(imgs.image_id)}
    col = {"afn": "afn_id_cos", "afn_nohcr": "afn_nohcr_id_cos", "linear": "linear_cos"}
    import torch
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    out = {}
    for variant in a.variants:
        per_seed = []
        for seed in a.seeds:
            with step(log, f"train {variant} seed {seed}"):
                model, best = train_one(variant, seed, X, persons, ages, tr_p, va_pairs, cfg_t, log, dev)
            with torch.no_grad():
                z, _ = model(Xt)
                z = torch.nn.functional.normalize(z).cpu().numpy()
            # age-leakage probe on held-out persons
            from sklearn.linear_model import Ridge
            from sklearn.model_selection import cross_val_score, GroupKFold
            m = np.array([p in va_p for p in persons])
            if m.sum() > 50:
                r2 = cross_val_score(Ridge(alpha=1.0), z[m], ages[m], groups=persons[m], cv=GroupKFold(5), scoring="r2").mean()
                log.info(f"{variant} seed {seed}: age-from-z_id probe R^2 = {r2:.3f}  (best val d' {best:.3f})")
            per_seed.append(z)
            for f in pair_files:
                name = os.path.basename(f)[6:-4]
                p = pd.read_csv(f, dtype={"img1": str, "img2": str})
                s = [float(z[idx[a_]] @ z[idx[b_]]) if (a_ in idx and b_ in idx) else np.nan for a_, b_ in zip(p.img1, p.img2)]
                out.setdefault((name, variant), []).append(s)
    with step(log, "write scores"):
        for (name, variant), seeds_s in out.items():
            arr = np.array(seeds_s)
            df = pd.DataFrame({"pair_id": pd.read_csv(os.path.join(wd, f"pairs_{name}.csv")).pair_id})
            df[col[variant]] = np.nanmean(arr, axis=0)
            for sd, s in zip(a.seeds, arr):
                df[f"{col[variant]}_s{sd}"] = s
            path = os.path.join(wd, "scores", f"afn_{variant}__{name}.parquet")
            write_scores(path, df)
        log.info("wrote scores/afn_<variant>__<pairs>.parquet")


if __name__ == "__main__":
    main()
