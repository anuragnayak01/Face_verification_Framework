#!/usr/bin/env python
"""Step 09 - graph view: edge-aware graph transformer over 9 landmark-region nodes. torch.

Node features = ArcFace embeddings of landmark-region crops (scripts/07); edges = normalised geometry
(common/graphdef.py). Variants (controls for notes/05):
  graph  : appearance + coordinates + edge-biased attention                -> column graph_cos
  geom   : coordinates + edge geometry only (no appearance)               -> geom_cos
  app    : appearance only, permutation-invariant pooling (DeepSets)       -> app_cos   (CONTROL: no graph structure)
Training: identity ArcMargin loss on MORPH view_train persons (PK batches with youngest/oldest images).
Images without landmarks (ok=0) get NaN scores; counts logged. Seeds averaged; per-seed columns kept.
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
from common import metrics as M  # noqa: E402
from common.graphdef import edge_features, node_coords, N_NODES  # noqa: E402
from common.train_utils import (set_seed, torch_device, ArcMarginHead, pk_batches, write_scores,  # noqa: E402
                                holdout_persons, make_val_pairs_matched)


def build_model(variant, d=128, d_out=256, heads=4, layers=2):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
            self.eb = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, heads))
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, h, e, use_edges):
            B, N, _ = h.shape
            sp = lambda t: t.view(B, N, heads, d // heads).transpose(1, 2)
            q, k, v = sp(self.q(h)), sp(self.k(h)), sp(self.v(h))
            att = (q @ k.transpose(-1, -2)) / (d // heads) ** 0.5
            if use_edges:
                att = att + self.eb(e).permute(0, 3, 1, 2)          # (B,heads,N,N) learnable edge bias
            h = self.n1(h + self.o((att.softmax(-1) @ v).transpose(1, 2).reshape(B, N, d)))
            return self.n2(h + self.ff(h))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_app = variant in ("graph", "app")
            self.use_geo = variant in ("graph", "geom")
            self.app = nn.Linear(512, d)
            self.pos = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, d))
            self.node_id = nn.Embedding(N_NODES, d)
            self.layers = nn.ModuleList([Layer() for _ in range(layers)]) if variant != "app" else nn.ModuleList()
            self.out = nn.Linear(2 * d, d_out)

        def forward(self, reg, coords, edges):
            h = self.node_id.weight[None].expand(reg.shape[0], -1, -1)
            if self.use_app:
                h = h + self.app(reg)
            if self.use_geo:
                h = h + self.pos(coords)
            for L in self.layers:
                h = L(h, edges, self.use_geo)
            return self.out(torch.cat([h.mean(1), h.max(1).values], -1))
    return Net()


def prep(wd, log):
    ids, reg, ok = [], [], []
    lms = []
    for f in sorted(glob.glob(os.path.join(wd, "graph_inputs", "ids_*.csv"))):
        c = os.path.basename(f)[4:-4]
        ids += pd.read_csv(f, dtype=str)["image_id"].tolist()
        lms.append(np.load(os.path.join(wd, "graph_inputs", f"lm_{c}.npy")))
        reg.append(np.load(os.path.join(wd, "graph_inputs", f"reg_{c}.npy")))
        ok.append(np.load(os.path.join(wd, "graph_inputs", f"ok_{c}.npy")))
    lm, reg, ok = np.concatenate(lms), np.concatenate(reg), np.concatenate(ok).astype(bool)
    coords = np.zeros((len(ids), N_NODES, 2), np.float32)
    edges = np.zeros((len(ids), N_NODES, N_NODES, 3), np.float32)
    for i in np.flatnonzero(ok):
        coords[i], edges[i] = node_coords(lm[i]), edge_features(lm[i])
    log.info(f"graph inputs: {len(ids)} images, landmark failures {(~ok).sum()} ({100 * (~ok).mean():.2f}%)")
    return ids, np.nan_to_num(reg), coords, edges, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--variants", nargs="+", default=["graph", "geom", "app"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--margin", type=float, default=0.30, help="ArcMargin angular margin (lower = easier optimisation)")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--no-write", action="store_true", help="tuning runs: train + log validation d', write NO score files")
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    log = get_logger("09_graph", cfg["paths"]["log_dir"])
    import torch
    dev = torch_device()
    log.info(f"device: {dev}")
    ids, reg, coords, edges, ok = prep(wd, log)
    imgs = read_table(os.path.join(wd, "images.parquet")).drop_duplicates("image_id").set_index("image_id").reindex(ids)
    ok = ok & imgs.dataset.notna().values          # images quarantined by identity cleaning are not in images.parquet
    persons = (imgs.dataset.astype(str) + ":" + imgs.person.astype(str)).values
    ages = imgs.age.fillna(0).values.astype(float)
    splits = json.load(open(os.path.join(wd, "splits.json")))
    tr_all = {f"morph:{p}" for p in splits["view_train"]}
    va_p, tr_p = holdout_persons(tr_all & set(persons[ok]), 0.20, 123)
    pid = {p: i for i, p in enumerate(sorted(tr_p))}
    by_p = {}
    for i, p in enumerate(persons):
        if p in pid and ok[i]:
            by_p.setdefault(p, []).append(i)
    by_p = {p: v for p, v in by_p.items() if len(v) >= 2}
    labels = torch.tensor([pid.get(p, -1) for p in persons], device=dev)
    R, C, E = (torch.tensor(x, device=dev) for x in (reg, coords, edges))
    # validation pairs: held-out persons, genuine >=3y apart vs same-gender gap-matched impostors (random ones saturate at AUC 1.0)
    rng = np.random.default_rng(0)
    genders = imgs.gender.fillna("").astype(str).values
    va_a, va_b, va_y = make_val_pairs_matched(persons, ages, genders, va_p, rng, valid=ok)
    log.info(f"validation pairs: genuine={int(va_y.sum())} impostor={int((1 - va_y).sum())}")

    def embed_all(model):
        model.eval()
        zs = []
        with torch.no_grad():
            for s in range(0, len(ids), 1024):
                zs.append(torch.nn.functional.normalize(model(R[s:s + 1024], C[s:s + 1024], E[s:s + 1024])).cpu())
        return torch.cat(zs).numpy()

    pair_files = sorted(glob.glob(os.path.join(wd, "pairs_*.csv")))
    idx = {i: k for k, i in enumerate(ids)}
    col = {"graph": "graph_cos", "geom": "geom_cos", "app": "app_cos"}
    out = {}
    for variant in a.variants:
        for seed in a.seeds:
            with step(log, f"train {variant} seed {seed}"):
                set_seed(seed)
                rng = np.random.default_rng(seed)
                model = build_model(variant, layers=a.layers).to(dev)
                head = ArcMarginHead(256, len(pid), m=a.margin).to(dev)
                opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=a.wd)
                best, state, bad = -1e9, None, 0
                for ep in range(a.epochs):
                    model.train()
                    tl, n, ta = 0.0, 0, 0.0
                    for b in pk_batches(by_p, ages, 64, 4, 60, rng):
                        bt = torch.tensor(b, device=dev)
                        loss, acc = head(model(R[bt], C[bt], E[bt]), labels[bt])
                        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
                        tl += float(loss); ta += float(acc); n += 1
                    z = embed_all(model)
                    sc_ = (z[va_a] * z[va_b]).sum(1)
                    auc, dpr = M.auc(va_y, sc_), M.dprime(va_y, sc_)
                    log.info(f"{variant} seed {seed} ep {ep + 1}/{a.epochs} loss={tl / n:.3f} train_acc={ta / n:.3f} val_AUC={auc:.4f} val_d'={dpr:.3f}")
                    if dpr > best + 1e-3:                    # select on d' (AUC saturates)
                        best, bad, state = dpr, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= 6:
                            log.info(f"early stop at epoch {ep + 1} (best val d' {best:.3f})")
                            break
                if state is None:
                    raise RuntimeError(f"{variant} seed {seed}: validation AUC never finite")
                model.load_state_dict(state)
                z = embed_all(model)
            for f in pair_files:
                name = os.path.basename(f)[6:-4]
                p = pd.read_csv(f, dtype={"img1": str, "img2": str})
                s = [float(z[idx[x]] @ z[idx[y]]) if (x in idx and y in idx and ok[idx[x]] and ok[idx[y]]) else np.nan
                     for x, y in zip(p.img1, p.img2)]
                out.setdefault((name, variant), []).append(s)
    if a.no_write:
        log.info("--no-write: tuning run, no score files written")
        return
    with step(log, "write scores"):
        for (name, variant), ss in out.items():
            arr = np.array(ss)
            df = pd.DataFrame({"pair_id": pd.read_csv(os.path.join(wd, f"pairs_{name}.csv")).pair_id})
            df[col[variant]] = np.nanmean(arr, axis=0)
            for sd, s in zip(a.seeds, arr):
                df[f"{col[variant]}_s{sd}"] = s
            write_scores(os.path.join(wd, "scores", f"graph_{variant}__{name}.parquet"), df)


if __name__ == "__main__":
    main()