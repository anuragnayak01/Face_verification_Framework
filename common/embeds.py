"""Load per-image embeddings written by scripts/02 (chunked npy + ids csv)."""
import glob
import os

import numpy as np
import pandas as pd


def embed_dir(wd, set_name="orig", pack="buffalo_l"):
    return os.path.join(wd, "embed", set_name, pack)


def load_embeddings(wd, set_name="orig", pack="buffalo_l", mode="canonical"):
    """-> dict image_id -> float32 vector (rows may be NaN when detection failed in 'canonical' mode)."""
    d = embed_dir(wd, set_name, pack)
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "ids_*.csv"))):
        cid = os.path.basename(f)[4:-4]
        npy = os.path.join(d, f"emb_{mode}_{cid}.npy")
        if not os.path.exists(npy):
            continue
        ids = pd.read_csv(f, dtype=str)["image_id"].tolist()
        e = np.load(npy)
        assert len(ids) == len(e), f"{f}: ids/emb length mismatch"
        out.update(zip(ids, e))
    return out


def load_attrs(wd, set_name="orig", pack="buffalo_l"):
    fs = glob.glob(os.path.join(embed_dir(wd, set_name, pack), "attrs_*.csv"))
    return pd.concat([pd.read_csv(f, dtype={"image_id": str}) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def cos(a, b):
    """Cosine of two vectors (NaN if either is missing/NaN)."""
    if a is None or b is None:
        return np.nan
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not np.isfinite(na) or not np.isfinite(nb) or na == 0 or nb == 0:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


def best_vec(d_canon, d_resize, key):
    """Canonical embedding if the detector found a face, else the resize embedding (and a flag)."""
    v = d_canon.get(key)
    if v is not None and np.isfinite(v).all():
        return v, False
    return d_resize.get(key), True
