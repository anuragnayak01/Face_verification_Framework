#!/usr/bin/env python
"""Step 06 - per-pair scores for the image-space views (direct, SAM, FADING). CPU (embeddings come from step 02).

Output: work/scores/<view>__<pairs_name>.parquet   (view in direct | sam | fading), keyed by pair_id.

direct : direct_arc (buffalo_l, chosen alignment), direct_arc_resize, direct_arc_canon, direct_arc2 (antelopev2 if present)
sam/fading (per editor E):
  E_arc_fwd  = cos(edit(img1 -> age2), img2)         E_arc_bwd = cos(edit(img2 -> age1), img1)
  E_arc_mean, E_arc_max
  E_ips_fwd  = cos(img1, edit(img1 -> age2))         E_ips_bwd   (identity preservation of the edit, ArcFace)
  E_ips2_*   = same with the second recogniser when available (breaks the ArcFace-judges-ArcFace circularity)
  E_skipped  = 1 if an edit was missing (out-of-range age, failure, unknown age); scores are then NaN and the
               fusion script falls back to the direct score (never to 0).
Raw cosines only: z-scoring happens inside the fusion pipeline (notes/01).
"""
import os
import sys
import glob
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.tableio import write_table  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common.embeds import load_embeddings, cos, best_vec, embed_dir  # noqa: E402
from common.editors import edit_key  # noqa: E402


class Bank:
    """Embeddings for one (set, pack): canonical with fallback to resize."""

    def __init__(self, wd, set_name, pack):
        self.ok = os.path.isdir(embed_dir(wd, set_name, pack)) and bool(glob.glob(os.path.join(embed_dir(wd, set_name, pack), "ids_*.csv")))
        if self.ok:
            self.c = load_embeddings(wd, set_name, pack, "canonical")
            self.r = load_embeddings(wd, set_name, pack, "resize")

    def vec(self, key):
        return best_vec(self.c, self.r, key)[0]


def direct_scores(p, bank, bank2, log):
    out = pd.DataFrame({"pair_id": p.pair_id})
    out["direct_arc_resize"] = [cos(bank.r.get(a), bank.r.get(b)) for a, b in zip(p.img1, p.img2)]
    out["direct_arc_canon"] = [cos(bank.c.get(a), bank.c.get(b)) for a, b in zip(p.img1, p.img2)]
    out["direct_arc"] = [cos(bank.vec(a), bank.vec(b)) for a, b in zip(p.img1, p.img2)]
    if bank2 is not None and bank2.ok:
        out["direct_arc2"] = [cos(bank2.vec(a), bank2.vec(b)) for a, b in zip(p.img1, p.img2)]
    log.info(f"direct: NaN rate canonical={out.direct_arc_canon.isna().mean():.3f} resize={out.direct_arc_resize.isna().mean():.3f}")
    return out


def editor_scores(p, editor, orig, edits, orig2, edits2, log):
    n = len(p)
    cols = {k: np.full(n, np.nan) for k in ("fwd", "bwd", "ips_fwd", "ips_bwd", "ips2_fwd", "ips2_bwd")}
    ok_age = np.isfinite(p.age1.values.astype(float)) & np.isfinite(p.age2.values.astype(float))
    for i, r in enumerate(p.itertuples()):
        if not ok_age[i]:
            continue
        kf, kb = edit_key(editor, r.img1, r.age2), edit_key(editor, r.img2, r.age1)
        ef, eb = edits.vec(kf), edits.vec(kb)
        o1, o2 = orig.vec(r.img1), orig.vec(r.img2)
        cols["fwd"][i], cols["bwd"][i] = cos(ef, o2), cos(eb, o1)
        cols["ips_fwd"][i], cols["ips_bwd"][i] = cos(o1, ef), cos(o2, eb)
        if orig2 is not None and edits2 is not None and orig2.ok and edits2.ok:
            cols["ips2_fwd"][i] = cos(orig2.vec(r.img1), edits2.vec(kf))
            cols["ips2_bwd"][i] = cos(orig2.vec(r.img2), edits2.vec(kb))
    out = pd.DataFrame({"pair_id": p.pair_id})
    E = editor
    out[f"{E}_arc_fwd"], out[f"{E}_arc_bwd"] = cols["fwd"], cols["bwd"]
    out[f"{E}_arc_mean"] = np.nanmean(np.vstack([cols["fwd"], cols["bwd"]]), axis=0)
    out[f"{E}_arc_max"] = np.nanmax(np.vstack([cols["fwd"], cols["bwd"]]), axis=0)
    out[f"{E}_ips_fwd"], out[f"{E}_ips_bwd"] = cols["ips_fwd"], cols["ips_bwd"]
    out[f"{E}_ips"] = np.nanmean(np.vstack([cols["ips_fwd"], cols["ips_bwd"]]), axis=0)
    if np.isfinite(cols["ips2_fwd"]).any():
        out[f"{E}_ips2"] = np.nanmean(np.vstack([cols["ips2_fwd"], cols["ips2_bwd"]]), axis=0)
    out[f"{E}_skipped"] = (~np.isfinite(out[f"{E}_arc_mean"])).astype(int)
    log.info(f"{editor}: skipped {out[f'{E}_skipped'].mean():.3f} of {n} pairs; mean IPS {np.nanmean(out[f'{E}_ips']):.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    log = get_logger("06_score", cfg["paths"]["log_dir"])
    sd = os.path.join(wd, "scores")
    os.makedirs(sd, exist_ok=True)
    with step(log, "load embedding banks"):
        orig = Bank(wd, "orig", "buffalo_l")
        if not orig.ok:
            raise SystemExit("no original-image embeddings: run scripts/02 --set orig first")
        orig2 = Bank(wd, "orig", "antelopev2")
        banks = {e: (Bank(wd, e, "buffalo_l"), Bank(wd, e, "antelopev2")) for e in ("sam", "fading")}
        log.info(f"second recogniser available: {orig2.ok}; editors with embeddings: {[e for e, (b, _) in banks.items() if b.ok]}")
    for f in sorted(glob.glob(os.path.join(wd, "pairs_*.csv"))):
        name = os.path.basename(f)[6:-4]
        p = pd.read_csv(f)
        with step(log, f"scores for {name} ({len(p)} pairs)"):
            write_table(direct_scores(p, orig, orig2, log), os.path.join(sd, f"direct__{name}.parquet"))
            for e, (b, b2) in banks.items():
                if b.ok:
                    write_table(editor_scores(p, e, orig, b, orig2, b2 if b2.ok else None, log), os.path.join(sd, f"{e}__{name}.parquet"))


if __name__ == "__main__":
    main()
