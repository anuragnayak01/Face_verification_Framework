#!/usr/bin/env python
"""Step 01b - identity-consistency cleaning of MORPH ID groups using the SECOND recogniser (antelopev2).

Why: in the Kaggle MORPH copy one filename ID is sometimes shared by different people; such 'genuine' pairs are really
impostors (found by looking at large-gap pairs: ~30% gender mismatch, genuine cosine ~0.14). See common/identity.py.
Needs: images.parquet (01) and antelopev2 embeddings (02 --pack antelopev2).
Output: work/identity_clean.csv (image_id, person, n_id, comp_size, keep, reason), work/identity_clean_report.json.
Then re-run 01 with  --clean work/identity_clean.csv .
Run: python scripts/01b_clean_identities.py [--tau 0.15]
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.tableio import read_table  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common.embeds import load_embeddings  # noqa: E402
from common.identity import clean_ids  # noqa: E402
from common.cache import atomic_write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--tau", type=float, default=0.15, help="same-person edge threshold on antelopev2 cosine")
    ap.add_argument("--sweep", nargs="*", type=float, default=[0.05, 0.10, 0.15, 0.20, 0.30])
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    log = get_logger("01b_clean_ids", cfg["paths"]["log_dir"])
    with step(log, "load images + antelopev2 embeddings"):
        im = read_table(os.path.join(wd, "images.parquet"))
        im = im[im.dataset == "morph"].drop_duplicates("image_id").copy()
        im["image_id"] = im.image_id.astype(str)
        ec = load_embeddings(wd, "orig", "antelopev2", "canonical")
        er = load_embeddings(wd, "orig", "antelopev2", "resize")
        if not er:
            raise SystemExit("antelopev2 embeddings missing: run the embed_orig2 stage first (the checker must NOT be the "
                             "scoring recogniser)")
        emb = {k: (ec[k] if k in ec and np.isfinite(ec[k]).all() else er[k]) for k in er}
        log.info(f"morph images={len(im)} IDs={im.person.nunique()} with embeddings={sum(i in emb for i in im.image_id)}")
    rep = {"tau": a.tau}
    with step(log, "tau sweep (images quarantined)"):
        for t in a.sweep:
            r = clean_ids(im, emb, t)
            q = int((~r.keep).sum())
            multi = int((r.n_id > 1).sum())
            log.info(f"tau={t:.2f}: quarantined {q} images ({100 * q / len(im):.2f}% of all, {100 * q / max(multi, 1):.2f}% of images in multi-image IDs)")
            rep[f"quarantined_tau_{t:.2f}"] = q
    with step(log, f"clean with tau={a.tau}"):
        r = clean_ids(im, emb, a.tau)
        r = r.merge(im[["image_id", "gender", "age"]], on="image_id", how="left")
        by = r.groupby("reason").size().to_dict()
        log.info(f"outcome: {by}")
        n_ids_split = int(r[r.reason == "minor_component"].person.nunique())
        log.info(f"IDs with a quarantined minor component: {n_ids_split} of {r.person.nunique()}")
        kept = r[r.keep]
        log.info(f"kept {len(kept)} images, {kept.person.nunique()} persons, "
                 f"persons with >=2 images: {int((kept.groupby('person').size() >= 2).sum())}")
        # sanity: gender-mixed IDs and age span after cleaning
        g = kept.groupby("person").agg(ng=("gender", "nunique"), span=("age", lambda s: s.max() - s.min()))
        log.info(f"after cleaning: mixed-gender IDs={int((g.ng > 1).sum())}; ID age span >10y: {(g.span > 10).mean():.4f}, >15y: {(g.span > 15).mean():.4f}")
        r.to_csv(os.path.join(wd, "identity_clean.csv"), index=False)
        rep.update(outcome=by, ids_with_quarantine=n_ids_split, kept_images=int(len(kept)), kept_persons=int(kept.person.nunique()))
        atomic_write_json(os.path.join(wd, "identity_clean_report.json"), rep)
        log.info("wrote identity_clean.csv + identity_clean_report.json; next: python scripts/01_audit_and_pairs.py --clean work/identity_clean.csv")


if __name__ == "__main__":
    main()
