#!/usr/bin/env python
"""Step 05 - hard-impostor protocol (needs embeddings from step 02). CPU.

For every genuine pair (gap g) pick the MOST SIMILAR different-person image whose age difference to img1 is within
+-2 y of g (same gender when known). Hard impostors measure FAR under look-alike attacks; random impostors
(step 01) under-estimate FAR.

Circularity guard: the mining recogniser should differ from the scored one. Default --mine-pack antelopev2;
if only buffalo_l embeddings exist the script LOGS A WARNING (ArcFace-based scores will look pessimistic
on pairs that ArcFace itself picked as hardest).

Outputs: work/pairs_<name>_hard.csv  (genuine rows + hard impostor rows; pair_id prefix '<name>_hard_')
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.tableio import read_table  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common.embeds import load_embeddings, embed_dir  # noqa: E402
from common.ages import gap_category  # noqa: E402


def mine_hard(pool, gen, emb, ages_cfg, tol=2.0):
    pool = pool[pool.image_id.isin(emb)].reset_index(drop=True)
    E = np.stack([emb[i] for i in pool.image_id])
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    ages, persons = pool.age.values.astype(float), pool.person.astype(str).values
    gender = pool.gender.values if "gender" in pool else np.array([None] * len(pool))
    idx = {i: k for k, i in enumerate(pool.image_id)}
    rows, miss = [], 0
    for r in gen.itertuples():
        if r.img1 not in idx:
            miss += 1
            continue
        a = idx[r.img1]
        mask = (persons != persons[a]) & (np.abs(np.abs(ages - ages[a]) - r.gap) <= tol)
        if gender[a] is not None and not pd.isna(gender[a]):
            mask &= (gender == gender[a]) | pd.isna(gender)
        cand = np.flatnonzero(mask)
        if len(cand) == 0:
            miss += 1
            continue
        b = cand[np.argmax(E[cand] @ E[a])]
        rows.append(dict(label=0, img1=r.img1, img2=pool.image_id[b], person1=persons[a], person2=persons[b],
                         age1=ages[a], age2=ages[b], gap=abs(ages[b] - ages[a])))
    return pd.DataFrame(rows), miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--mine-pack", default="antelopev2")
    ap.add_argument("--mode", default="canonical", choices=["canonical", "resize"])
    ap.add_argument("--names", nargs="+", default=["morph_calib", "morph_test", "fgnet"],
                    help="pair sets to mine (add morph_fusion_fit for the fit-on-hard experiment)")
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    log = get_logger("05_hard", cfg["paths"]["log_dir"])
    pack = a.mine_pack
    if not os.path.isdir(embed_dir(wd, "orig", pack)):
        log.warning(f"no embeddings for pack '{pack}' -> falling back to buffalo_l (CIRCULARITY: ArcFace mines its own hardest impostors)")
        pack = "buffalo_l"
    emb = load_embeddings(wd, "orig", pack, a.mode)
    emb = {k: v for k, v in emb.items() if np.isfinite(v).all()}
    log.info(f"{len(emb)} usable embeddings (pack={pack}, mode={a.mode})")
    imgs = read_table(os.path.join(wd, "images.parquet"))
    import json
    splits = json.load(open(os.path.join(wd, "splits.json")))
    for name in a.names:
        f = os.path.join(wd, f"pairs_{name}.csv")
        if not os.path.exists(f):
            log.warning(f"{f} missing, skipped")
            continue
        with step(log, f"hard impostors for {name}"):
            p = pd.read_csv(f)
            gen = p[p.label == 1]
            if name.startswith("morph"):
                persons = set(map(str, splits[name[len("morph_"):]]))
                pool = imgs[(imgs.dataset == "morph") & imgs.person.astype(str).isin(persons)]
            else:
                pool = imgs[imgs.dataset == "fgnet"]
            hard, miss = mine_hard(pool, gen, emb, cfg["ages"])
            log.info(f"{name}: genuine={len(gen)} hard impostors={len(hard)} unmatched={miss}")
            if hard.empty:
                continue
            allp = pd.concat([gen[["label", "img1", "img2", "person1", "person2", "age1", "age2", "gap"]], hard], ignore_index=True)
            ac = cfg["ages"]
            allp["category"] = [gap_category(g, ac["small_max"], ac["medium_max"]) for g in allp.gap]
            allp["pair_id"] = [f"{name}_hard_{i}" for i in range(len(allp))]
            allp["cluster"] = allp["person1"].astype(str)
            allp["split"] = p["split"].iloc[0]
            allp["mined_with"] = pack
            allp.to_csv(os.path.join(wd, f"pairs_{name}_hard.csv"), index=False)


if __name__ == "__main__":
    main()
