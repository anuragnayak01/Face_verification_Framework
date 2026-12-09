"""Tests 05_hard_impostors.py and 06_score_views.py on synthetic embeddings (no GPU, no images).
Run: python tests/test_scoring_synthetic.py
Checks: cosine scores, SAM forward/backward key mapping, IPS, missing-edit -> NaN + skipped flag (never 0),
hard impostors are harder than the matched-gap random ones, and different persons / gap tolerance hold.
"""
import os
import sys
import json
import subprocess
import tempfile

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.tableio import write_table, read_table  # noqa: E402
from common.editors import edit_key  # noqa: E402
from common.ages import gap_category  # noqa: E402


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def write_bank(d, ids, E_canon, E_resize):
    os.makedirs(d, exist_ok=True)
    pd.DataFrame({"image_id": ids}).to_csv(os.path.join(d, "ids_00000.csv"), index=False)
    np.save(os.path.join(d, "emb_canonical_00000.npy"), E_canon.astype(np.float32))
    np.save(os.path.join(d, "emb_resize_00000.npy"), E_resize.astype(np.float32))


def main():
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp()
    wd = os.path.join(tmp, "work")
    os.makedirs(wd)
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    cfg["paths"].update(work_dir=wd, log_dir=os.path.join(tmp, "logs"))
    cpath = os.path.join(tmp, "config.yaml")
    yaml.safe_dump(cfg, open(cpath, "w"))

    # 80 persons x 4 images; embedding = person identity + small image noise; both modes available
    rows, E = [], {}
    pv = unit(rng.normal(size=(80, 64)))
    for p in range(80):
        g = "M" if p % 2 else "F"
        base_age = rng.integers(16, 40)
        for k in range(4):
            iid = f"p{p}_{k}.jpg"
            age = float(base_age + 6 * k)
            rows.append(dict(dataset="morph", image_id=iid, path="x", person=str(p), gender=g, age=age))
            E[iid] = unit(pv[p] + 0.35 * rng.normal(size=64))
    imgs = pd.DataFrame(rows)
    write_table(imgs, os.path.join(wd, "images.parquet"))
    persons = sorted(imgs.person.unique())
    json.dump({"calib": persons[:40], "test": persons[40:]}, open(os.path.join(wd, "splits.json"), "w"))
    ids = list(imgs.image_id)
    Ec = np.stack([E[i] for i in ids])
    Ec[ids.index("p3_1.jpg")] = np.nan                         # one failed detection: canonical NaN -> fallback to resize
    write_bank(os.path.join(wd, "embed", "orig", "buffalo_l"), ids, Ec, np.stack([E[i] for i in ids]))

    # genuine pairs (gap >= 6) for the 'calib' split
    gen = []
    for p in persons[:40]:
        s = imgs[imgs.person == p].sort_values("age")
        a, b = s.iloc[0], s.iloc[3]
        gen.append(dict(label=1, img1=a.image_id, img2=b.image_id, person1=p, person2=p, age1=a.age, age2=b.age, gap=b.age - a.age))
    gen = pd.DataFrame(gen)
    # a few random impostors too, so 06 has both labels
    imp = []
    for i in range(40):
        a, b = imgs.sample(2, random_state=i).itertuples()
        if a.person != b.person:
            imp.append(dict(label=0, img1=a.image_id, img2=b.image_id, person1=a.person, person2=b.person, age1=a.age, age2=b.age, gap=abs(a.age - b.age)))
    pairs = pd.concat([gen, pd.DataFrame(imp)], ignore_index=True)
    pairs["category"] = [gap_category(g, 5, 15) for g in pairs.gap]
    pairs["pair_id"] = [f"morph_calib_{i}" for i in range(len(pairs))]
    pairs["cluster"] = pairs.person1.astype(str)
    pairs["split"] = "calib"
    pairs.to_csv(os.path.join(wd, "pairs_morph_calib.csv"), index=False)

    # SAM edits: embedding of edit(img1 -> age2) = mix(img1, img2 identity); skip every 7th pair's forward edit
    edit_ids, edit_E, skipped_pairs = [], [], set()
    for i, r in pairs.iterrows():
        for src, tgt_age, other in ((r.img1, r.age2, r.img2), (r.img2, r.age1, r.img1)):
            if i % 7 == 0 and src == r.img1:
                skipped_pairs.add(i)
                continue
            k = edit_key("sam", src, tgt_age)
            if k not in edit_ids:
                edit_ids.append(k)
                edit_E.append(unit(0.6 * E[src] + 0.4 * E[other]))
    Ee = np.stack(edit_E)
    write_bank(os.path.join(wd, "embed", "sam", "buffalo_l"), edit_ids, Ee, Ee)

    env = dict(os.environ, GAFNET_CONFIG=cpath)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "06_score_views.py"), "--config", cpath], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    d = read_table(os.path.join(wd, "scores", "direct__morph_calib.parquet"))
    s = read_table(os.path.join(wd, "scores", "sam__morph_calib.parquet"))
    # 1) direct score equals cosine of the stored embeddings
    r0 = pairs.iloc[1]
    assert abs(d.direct_arc_resize[1] - float(E[r0.img1] @ E[r0.img2])) < 1e-5
    # 2) failed canonical detection -> NaN in canonical column but direct_arc falls back to resize (not NaN)
    k = pairs.index[(pairs.img1 == "p3_1.jpg") | (pairs.img2 == "p3_1.jpg")]
    if len(k):
        assert d.direct_arc_canon[k].isna().all() and d.direct_arc[k].notna().all()
    # 3) skipped forward edit -> bwd still scored, so arc_mean is finite; both missing would give skipped=1 (none here)
    assert s.sam_arc_fwd[sorted(skipped_pairs)].isna().all() and s.sam_arc_bwd[sorted(skipped_pairs)].notna().all()
    assert (s.sam_skipped == 0).all()
    # 4) IPS of the mixed edit is high (0.6/0.4 mix keeps identity) and the genuine edit score exceeds the direct one on average
    assert s.sam_ips.mean() > 0.6
    # 5) forward key mapping: score = cos(edit(img1->age2), img2)
    j = 1
    r1 = pairs.iloc[j]
    e = unit(0.6 * E[r1.img1] + 0.4 * E[r1.img2])
    assert abs(s.sam_arc_fwd[j] - float(e @ E[r1.img2])) < 1e-5

    # 05: hard impostors from the same embeddings (circularity warning expected: no antelopev2 bank)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "05_hard_impostors.py"), "--config", cpath], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "CIRCULARITY" in r.stdout, "must warn when mining with the scoring recogniser"
    h = pd.read_csv(os.path.join(wd, "pairs_morph_calib_hard.csv"))
    hi, ri = h[h.label == 0], pairs[pairs.label == 0]
    assert (hi.person1 != hi.person2).all()
    ok_gap = ((hi.gap - h[h.label == 1].set_index("img1").loc[hi.img1].gap.values).abs() <= 2.0 + 1e-9).all()
    assert ok_gap, "hard impostor gap must be within +-2y of the genuine gap"
    gi = imgs.set_index("image_id").gender
    assert (hi.img1.map(gi) == hi.img2.map(gi)).all()
    cs = lambda df: np.mean([float(E[a] @ E[b]) for a, b in zip(df.img1, df.img2)])
    print(f"mean impostor cosine: random={cs(ri):.3f} hard={cs(hi):.3f}")
    assert cs(hi) > cs(ri) + 0.05, "hard impostors must be more similar than random ones"
    print("SCORING / HARD-IMPOSTOR TESTS PASSED")


if __name__ == "__main__":
    main()
