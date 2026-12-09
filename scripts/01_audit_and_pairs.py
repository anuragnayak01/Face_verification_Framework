#!/usr/bin/env python
"""Step 01 - audit data, build person-disjoint splits and pair lists. CPU only.

Outputs (work_dir): images.parquet, splits.json, pairs_{morph_<split>,fgnet,agedb}.csv, audit_report.json
Audits written to the log:
  * MORPH age offset: CSV age vs the age encoded in the canonical filename (<id>_<n><M|F><age>.JPG)
  * AgeDB ages: status 'unknown' unless --agedb-ages csv(image,age) is given. NEVER placeholders.
  * impostor-gap match: impostor gap histogram is matched to genuine per category (no gap shortcut)
  * gap-only predictability (should be ~0.5 AUC) is checked in scripts/06 once scores exist.
"""
import os
import re
import sys
import json
import glob
import argparse
import itertools
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.tableio import write_table  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common.ages import gap_category, validate_ages  # noqa: E402
from common.cache import atomic_write_json  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
MORPH_RE = re.compile(r"^(?P<pid>\d+)_(?P<n>\d+)(?P<g>[MF])(?P<age>\d+)", re.I)
FGNET_RE = re.compile(r"^(?P<pid>\d{3})[Aa](?P<age>\d{2})", re.I)


def find_images(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(IMG_EXT):
                out.setdefault(f, os.path.join(dp, f))
    return out


def load_morph(root, log):
    csvs = sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))
    log.info(f"MORPH csv files found: {[os.path.relpath(c, root) for c in csvs]}")
    imgs = find_images(root)
    log.info(f"MORPH images found on disk: {len(imgs)}")
    frames = []
    for c in csvs:
        d = pd.read_csv(c)
        log.info(f"  {os.path.basename(c)}: columns={list(d.columns)} rows={len(d)}")
        frames.append(d)
    if not frames:
        raise SystemExit("MORPH: no CSV index found; inspect the dataset folder and adapt load_morph()")
    df = pd.concat(frames, ignore_index=True)
    fcol = next((c for c in df.columns if c.lower() in ("filename", "file", "image", "img", "path", "image_path")), None)
    acol = next((c for c in df.columns if c.lower() == "age"), None)
    if fcol is None or acol is None:
        raise SystemExit(f"MORPH: need filename+age columns, have {list(df.columns)}")
    df["image_id"] = df[fcol].astype(str).map(os.path.basename)
    df["csv_age"] = df[acol].astype(float)
    df["path"] = df["image_id"].map(imgs)
    missing = df["path"].isna().sum()
    log.info(f"MORPH rows without an image file: {missing}")
    df = df.dropna(subset=["path"]).drop_duplicates("image_id").copy()
    m = df["image_id"].str.extract(MORPH_RE)
    df["person"] = m["pid"].fillna(df["image_id"].str.split("_").str[0])
    df["gender"] = m["g"].str.upper()
    df["fname_age"] = pd.to_numeric(m["age"], errors="coerce")
    df["dataset"] = "morph"
    return df[["dataset", "image_id", "path", "person", "gender", "csv_age", "fname_age"]]


def audit_morph_age(df, log):
    ok = df.dropna(subset=["fname_age"])
    rep = {"n_with_filename_age": int(len(ok))}
    if len(ok) == 0:
        log.warning("MORPH age audit: filenames do not encode age; cannot cross-check the CSV age column")
        return rep
    diff = (ok["fname_age"] - ok["csv_age"])
    rep.update(offset_median=float(diff.median()), offset_mean=float(diff.mean()), offset_std=float(diff.std()),
               frac_equal=float((diff == 0).mean()), csv_age_min=float(ok.csv_age.min()), csv_age_max=float(ok.csv_age.max()),
               fname_age_min=float(ok.fname_age.min()), fname_age_max=float(ok.fname_age.max()))
    log.info(f"MORPH AGE AUDIT  (filename age - csv age): {json.dumps(rep)}")
    if abs(rep["offset_median"]) >= 1:
        log.warning(f"!! MORPH csv age differs from filename age by median {rep['offset_median']} y. "
                    f"Decide which is correct BEFORE running any editor. The source actually used is set by --morph-age-source (default: filename).")
    return rep


def load_fgnet(root, log):
    imgs = find_images(root)
    rows = []
    for f, p in imgs.items():
        m = FGNET_RE.match(os.path.splitext(f)[0])
        if m:
            rows.append(dict(dataset="fgnet", image_id=f, path=p, person=m["pid"], gender=None,
                             csv_age=float(m["age"]), fname_age=float(m["age"])))
    df = pd.DataFrame(rows)
    log.info(f"FG-NET: {len(df)} images, {df.person.nunique() if len(df) else 0} persons")
    if len(df):
        validate_ages(df["csv_age"], "FG-NET", 0, 80)
    return df


def load_agedb(root, log, ages_csv=None):
    anns = glob.glob(os.path.join(root, "**", "agedb_30_ann.txt"), recursive=True)
    if not anns:
        raise SystemExit("AgeDB: agedb_30_ann.txt not found")
    base = os.path.dirname(anns[0])
    pairs = []
    for line in open(anns[0]):
        p = line.split()
        if len(p) == 3:
            pairs.append((int(p[0]), p[1], p[2]))
    log.info(f"AgeDB: {len(pairs)} pairs from {anns[0]}")
    imgs = find_images(root)
    ages = {}
    if ages_csv:
        a = pd.read_csv(ages_csv)
        ages = dict(zip(a["image"].astype(str), a["age"].astype(float)))
        validate_ages(list(ages.values()), "AgeDB ages csv", 0, 100)
        log.info(f"AgeDB: loaded {len(ages)} ages from {ages_csv}")
    else:
        log.warning("AgeDB: NO ages supplied -> age_status='unknown'. Editors/gap categories are DISABLED for AgeDB. "
                    "Supply --agedb-ages (image,age) or estimate ages (scripts/02) and validate them first.")
    return pairs, imgs, ages


def person_split(persons, fracs, seed):
    persons = sorted(set(persons))
    rng = np.random.default_rng(seed)
    rng.shuffle(persons)
    names = list(fracs)
    cuts = np.cumsum([fracs[n] for n in names]) / sum(fracs.values())
    idx = (cuts * len(persons)).astype(int)
    out, start = {}, 0
    for n, end in zip(names, idx):
        out[n] = persons[start:end]
        start = end
    return out


def genuine_pairs(df, cfg, rng, cap_per_cat=None):
    ac = cfg["ages"]
    res = []
    for pid, g in df.groupby("person"):
        g = g.sort_values("age")
        cand = []
        for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
            gap = abs(b["age"] - a["age"])
            if gap >= ac["min_gap"]:
                cand.append((a, b, gap))
        by_cat = defaultdict(list)
        for a, b, gap in cand:
            by_cat[gap_category(gap, ac["small_max"], ac["medium_max"])].append((a, b, gap))
        for cat, lst in by_cat.items():
            if cap_per_cat and len(lst) > cap_per_cat:
                sel = rng.choice(len(lst), cap_per_cat, replace=False)
                lst = [lst[i] for i in sel]
            for a, b, gap in lst:
                res.append(dict(label=1, img1=a["image_id"], img2=b["image_id"], person1=pid, person2=pid,
                                age1=a["age"], age2=b["age"], gap=gap))
    return pd.DataFrame(res)


def matched_impostors(df, gen, cfg, rng, ratio=1.0):
    """Impostor with the SAME gap histogram (+-1 y) and same gender (when known): no age-gap shortcut."""
    ac = cfg["ages"]
    imgs = df.reset_index(drop=True)
    by_age = defaultdict(list)
    for i, a in enumerate(imgs["age"].round().astype(int)):
        by_age[a].append(i)
    res, tries_total, fails = [], 0, 0
    n_target = int(round(len(gen) * ratio))
    gaps = gen["gap"].values
    for k in range(n_target):
        g = gaps[k % len(gaps)]
        ok = False
        for t_ in range(60):
            tries_total += 1
            i = int(rng.integers(len(imgs)))
            a = imgs.iloc[i]
            jit = 0 if t_ < 40 else int(rng.integers(-1, 2))      # exact gap first; +-1y only as a fallback
            tgt = int(round(a["age"] + rng.choice([-1, 1]) * g + jit))
            cands = by_age.get(tgt, [])
            if not cands:
                continue
            j = int(rng.choice(cands))
            b = imgs.iloc[j]
            if b["person"] == a["person"]:
                continue
            if pd.notna(a["gender"]) and pd.notna(b["gender"]) and a["gender"] != b["gender"]:
                continue
            res.append(dict(label=0, img1=a["image_id"], img2=b["image_id"], person1=a["person"], person2=b["person"],
                            age1=a["age"], age2=b["age"], gap=abs(a["age"] - b["age"])))
            ok = True
            break
        fails += (not ok)
    return pd.DataFrame(res), fails


def finalize(pairs, cfg, name):
    ac = cfg["ages"]
    pairs = pairs.copy()
    pairs["category"] = [gap_category(g, ac["small_max"], ac["medium_max"]) for g in pairs["gap"]]
    pairs["pair_id"] = [f"{name}_{i}" for i in range(len(pairs))]
    pairs["cluster"] = pairs["person1"].astype(str)   # bootstrap unit (impostors: first person)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--agedb-ages", default=None, help="CSV with columns image,age (true ages)")
    ap.add_argument("--morph-age-source", choices=["filename", "csv"], default="filename",
                    help="which MORPH age to trust after the audit")
    ap.add_argument("--clean", default=None,
                    help="work/identity_clean.csv from 01b: images with keep=False (ID collisions) are quarantined")
    args = ap.parse_args()
    cfg = env.load_config(args.config)
    log = get_logger("01_pairs", cfg["paths"]["log_dir"])
    wd = cfg["paths"]["work_dir"]
    paths = json.load(open(cfg["paths"]["data_paths_json"]))
    rng = np.random.default_rng(cfg["seed"])
    report = {}

    with step(log, "load + audit MORPH"):
        morph = load_morph(paths["morph"], log)
        report["morph_age_audit"] = audit_morph_age(morph, log)
        col = "fname_age" if args.morph_age_source == "filename" else "csv_age"
        morph["age"] = morph[col].fillna(morph["csv_age"])
        validate_ages(morph["age"], "MORPH", 0, 100)
        log.info(f"MORPH ages taken from {col}; persons={morph.person.nunique()} images={len(morph)}")
        if args.clean:
            cl = pd.read_csv(args.clean, dtype={"image_id": str, "person": str})
            drop = set(cl.loc[~cl.keep.astype(bool), "image_id"])
            n0 = len(morph)
            morph = morph[~morph.image_id.isin(drop)].copy()
            log.info(f"identity cleaning ({args.clean}): quarantined {n0 - len(morph)} images; remaining images={len(morph)} "
                     f"persons={morph.person.nunique()}")
            report["identity_cleaning"] = dict(file=args.clean, quarantined=int(n0 - len(morph)))
        else:
            log.warning("NO identity cleaning applied: shared filename IDs can create false genuine pairs (see 01b)")
        multi = morph.groupby("person").size()
        log.info(f"MORPH persons with >=2 images: {(multi >= 2).sum()}")

    with step(log, "person-disjoint splits"):
        spl = person_split(morph.person.unique(), cfg["splits"], cfg["seed"])
        sets = {k: set(v) for k, v in spl.items()}
        for a, b in itertools.combinations(sets, 2):
            assert not (sets[a] & sets[b]), f"person overlap between {a} and {b}"
        log.info({k: len(v) for k, v in spl.items()})
        atomic_write_json(os.path.join(wd, "splits.json"), spl)

    all_img = [morph]
    with step(log, "MORPH pairs per split"):
        for name, persons in spl.items():
            if name == "view_train":
                log.info("view_train: no evaluation pairs (persons are used only to train views 4/5)")
                continue
            sub = morph[morph.person.isin(set(persons))]
            gen = genuine_pairs(sub, cfg, rng, cfg["pairs"]["max_pairs_per_person_per_category"])
            if gen.empty:
                log.warning(f"{name}: no genuine pairs")
                continue
            imp, fails = matched_impostors(sub, gen, cfg, rng, cfg["pairs"]["impostor_ratio"])
            pairs = finalize(pd.concat([gen, imp], ignore_index=True), cfg, f"morph_{name}")
            pairs["split"] = name
            pairs.to_csv(os.path.join(wd, f"pairs_morph_{name}.csv"), index=False)
            cnt = pairs.groupby(["category", "label"]).size().unstack(fill_value=0)
            log.info(f"morph_{name}: genuine={len(gen)} impostor={len(imp)} (unmatched impostor attempts: {fails})\n{cnt}")

    with step(log, "FG-NET pairs"):
        fg = load_fgnet(paths["fgnet"], log)
        if len(fg):
            fg["age"] = fg["csv_age"]
            gen = genuine_pairs(fg, cfg, rng, None)
            imp, fails = matched_impostors(fg.assign(gender=None), gen, cfg, rng, 1.0)
            pairs = finalize(pd.concat([gen, imp], ignore_index=True), cfg, "fgnet")
            pairs["split"] = "test"
            pairs.to_csv(os.path.join(wd, "pairs_fgnet.csv"), index=False)
            log.info(f"fgnet: genuine={len(gen)} impostor={len(imp)}")
            all_img.append(fg)

    if not paths.get("agedb"):
        log.warning("AgeDB not downloaded (empty slug) -> skipping AgeDB pairs; no pairs_agedb.csv will exist")
    else:
        with step(log, "AgeDB-30 pairs"):
            pairs_raw, imgs, ages = load_agedb(paths["agedb"], log, args.agedb_ages)
            rows = []
            for lab, a, b in pairs_raw:
                ia, ib = os.path.basename(a), os.path.basename(b)
                a1, a2 = ages.get(ia, np.nan), ages.get(ib, np.nan)
                rows.append(dict(label=lab, img1=ia, img2=ib, person1=ia, person2=ib, age1=a1, age2=a2,
                                 gap=abs(a2 - a1) if ages else np.nan))
            ad = pd.DataFrame(rows)
            if ages:
                ad = finalize(ad, cfg, "agedb")
                ad["age_status"] = "known"
            else:
                ad["category"] = "unknown"
                ad["pair_id"] = [f"agedb_{i}" for i in range(len(ad))]
                ad["cluster"] = ad["person1"]
                ad["age_status"] = "unknown"
                report["agedb_ages"] = "UNKNOWN - editors disabled for AgeDB"
            ad["split"] = "test"
            ad.to_csv(os.path.join(wd, "pairs_agedb.csv"), index=False)
            log.info(f"agedb: pairs={len(ad)} age_status={ad.age_status.iloc[0]}")
            ag_img = pd.DataFrame({"dataset": "agedb", "image_id": sorted(set(ad.img1) | set(ad.img2))})
            ag_img["path"] = ag_img["image_id"].map(imgs)
            ag_img["person"] = None
            ag_img["gender"] = None
            ag_img["age"] = ag_img["image_id"].map(ages) if ages else np.nan
            all_img.append(ag_img)

    imgs_all = pd.concat(all_img, ignore_index=True)
    write_table(imgs_all, os.path.join(wd, "images.parquet"))
    atomic_write_json(os.path.join(wd, "audit_report.json"), report)
    log.info(f"wrote images.parquet ({len(imgs_all)} rows) + audit_report.json")


if __name__ == "__main__":
    main()
