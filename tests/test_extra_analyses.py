"""Test scripts/12_extra_analyses.py on synthetic scores with a KNOWN structure.

Planted truth:
  * direct ArcFace separates well for small gaps and poorly for large gaps (from test_fuse_synthetic.make_scores)
  * SAM score = direct + noise (adds nothing) and impostor SAM scores are shifted UP in the 'drift' check
  * gender is random -> no group gap
Run: python tests/test_extra_analyses.py
"""
import os
import sys
import subprocess
import tempfile

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from common.tableio import write_table  # noqa: E402
from test_fuse_synthetic import make_pairs, make_scores  # noqa: E402


def main():
    rng = np.random.default_rng(1)
    tmp = tempfile.mkdtemp()
    wd = os.path.join(tmp, "work")
    os.makedirs(os.path.join(wd, "scores"))
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    cfg["paths"].update(work_dir=wd, log_dir=os.path.join(tmp, "logs"))
    cpath = os.path.join(tmp, "config.yaml")
    yaml.safe_dump(cfg, open(cpath, "w"))
    sets = {"morph_fusion_fit": (500, 0.0), "morph_calib": (600, 0.0), "morph_calib_hard": (600, 0.3),
            "morph_test": (500, 0.0), "morph_test_hard": (500, 0.3), "fgnet": (300, 0.2), "fgnet_hard": (300, 0.4)}
    img_rows = []
    for name, (n, shift) in sets.items():
        p = make_pairs(name, n, rng, True)
        p.to_csv(os.path.join(wd, f"pairs_{name}.csv"), index=False)
        d, s, f = make_scores(p, rng, shift)
        d["direct_arc2"] = d["direct_arc"] + 0.03 * rng.normal(size=len(d))      # second recogniser
        imp = p.label.values == 0
        s.loc[imp, "sam_arc_mean"] += 0.02                                     # SAM raises impostor similarity
        s["sam_ips2"] = 0.35 + 0.05 * rng.normal(size=len(s))
        write_table(d, os.path.join(wd, "scores", f"direct__{name}.parquet"))
        write_table(s, os.path.join(wd, "scores", f"sam__{name}.parquet"))
        ds = "morph" if name.startswith("morph") else "fgnet"
        for r in p.itertuples():
            img_rows.append(dict(dataset=ds, image_id=r.img1, person=r.person1, age=r.age1, gender=rng.choice(["M", "F"])))
    imgs = pd.DataFrame(img_rows)
    imgs["age"] = rng.uniform(15, 70, len(imgs))                # make_pairs uses a constant age; the probe needs variance
    write_table(imgs, os.path.join(wd, "images.parquet"))
    # planted age signal in the raw embeddings -> the probe must find it (and the shuffled control must not)
    import json
    from common.embeds import embed_dir
    morph = imgs[imgs.dataset == "morph"].drop_duplicates("image_id")
    json.dump({"test": sorted(set(morph.person.astype(str)))}, open(os.path.join(wd, "splits.json"), "w"))
    ed = embed_dir(wd, "orig", "buffalo_l")
    os.makedirs(ed, exist_ok=True)
    emb = rng.normal(size=(len(morph), 8))
    emb[:, 0] = morph.age.values / 30.0 + 0.1 * rng.normal(size=len(morph)) + (morph.person.astype(int).values % 7) * 0.5
    pd.DataFrame({"image_id": morph.image_id.values}).to_csv(os.path.join(ed, "ids_0.csv"), index=False)
    np.save(os.path.join(ed, "emb_canonical_0.npy"), emb.astype("float32"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "12_extra_analyses.py"), "--config", cpath, "--n-boot", "60"],
                       capture_output=True, text=True)
    print(r.stdout[-1200:])
    assert r.returncode == 0, r.stderr[-3000:]
    out = os.path.join(wd, "results_extra")
    for f in ("verification_metrics.csv", "roc_det_points.csv", "cosine_distributions.csv", "cosine_genuine_vs_impostor_means.csv",
              "sam_impostor_drift.csv", "sam_far_at_fixed_threshold.csv", "sam_identity_preservation.csv", "performance_by_group.csv",
              "gap_error_sensitivity.csv", "auc_by_younger_age.csv", "mcnemar_accept_threshold.csv", "age_probe_raw_embeddings.csv",
              "report_extra.md"):
        assert os.path.exists(os.path.join(out, f)), f"missing {f}"
    vm = pd.read_csv(os.path.join(out, "verification_metrics.csv"))
    small = vm[(vm.dataset == "morph_test") & (vm.score == "arcface_raw") & (vm.category == "small")].iloc[0]
    large = vm[(vm.dataset == "morph_test") & (vm.score == "arcface_raw") & (vm.category == "large")].iloc[0]
    print(f"planted: ArcFace AUC small={small.auc:.3f} large={large.auc:.3f}; EER small={small.eer:.3f} large={large.eer:.3f}")
    assert small.auc > large.auc + 0.1 and small.eer < large.eer
    assert small.auc_lo <= small.auc <= small.auc_hi
    # TAR@0.1% FAR only reported when >= 5 false accepts are resolvable
    assert vm[(vm.n_imp * 0.001 < 5)].tar_far01pct.isna().all()
    cos = pd.read_csv(os.path.join(out, "cosine_genuine_vs_impostor_means.csv"))
    assert cos.genuine_above_impostor.all(), cos[~cos.genuine_above_impostor]
    drift = pd.read_csv(os.path.join(out, "sam_impostor_drift.csv"))
    imp_d = drift[(drift.dataset == "morph_test") & (drift.category == "all") & (drift.label == "impostor")].iloc[0]
    gen_d = drift[(drift.dataset == "morph_test") & (drift.category == "all") & (drift.label == "genuine")].iloc[0]
    print(f"planted drift: impostor mean_delta={imp_d.mean_delta:.4f} genuine={gen_d.mean_delta:.4f}")
    assert imp_d.mean_delta > gen_d.mean_delta + 0.01
    gr = pd.read_csv(os.path.join(out, "performance_by_group.csv"))
    assert set(gr.group) == {"M", "F"}
    mc = pd.read_csv(os.path.join(out, "mcnemar_accept_threshold.csv"))
    assert {"mcnemar_exact_p", "acc_diff_lo", "acc_diff_hi"} <= set(mc.columns) and len(mc) >= 4
    gn = pd.read_csv(os.path.join(out, "gap_error_sensitivity.csv"))
    assert set(gn.gap_error_sd_years) == {0, 1, 2, 5, 10}
    pr = pd.read_csv(os.path.join(out, "age_probe_raw_embeddings.csv"))
    print(pr.round(3).to_string(index=False))
    assert pr.ridge_r2_shuffled_age_control.abs().max() < 0.1, pr
    print("EXTRA ANALYSES TEST PASSED; outputs in", out)
    return tmp, cpath, wd


if __name__ == "__main__":
    main()
