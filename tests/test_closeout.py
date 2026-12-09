"""scripts/14_closeout.py on the synthetic data of test_extra_analyses.

Planted: SAM adds nothing (fwd = bwd = direct + 0.02 for every pair); a +0.02 shift is the wrong way for impostors and the right way for genuines; hard impostor lists contain repeated image pairs (dedupe must find them).
Run: python tests/test_closeout.py
"""
import os, sys, subprocess
import numpy as np
import pandas as pd
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
from common.tableio import read_table, write_table  # noqa: E402
import test_extra_analyses  # noqa: E402


def main():
    tmp, cpath, wd = test_extra_analyses.main()
    rng = np.random.default_rng(5)
    for name in ("morph_fusion_fit", "morph_calib", "morph_calib_hard", "morph_test", "morph_test_hard", "fgnet", "fgnet_hard"):
        sp = os.path.join(wd, "scores", f"sam__{name}.parquet")
        s = read_table(sp)
        dr = read_table(os.path.join(wd, "scores", f"direct__{name}.parquet")).set_index("pair_id").direct_arc
        m = dr.loc[s.pair_id].values + 0.02                                    # NULL plant: SAM = direct + a constant shift for ALL pairs (no label information)
        s["sam_arc_mean"] = m
        s["sam_arc_fwd"], s["sam_arc_bwd"] = m, m
        s["sam_ips_fwd"], s["sam_ips_bwd"] = s.sam_ips + 0.01, s.sam_ips - 0.01
        write_table(s, sp)
        if name in ("morph_test_hard", "fgnet_hard"):                         # repeat 40% of the impostor pairs under new pair ids
            p = pd.read_csv(os.path.join(wd, f"pairs_{name}.csv"))
            dup = p[p.label == 0].sample(frac=0.4, random_state=1).copy()
            dup["pair_id"] = dup.pair_id + "_dup"
            pd.concat([p, dup]).to_csv(os.path.join(wd, f"pairs_{name}.csv"), index=False)
            for view in ("direct", "sam"):
                vp = os.path.join(wd, "scores", f"{view}__{name}.parquet")
                v = read_table(vp)
                vd = v[v.pair_id.isin(dup.pair_id.str.replace("_dup", "", regex=False))].copy()
                vd["pair_id"] = vd.pair_id + "_dup"
                write_table(pd.concat([v, vd]), vp)
    imgs = read_table(os.path.join(wd, "images.parquet")).drop_duplicates("image_id")
    extra = []
    for f in os.listdir(wd):
        if f.startswith("pairs_") and f.endswith(".csv"):
            pp = pd.read_csv(os.path.join(wd, f))
            extra.append(pd.DataFrame({"dataset": "fgnet", "image_id": pp.img2, "person": pp.person1, "age": pp.age2, "gender": "M"}))
    imgs = pd.concat([imgs] + extra).drop_duplicates("image_id").reset_index(drop=True)
    d = os.path.join(tmp, "img"); os.makedirs(d, exist_ok=True)
    paths = []
    for i in imgs.image_id:
        p = os.path.join(d, f"{abs(hash(str(i))) % 10**9}.png")
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype("uint8")).save(p); paths.append(p)
    imgs["path"] = paths
    imgs["person"] = imgs["person"].astype(str)
    write_table(imgs, os.path.join(wd, "images.parquet"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "14_closeout.py"), "--config", cpath, "--n-boot", "60"], capture_output=True, text=True)
    print(r.stdout[-2500:]); assert r.returncode == 0, r.stderr[-3000:]
    out = os.path.join(wd, "results_closeout")
    for f in ("dedupe.csv", "dedupe_paired.csv", "onesided_sam.csv", "rf_fusion.csv", "wrongway_summary.csv", "wrongway_cases.csv",
              "wrongway_cases.png", "cost_sensitive.csv", "calibration.csv", "reliability_bins.csv", "reliability.png"):
        assert os.path.exists(os.path.join(out, f)), f"missing {f}"
    dd = pd.read_csv(os.path.join(out, "dedupe.csv"))
    a = dd[(dd.dataset == "fgnet_hard") & (dd.category == "all") & (dd.score == "arcface_raw")].set_index("version")
    print(a[["n_rows", "n_impostor", "auc", "auc_lo", "auc_hi"]].round(4))
    assert a.loc["full_list", "n_rows"] > a.loc["unique_pairs", "n_rows"] and a.loc["full_list", "n_impostor"] > a.loc["unique_pairs", "n_impostor"]
    os_ = pd.read_csv(os.path.join(out, "onesided_sam.csv"))
    assert {"lr_sam_young", "lr_sam_old", "lr_sam_both"} <= set(os_.model_a) and not os_.supported_gain.any()   # SAM adds nothing -> no supported gain
    ww = pd.read_csv(os.path.join(out, "wrongway_summary.csv"))
    w = ww[(ww.dataset == "morph_test") & (ww.category == "all")].set_index("pair_type")
    print(w[["n", "frac_wrong_way", "mean_change"]].round(3))
    assert w.loc["impostor", "frac_wrong_way"] > 0.95 and w.loc["genuine", "frac_wrong_way"] < 0.05   # +0.02 for everyone: wrong way for impostors, right way for genuines
    cs = pd.read_csv(os.path.join(out, "cost_sensitive.csv"))
    c = cs[(cs.dataset == "morph_test") & (cs.score == "lr_direct")].sort_values("cost_ratio_FA_to_FR")
    print(c[["cost_ratio_FA_to_FR", "far", "frr"]].round(4).to_string(index=False))
    assert c.far.iloc[-1] <= c.far.iloc[0] + 1e-9 and c.frr.iloc[-1] >= c.frr.iloc[0] - 1e-9   # higher FA cost -> fewer false accepts, more rejects
    ca = pd.read_csv(os.path.join(out, "calibration.csv"))
    print(ca[ca.score == "lr_direct"][["dataset", "platt", "n_pairs", "ece", "brier"]].round(4).to_string(index=False))
    assert {"zero_shot", "recalibrated"} <= set(ca.platt) and (ca.ece.between(0, 1)).all()
    z = ca[(ca.dataset == "morph_test") & (ca.score == "lr_direct") & (ca.platt == "zero_shot")].iloc[0]
    assert z.ece < 0.1                                                       # in-domain Platt on a calibration split of the same distribution is well calibrated
    print("CLOSEOUT TEST PASSED; outputs in", out)


if __name__ == "__main__":
    main()
