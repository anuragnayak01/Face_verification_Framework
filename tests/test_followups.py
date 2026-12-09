"""scripts/13_followups.py on the synthetic data of test_extra_analyses (planted: SAM adds nothing, signal is linear in score + gap)."""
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
    imgs = read_table(os.path.join(wd, "images.parquet")).drop_duplicates("image_id")
    extra = []                                            # the synthetic table lists first images only; real tables list every image
    for f in os.listdir(wd):
        if f.startswith("pairs_") and f.endswith(".csv"):
            pp = pd.read_csv(os.path.join(wd, f))
            extra.append(pd.DataFrame({"dataset": "fgnet", "image_id": pp.img2, "person": pp.person1, "age": pp.age2, "gender": "M"}))
    imgs = pd.concat([imgs] + extra).drop_duplicates("image_id").reset_index(drop=True)
    d = os.path.join(tmp, "img"); os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(3)
    paths = []
    for i in imgs.image_id:
        p = os.path.join(d, f"{abs(hash(str(i))) % 10**9}.png")
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype("uint8")).save(p); paths.append(p)
    imgs["path"] = paths
    write_table(imgs, os.path.join(wd, "images.parquet"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "13_followups.py"), "--config", cpath, "--n-boot", "60"], capture_output=True, text=True)
    print(r.stdout[-1500:]); assert r.returncode == 0, r.stderr[-3000:]
    out = os.path.join(wd, "results_followups")
    for f in ("mcnemar_fused.csv", "gbm_fusion.csv", "failure_cases.csv", "failure_cases.png"):
        assert os.path.exists(os.path.join(out, f)), f"missing {f}"
    mc = pd.read_csv(os.path.join(out, "mcnemar_fused.csv"))
    sam = mc[(mc.model_a == "lr_sam") & (mc.model_b == "lr_direct") & (mc.category == "all")]
    print(sam[["dataset", "acc_a", "acc_b", "acc_diff", "acc_diff_lo", "acc_diff_hi"]].round(4).to_string(index=False))
    assert len(sam) >= 3 and (sam.acc_diff.abs() < 0.05).all()                      # SAM adds nothing -> no large accuracy change
    g = pd.read_csv(os.path.join(out, "gbm_fusion.csv"))
    gg = g[(g.model_a == "gbm_direct") & (g.model_b == "lr_direct") & (g.category == "all")]
    print(gg[["dataset", "auc_a", "auc_b", "auc_diff", "lo", "hi", "p_holm"]].round(4).to_string(index=False))
    assert len(gg) >= 3 and {"p_holm", "supported_gain", "supported_loss"} <= set(g.columns)
    fc = pd.read_csv(os.path.join(out, "failure_cases.csv"))
    assert set(fc.kind) == {"false accept (look-alike impostor)", "false reject (same person)"} and len(fc) == 8
    assert (fc[fc.label == 0].score.values > fc[fc.label == 1].score.values.min() - 100).all()
    print("FOLLOWUPS TEST PASSED; outputs in", out)


if __name__ == "__main__":
    main()
