#!/usr/bin/env python
"""Step 07 - inputs for the graph view: 68 landmarks + 9 region embeddings per ORIGINAL image. GPU, sharded.

Each image is resized to 256x256, faces detected, 68 landmarks taken from insightface's landmark_3d_68 (x,y).
Each of 9 regions (common/graphdef.py) is cropped (square, expanded), resized to 112, and embedded with the
recognition model -> 'deep local appearance' node features (512-d). Images without a detection get ok=0 and NaNs
(counted and logged; never silently dropped: the graph score becomes NaN and fusion falls back).

Outputs: work/graph_inputs/{lm,reg,ok,ids}_<chunk>.*
Usage: --build-jobs once, then --worker N (launch_workers.sh graph_inputs)
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.tableio import write_table, read_table  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common.worker import run_worker  # noqa: E402
from common.cache import atomic_save_npy, atomic_write_bytes  # noqa: E402
from common.graphdef import region_boxes, N_NODES  # noqa: E402


def load_app(log):
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", root=os.environ["INSIGHTFACE_HOME"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(320, 320))
    if "landmark_3d_68" not in app.models:
        raise RuntimeError(f"landmark_3d_68 model missing in pack; have {list(app.models)}")
    log.info(f"models: {list(app.models)}")
    return app


def process(app, out_dir):
    import cv2
    rec = app.models["recognition"]

    def fn(df, cid):
        n = len(df)
        lm = np.full((n, 68, 2), np.nan, np.float32)
        reg = np.full((n, N_NODES, 512), np.nan, np.float32)
        ok = np.zeros(n, np.uint8)
        for k, r in enumerate(df.itertuples()):
            img = cv2.imread(r.path)
            if img is None:
                raise RuntimeError(f"cannot read {r.path}")
            img = cv2.resize(img, (256, 256))
            faces = app.get(img)
            if not faces:
                continue
            f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            pts = np.asarray(f.landmark_3d_68)[:, :2].astype(np.float32)
            crops = []
            for (x0, y0, x1, y1) in region_boxes(pts):
                x0, y0, x1, y1 = [int(round(v)) for v in (x0, y0, x1, y1)]
                pad = max(0, -x0, -y0, x1 - 256, y1 - 256)
                big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT) if pad else img
                crops.append(cv2.resize(big[y0 + pad:y1 + pad, x0 + pad:x1 + pad], (112, 112)))
            e = rec.get_feat(crops)
            reg[k] = e / np.linalg.norm(e, axis=1, keepdims=True)
            lm[k], ok[k] = pts, 1
        atomic_save_npy(os.path.join(out_dir, f"lm_{cid:05d}.npy"), lm)
        atomic_save_npy(os.path.join(out_dir, f"reg_{cid:05d}.npy"), reg)
        atomic_save_npy(os.path.join(out_dir, f"ok_{cid:05d}.npy"), ok)
        atomic_write_bytes(os.path.join(out_dir, f"ids_{cid:05d}.csv"), pd.DataFrame({"image_id": df["image_id"].values}).to_csv(index=False).encode())
        return dict(n=n, landmark_failures=int((1 - ok).sum()))
    return fn


def load_graph_inputs(wd):
    """-> (ids list, lm (N,68,2), reg (N,9,512), ok (N,))  concatenated over chunks."""
    import glob
    ids, lm, reg, ok = [], [], [], []
    for f in sorted(glob.glob(os.path.join(wd, "graph_inputs", "ids_*.csv"))):
        c = os.path.basename(f)[4:-4]
        ids += pd.read_csv(f)["image_id"].astype(str).tolist()
        lm.append(np.load(os.path.join(wd, "graph_inputs", f"lm_{c}.npy")))
        reg.append(np.load(os.path.join(wd, "graph_inputs", f"reg_{c}.npy")))
        ok.append(np.load(os.path.join(wd, "graph_inputs", f"ok_{c}.npy")))
    return ids, np.concatenate(lm), np.concatenate(reg), np.concatenate(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--build-jobs", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    out_dir = os.path.join(wd, "graph_inputs")
    os.makedirs(out_dir, exist_ok=True)
    log = get_logger("07_graph_inputs", cfg["paths"]["log_dir"], None if a.build_jobs else a.worker)
    jobs_path = os.path.join(wd, "jobs_graph_inputs.parquet")
    if a.build_jobs:
        imgs = read_table(os.path.join(wd, "images.parquet")).drop_duplicates("image_id").dropna(subset=["path"])
        write_table(imgs[["image_id", "path"]].reset_index(drop=True), jobs_path)
        log.info(f"{len(imgs)} images")
        return
    items = read_table(jobs_path)
    if a.smoke:
        items = items.head(a.smoke)
    with step(log, "load insightface"):
        app = load_app(log)
    run_worker(items, os.path.join(wd, "queue_graph_inputs" + ("_smoke" if a.smoke else "")), a.worker, process(app, out_dir), cfg, log, "graph_inputs")


if __name__ == "__main__":
    main()
