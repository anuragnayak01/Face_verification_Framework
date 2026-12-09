#!/usr/bin/env python
"""Step 02 - face-recogniser embeddings (+ gender/age attributes). GPU, sharded over workers, resumable.

--set  orig     : original dataset images (jobs from work/images.parquet)
       sam      : SAM-edited images   (jobs from work/edits/sam/*.png; image_id = cache key)
       fading   : FADING-edited images
--pack buffalo_l (ArcFace w600k_r50, default) | antelopev2 (second recogniser: glintr100; used for IPS cross-check
        and for mining hard impostors so ArcFace is not both scorer and judge)

Two preprocessing modes per image (settles the ArcFace-alignment question with data):
  resize    : image resized to 112x112 as-is (what the old pipeline effectively did)
  canonical : InsightFace detection + 5-point norm_crop (ArcFace's own alignment); NaN row if no face found
Outputs: work/embed/<set>/<pack>/{emb_resize,emb_canonical,ids,attrs}_<chunk>.*

Usage:
  python scripts/02_extract_direct.py --set orig --build-jobs         # once
  python scripts/02_extract_direct.py --set orig --worker 3           # one process per worker slot
"""
import os
import sys
import glob
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401  (caches -> /dev/shm BEFORE other imports)
from common.tableio import write_table, read_table  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common.worker import run_worker  # noqa: E402
from common.cache import atomic_save_npy, atomic_write_bytes  # noqa: E402
from common.embeds import embed_dir  # noqa: E402


def load_app(pack, log):
    import onnxruntime as ort
    from insightface.app import FaceAnalysis
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    log.info(f"onnxruntime providers available: {ort.get_available_providers()}")
    app = FaceAnalysis(name=pack, root=os.environ["INSIGHTFACE_HOME"], providers=prov)
    app.prepare(ctx_id=0, det_size=(320, 320))   # ctx_id 0 = the single device this worker can see
    used = {k: m.session.get_providers()[0] for k, m in app.models.items()}
    log.info(f"insightface pack {pack} loaded; first provider per model: {used}")
    if used.get("recognition") != "CUDAExecutionProvider":
        log.warning("recognition model is NOT on the GPU provider -> this will be slow (check onnxruntime-gpu / CUDA libs)")
    return app


def process(app, out_dir):
    import cv2
    from insightface.utils import face_align
    rec = app.models["recognition"]

    def fn(df, cid):
        embs = {"resize": [], "canonical": []}
        attrs, n_det_fail = [], 0
        for r in df.itertuples():
            img = cv2.imread(r.path)
            if img is None:
                raise RuntimeError(f"cannot read {r.path}")
            e = rec.get_feat([cv2.resize(img, (112, 112))])[0]
            embs["resize"].append(e / np.linalg.norm(e))
            big = img if min(img.shape[:2]) >= 160 else cv2.resize(img, (256, 256))
            faces = app.get(big)
            if faces:
                f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                e = f.normed_embedding   # insightface already aligned with norm_crop and ran the recogniser
                embs["canonical"].append(e / np.linalg.norm(e))
                g = getattr(f, "gender", None)
                attrs.append(dict(image_id=r.image_id, det_ok=True, est_gender=("M" if g == 1 else "F" if g == 0 else None),
                                  est_age=getattr(f, "age", np.nan)))
            else:
                n_det_fail += 1
                embs["canonical"].append(np.full(len(embs["resize"][-1]), np.nan, dtype=np.float32))
                attrs.append(dict(image_id=r.image_id, det_ok=False, est_gender=None, est_age=np.nan))
        for m in embs:
            atomic_save_npy(os.path.join(out_dir, f"emb_{m}_{cid:05d}.npy"), np.stack(embs[m]).astype(np.float32))
        atomic_write_bytes(os.path.join(out_dir, f"attrs_{cid:05d}.csv"), pd.DataFrame(attrs).to_csv(index=False).encode())
        # ids written LAST: a chunk is only visible to loaders once all its arrays exist
        atomic_write_bytes(os.path.join(out_dir, f"ids_{cid:05d}.csv"), pd.DataFrame({"image_id": df["image_id"].values}).to_csv(index=False).encode())
        return dict(n=len(df), detection_failures=n_det_fail)
    return fn


def build_jobs(wd, set_name, log):
    if set_name == "orig":
        imgs = read_table(os.path.join(wd, "images.parquet")).drop_duplicates("image_id")
        imgs = imgs.dropna(subset=["path"]).reset_index(drop=True)[["image_id", "path"]]
    else:
        fs = sorted(glob.glob(os.path.join(wd, "edits", set_name, "*.png")))
        imgs = pd.DataFrame({"image_id": [os.path.basename(f)[:-4] for f in fs], "path": fs})
    log.info(f"{set_name}: {len(imgs)} images to embed")
    return imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", default="orig", choices=["orig", "sam", "fading"])
    ap.add_argument("--pack", default="buffalo_l", choices=["buffalo_l", "antelopev2"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--build-jobs", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="only the first N images (test run)")
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    out_dir = embed_dir(wd, a.set, a.pack)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"02_embed_{a.set}_{a.pack}"
    log = get_logger(tag, cfg["paths"]["log_dir"], None if a.build_jobs else a.worker)
    jobs_path = os.path.join(wd, f"jobs_embed_{a.set}_{a.pack}.parquet")

    if a.build_jobs:
        with step(log, f"build embedding jobs ({a.set})"):
            write_table(build_jobs(wd, a.set, log), jobs_path)
        return

    env.check_shm(cfg["tmp_cache"]["min_free_gb"], log)
    items = read_table(jobs_path)
    if a.smoke:
        items = items.head(a.smoke)
    with step(log, f"load insightface {a.pack} (cache in /dev/shm)"):
        app = load_app(a.pack, log)
    run_worker(items, os.path.join(wd, f"queue_embed_{a.set}_{a.pack}" + ("_smoke" if a.smoke else "")), a.worker,
               process(app, out_dir), cfg, log, tag)


if __name__ == "__main__":
    main()
