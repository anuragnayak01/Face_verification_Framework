#!/usr/bin/env python
"""Step 03 - SAM age editing (view 2). GPU, sharded over workers, resumable per image.

Each job = (image, target_age). |gap| > sam_multistep_over -> multi-step in sam_step-year increments.
Output: work/edits/sam/<key>.png (+ .json with IPS-ready meta). Jobs with UNKNOWN ages are never created.

Assumes the official SAM repo (yuval-alaluf/SAM) cloned at editors.sam.repo_dir and the checkpoint
sam_ffhq_aging.pt at editors.sam.checkpoint. API usage (pSp, AgeTransformer) follows the repo's inference
scripts: VERIFY on first run with  --smoke 20  and look at the saved images before launching all workers.

INPUT ALIGNMENT (v2): each source image is face-aligned (insightface 5-point landmarks -> FFHQ-style template, see
common/sam_align.py) before SAM. v1 fed the raw image resized to 256 and lost identity (ArcFace cos original-vs-own-edit 0.05).
Images with no detectable face fall back to the raw resize and are flagged "aligned": false in the .json meta.

Usage:
  python scripts/03_edit_sam.py --build-jobs
  python scripts/03_edit_sam.py --worker 4
"""
import os
import sys
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.tableio import write_table, read_table  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common.log import get_logger, step, log_gpu  # noqa: E402
from common.worker import run_worker, build_edit_jobs  # noqa: E402
from common.cache import atomic_write_bytes, atomic_write_json  # noqa: E402
from common.editors import edit_key, VERSIONS  # noqa: E402
from common.sam_align import detect_kps, align_face  # noqa: E402

SAM_AGE_RANGE = (0, 100)      # SAM conditions on any age channel, but FFHQ-Aging coverage is adult-heavy
EDITOR_VERSION = VERSIONS["sam"]


def load_sam(cfg, log, worker):
    import torch
    from argparse import Namespace
    repo = cfg["editors"]["sam"]["repo_dir"]
    sys.path.insert(0, repo)
    from models.psp import pSp                         # noqa: E402  (from the SAM repo)
    from datasets.augmentations import AgeTransformer  # noqa: E402
    ck = cfg["editors"]["sam"]["checkpoint"]
    if not os.path.exists(ck):
        raise FileNotFoundError(f"SAM checkpoint missing: {ck} (download into /dev/shm/torch-cache first)")
    budget = [w for w in cfg["workers"] if w["id"] == worker][0]["mem_gb"]
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    torch.cuda.set_per_process_memory_fraction(min(budget / total, 1.0))
    log.info(f"worker {worker}: GPU total {total:.1f} GB, per-process budget {budget} GB")
    d = torch.load(ck, map_location="cpu", weights_only=False)  # trusted official checkpoint (contains an opts dict)
    opts = d["opts"]
    opts["checkpoint_path"] = ck
    opts["device"] = "cuda"
    net = pSp(Namespace(**opts)).eval().cuda()
    log.info("SAM pSp loaded")
    return net, AgeTransformer


def load_face_app(log):
    """insightface detector only (landmarks for alignment)."""
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", root=os.environ["INSIGHTFACE_HOME"], allowed_modules=["detection"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(320, 320))
    log.info("insightface detector loaded for SAM input alignment")
    return app


def process(net, AgeTransformer, out_dir, cfg, log, fapp):
    import torch
    from PIL import Image
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ac = cfg["ages"]
    sc = cfg["editors"]["sam"].get("align_scale", 0.9)
    dy = cfg["editors"]["sam"].get("align_dy", 12.0)

    def to_img(t):
        a = ((t.squeeze(0).clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(a).resize((256, 256), Image.BILINEAR)   # SAM emits 1024^2; ArcFace input is 112 anyway

    @torch.no_grad()
    def edit(img, src_age, tgt_age):
        gap = abs(tgt_age - src_age)
        n = 1 if gap <= ac["sam_multistep_over"] else int(np.ceil(gap / ac["sam_step"]))
        ages = [int(round(src_age + (tgt_age - src_age) * (i + 1) / n)) for i in range(n)]
        ages[-1] = int(tgt_age)
        cur = img
        for a in ages:
            x = AgeTransformer(target_age=a)(tf(cur)).unsqueeze(0).cuda().float()
            y = net(x, randomize_noise=False, resize=False)
            cur = to_img(y[0])
        return cur, ages

    def fn(df, cid):
        n_new = n_skip = n_unaligned = 0
        t_pass = 0.0
        for r in df.itertuples():
            key = edit_key("sam", r.image_id, r.target_age)
            out = os.path.join(out_dir, f"{key}.png")
            if os.path.exists(out):
                n_skip += 1
                continue
            if not (SAM_AGE_RANGE[0] <= r.target_age <= SAM_AGE_RANGE[1]):
                continue
            t0 = time.time()
            o = Image.open(r.path).convert("RGB")
            kps = detect_kps(fapp, o)
            img = align_face(o, kps, sc, dy) if kps is not None else None
            aligned = img is not None
            if not aligned:
                img = o.resize((256, 256))
                n_unaligned += 1
            res, ages = edit(img, r.source_age, r.target_age)
            import io
            b = io.BytesIO()
            res.save(b, format="PNG")
            atomic_write_bytes(out, b.getvalue())
            atomic_write_json(out.replace(".png", ".json"), dict(image_id=r.image_id, source_age=r.source_age, target_age=r.target_age,
                                                                  steps=ages, editor=EDITOR_VERSION, aligned=aligned, seconds=time.time() - t0))
            t_pass += time.time() - t0
            n_new += 1
        if n_unaligned:
            log.warning(f"chunk {cid}: {n_unaligned}/{n_new} images had no detectable face and were NOT aligned")
        return dict(new=n_new, cached=n_skip, unaligned=n_unaligned, sec_per_new=(t_pass / n_new if n_new else None))
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--build-jobs", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    out_dir = os.path.join(wd, "edits", "sam")
    os.makedirs(out_dir, exist_ok=True)
    log = get_logger("03_sam", cfg["paths"]["log_dir"], None if a.build_jobs else a.worker)
    jobs_path = os.path.join(wd, "jobs_sam.parquet")

    if a.build_jobs:
        with step(log, "build SAM jobs"):
            pcs = [os.path.join(wd, f) for f in os.listdir(wd) if f.startswith("pairs_") and f.endswith(".csv")]
            df = build_edit_jobs(wd, os.path.join(wd, "images.parquet"), pcs, cfg["ages"], log)
            write_table(df, jobs_path)
        return

    env.check_shm(cfg["tmp_cache"]["min_free_gb"], log)
    getattr(env, "require_gpu", lambda *_: None)(log)
    items = read_table(jobs_path)
    if a.smoke:
        items = items.head(a.smoke)
    with step(log, "load SAM"):
        net, AT = load_sam(cfg, log, a.worker)
        fapp = load_face_app(log)
        log_gpu(log, "after model load")
    run_worker(items, os.path.join(wd, "queue_sam" + ("_smoke" if a.smoke else "")), a.worker,
               process(net, AT, out_dir, cfg, log, fapp), cfg, log, "sam")


if __name__ == "__main__":
    main()
