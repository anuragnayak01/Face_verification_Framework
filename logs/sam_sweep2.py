import os, sys, importlib.util, logging
import numpy as np, pandas as pd, cv2, torch
from PIL import Image
from torchvision import transforms
root = os.path.expanduser("~/gafnet2"); sys.path.insert(0, root); os.chdir(root)
from common import env
from common.tableio import read_table
from insightface.app import FaceAnalysis
cfg = env.load_config(None); wd = cfg["paths"]["work_dir"]; ac = cfg["ages"]
spec = importlib.util.spec_from_file_location("sam03", os.path.join(root, "scripts", "03_edit_sam.py"))
sam = importlib.util.module_from_spec(spec); spec.loader.exec_module(sam)
net, AT = sam.load_sam(cfg, logging.getLogger("ctl"), cfg["workers"][0]["id"])
app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"]); app.prepare(ctx_id=0, det_size=(320, 320))
tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

def face(pil):
    f = app.get(cv2.cvtColor(np.array(pil.resize((256, 256))), cv2.COLOR_RGB2BGR))
    return max(f, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])) if f else None

TMPL = np.float32([[88, 108], [168, 108], [128, 148], [96, 184], [160, 184]])   # approximate FFHQ-style 5-point layout at 256px
def align(pil, f):
    M, _ = cv2.estimateAffinePartial2D(f.kps.astype("float32"), TMPL, method=cv2.LMEDS)
    a = cv2.warpAffine(np.array(pil.resize((256, 256))), M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    return Image.fromarray(a)

@torch.no_grad()
def run(img, ages):
    cur = img
    for a in ages:
        x = AT(target_age=int(a))(tf(cur)).unsqueeze(0).cuda().float()
        y = net(x, randomize_noise=False, resize=False)
        cur = Image.fromarray(((y[0].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()).resize((256, 256), Image.BILINEAR)
    return cur

def steps(s, t):
    gap = abs(t - s); n = 1 if gap <= ac["sam_multistep_over"] else int(np.ceil(gap / ac["sam_step"]))
    a = [int(round(s + (t - s) * (i + 1) / n)) for i in range(n)]; a[-1] = int(t); return a

import json
imgs = read_table(f"{wd}/images.parquet").drop_duplicates("image_id")
vt = set(map(str, json.load(open(f"{wd}/splits.json"))["view_train"]))
pool = imgs[imgs.person.astype(str).isin(vt) & imgs.age.notna()]
print("view_train images available:", len(pool), flush=True)
pool = pool.sample(min(150, len(pool)), random_state=5)
items = []
for r in pool.itertuples():
    o = Image.open(r.path).convert("RGB"); fo = face(o)
    if fo is not None: items.append((o, fo, int(round(float(r.age)))))
    if len(items) >= 40: break
print("view_train images used:", len(items), flush=True)
out = []
for sc, dy in [(0.9, 12), (0.8, 12)] + [(s, d) for s in [0.6, 0.7, 0.8] for d in [12, 20, 28]]:
    T = (TMPL - 128) * sc + 128; T[:, 1] += dy
    cs = []
    for o, fo, a in items:
        M, _ = cv2.estimateAffinePartial2D(fo.kps.astype("float32"), T.astype("float32"), method=cv2.LMEDS)
        al = Image.fromarray(cv2.warpAffine(np.array(o.resize((256, 256))), M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101))
        fe = face(run(al, [a])); cs.append(float(np.dot(fo.normed_embedding, fe.normed_embedding)) if fe is not None else np.nan)
    out.append(dict(scale=sc, dy=dy, mean_cos=np.nanmean(cs), median_cos=np.nanmedian(cs), detected=int(np.sum(~np.isnan(cs)))))
    print(sc, dy, round(out[-1]["mean_cos"], 3), flush=True)
print(pd.DataFrame(out).drop_duplicates(["scale", "dy"]).sort_values("mean_cos", ascending=False).round(3).to_string(index=False))
print("SAM_SWEEP2_DONE")
