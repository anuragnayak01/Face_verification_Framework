import os, sys, importlib.util, logging
import numpy as np, pandas as pd, cv2, torch
from PIL import Image
from torchvision import transforms
root = os.path.expanduser("~/gafnet2"); sys.path.insert(0, root); os.chdir(root)
from common import env, sam_align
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

SC, DY = cfg["editors"]["sam"].get("align_scale", 0.9), cfg["editors"]["sam"].get("align_dy", 12.0)
def align2(pil, f): return sam_align.align_face(pil, f.kps, SC, DY)
def hop(s, t, h):
    gap = abs(t - s); n = max(1, int(np.ceil(gap / h)))
    a = [int(round(s + (t - s) * (i + 1) / n)) for i in range(n)]; a[-1] = int(t); return a
j = read_table(f"{wd}/jobs_sam.parquet").drop_duplicates("image_id")
j = j[(j.target_age - j.source_age).abs() > 15]
print("jobs with |gap|>15 available:", len(j), flush=True)
j = j.sample(min(200, len(j)), random_state=11)
rows = []
for r in j.itertuples():
    o = Image.open(r.path).convert("RGB"); fo = face(o)
    if fo is None: continue
    al = align2(o, fo); s, t = float(r.source_age), float(r.target_age)
    conds = {"single_step": [int(round(t))], "hop_20y": hop(s, t, 20), "hop_10y": hop(s, t, 10), "hop_5y (current)": hop(s, t, 5)}
    row = dict(gap=abs(t - s))
    for k, ages in conds.items():
        fe = face(run(al, ages)); row[k] = float(np.dot(fo.normed_embedding, fe.normed_embedding)) if fe is not None else np.nan
    rows.append(row)
    if len(rows) >= 80: break
d = pd.DataFrame(rows); cols = [c for c in d.columns if c != "gap"]
d["gap_bin"] = pd.cut(d.gap, [15, 25, 40, 100], labels=["16-25", "26-40", ">40"])
print("images:", len(d), "| mean |age change| %.1f" % d.gap.mean())
print("ArcFace cosine, original vs edit, ALIGNED input, large age changes (|gap|>15)")
print(pd.DataFrame({"mean": d[cols].mean(), "median": d[cols].median(), "detected": d[cols].notna().sum()}).round(3))
print("\nby age-change bin (mean cosine, n)"); print(d.groupby("gap_bin", observed=True)[cols].agg("mean").round(3).assign(n=d.groupby("gap_bin", observed=True).size()))
print("SAM_LARGE_DONE")
