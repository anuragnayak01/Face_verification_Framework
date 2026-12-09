"""Face alignment for SAM inputs. SAM (pSp encoder + StyleGAN2 FFHQ-aging) was trained on FFHQ-aligned 256px crops;
feeding the raw image resized to 256 loses identity (measured: ArcFace cosine original vs reconstruction 0.056 raw,
0.43 aligned with the template below). The 5-point template (eyes, nose, mouth corners) was tuned by a grid search
over scale and vertical shift on view_train persons only (reconstruction identity; no verification labels used):
best scale 0.9, dy +12 px."""
import numpy as np
import cv2
from PIL import Image

BASE = np.float32([[88, 108], [168, 108], [128, 148], [96, 184], [160, 184]])   # 256px layout, before scale/shift
SIZE = 256


def template(scale=0.9, dy=12.0):
    T = (BASE - 128.0) * float(scale) + 128.0
    T[:, 1] += float(dy)
    return T.astype(np.float32)


def detect_kps(app, pil):
    """5 landmarks of the largest face, in the coordinates of the image resized to 256x256; None if no face."""
    bgr = cv2.cvtColor(np.array(pil.convert("RGB").resize((SIZE, SIZE))), cv2.COLOR_RGB2BGR)
    faces = app.get(bgr)
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    return np.asarray(f.kps, dtype=np.float32)


def align_matrix(kps, scale=0.9, dy=12.0):
    M, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), template(scale, dy), method=cv2.LMEDS)
    return M


def align_face(pil, kps, scale=0.9, dy=12.0):
    """Similarity-warp the 256-resized image so the landmarks land on the template. None if the fit fails."""
    M = align_matrix(kps, scale, dy)
    if M is None:
        return None
    a = cv2.warpAffine(np.array(pil.convert("RGB").resize((SIZE, SIZE))), M, (SIZE, SIZE),
                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    return Image.fromarray(a)
