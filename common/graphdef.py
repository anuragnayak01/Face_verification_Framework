"""Face-graph definition on the iBUG 68-point landmark layout (insightface landmark_3d_68 uses the same layout).

9 region nodes. Region embedding = ArcFace on the cropped region (see scripts/07). Edges = fully connected,
edge features = (distance / inter-ocular distance, cos(angle), sin(angle)).
NOTE: the paper idea used dlib landmarks; here the 68 points come from insightface to avoid a dlib build.
"""
import numpy as np

REGIONS = {
    "jaw_left": list(range(0, 9)),
    "jaw_right": list(range(8, 17)),
    "brow_left": list(range(17, 22)),
    "brow_right": list(range(22, 27)),
    "nose": list(range(27, 36)),
    "eye_left": list(range(36, 42)),
    "eye_right": list(range(42, 48)),
    "mouth_outer": list(range(48, 60)),
    "mouth_inner": list(range(60, 68)),
}
REGION_NAMES = list(REGIONS)
N_NODES = len(REGION_NAMES)


def region_boxes(lm68, expand=1.4, min_size=24):
    """lm68: (68,2) pixel coords in the 256x256 frame -> list of (x0,y0,x1,y1) square boxes."""
    boxes = []
    for name in REGION_NAMES:
        p = lm68[REGIONS[name]]
        c = (p.min(0) + p.max(0)) / 2
        s = max((p.max(0) - p.min(0)).max() * expand, min_size)
        boxes.append((c[0] - s / 2, c[1] - s / 2, c[0] + s / 2, c[1] + s / 2))
    return boxes


def centroids(lm68):
    return np.stack([lm68[REGIONS[n]].mean(0) for n in REGION_NAMES])          # (9,2)


def inter_ocular(lm68):
    return float(np.linalg.norm(lm68[36:42].mean(0) - lm68[42:48].mean(0)))


def edge_features(lm68):
    """(9,9,3) distance/IOD, cos, sin of the direction i->j. Normalised, translation/scale invariant."""
    c = centroids(lm68)
    iod = max(inter_ocular(lm68), 1e-6)
    d = c[None, :, :] - c[:, None, :]
    dist = np.linalg.norm(d, axis=-1) / iod
    ang = np.arctan2(d[..., 1], d[..., 0])
    return np.stack([dist, np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)


def node_coords(lm68):
    """(9,2) centroids, centred on the eye midpoint and scaled by IOD."""
    c = centroids(lm68)
    mid = (lm68[36:42].mean(0) + lm68[42:48].mean(0)) / 2
    return ((c - mid) / max(inter_ocular(lm68), 1e-6)).astype(np.float32)
