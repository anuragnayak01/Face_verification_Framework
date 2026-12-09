"""common/sam_align: the warp must map landmarks onto the template; edit-version key must differ from v1."""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.sam_align import template, align_matrix, align_face  # noqa: E402
from common.editors import edit_key, VERSIONS  # noqa: E402


def main():
    T = template(0.9, 12)
    ang = np.deg2rad(17); s = 0.55
    R = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    kps = (T - 128) @ R.T + np.array([100.0, 90.0]) + np.random.default_rng(0).normal(0, 0.01, T.shape)   # rotated, shrunk, shifted face
    M = align_matrix(kps, 0.9, 12)
    mapped = kps @ M[:, :2].T + M[:, 2]
    err = np.abs(mapped - T).max()
    print("max landmark error after alignment (px):", round(float(err), 4))
    assert err < 0.1
    img = Image.fromarray((np.random.default_rng(1).random((180, 180, 3)) * 255).astype("uint8"))
    out = align_face(img, kps, 0.9, 12)
    assert out.size == (256, 256)
    align_matrix(np.zeros((5, 2)), 0.9, 12)   # degenerate landmarks must not crash
    assert VERSIONS["sam"] != "sam_ffhq_aging.v1"
    k_new = edit_key("sam", "img1", 30)
    from common.cache import make_key
    assert k_new != make_key("img1", 30, "sam_ffhq_aging.v1"), "v2 key must not collide with cached v1 edits"
    print("SAM ALIGN TEST PASSED")


if __name__ == "__main__":
    main()
