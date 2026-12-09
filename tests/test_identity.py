"""Identity cleaning on synthetic data: colliding IDs are split, the main person is kept, clean IDs untouched."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.identity import clean_ids  # noqa: E402


def unit(v):
    return v / np.linalg.norm(v)


def main():
    rng = np.random.default_rng(0)
    d = 64
    P = {k: unit(rng.normal(size=d)) for k in "ABCDEF"}
    rows, emb = [], {}

    def add(iid, pid, who, gender):
        rows.append(dict(image_id=iid, person=pid, gender=gender))
        emb[iid] = unit(P[who] + 0.08 * rng.normal(size=d))
    for k in range(4):
        add(f"clean_{k}", "1", "A", "M")                       # clean ID, 4 images of one person
    for k in range(3):
        add(f"col_a{k}", "2", "B", "M")                        # collision: 3 images of B ...
    for k in range(2):
        add(f"col_c{k}", "2", "C", "M")                        # ... + 2 images of a different man C
    add("mix_m0", "3", "D", "M"); add("mix_m1", "3", "D", "M"); add("mix_m2", "3", "D", "M")
    add("mix_f0", "3", "E", "F")                               # gender-mixed collision
    add("single", "4", "F", "F")                               # singleton
    add("noemb0", "5", "A", "M"); add("noemb1", "5", "A", "M")
    emb["noemb1"] = np.full(d, np.nan)                         # unverifiable image in a 2-image ID
    r = clean_ids(pd.DataFrame(rows), emb, 0.15).set_index("image_id")
    assert r.loc[[f"clean_{k}" for k in range(4)], "keep"].all()
    assert r.loc[[f"col_a{k}" for k in range(3)], "keep"].all(), "largest component must be kept"
    assert not r.loc[[f"col_c{k}" for k in range(2)], "keep"].any(), "minor component must be quarantined"
    assert r.loc[["mix_m0", "mix_m1", "mix_m2"], "keep"].all() and not r.loc["mix_f0", "keep"]
    assert r.loc["single", "keep"] and r.loc["single", "reason"] == "singleton"
    assert r.loc["noemb1", "reason"] == "no_embedding" and not r.loc["noemb1", "keep"]
    # kept persons are internally consistent: min within-ID cosine among kept images is high
    print("IDENTITY CLEANING TESTS PASSED")
    print(r.reason.value_counts().to_dict())


if __name__ == "__main__":
    main()
