"""Identity-consistency cleaning of ID groups (MORPH copies where one filename ID is shared by several people).

Within one raw ID, images are nodes; an edge links two images of the SAME gender whose cosine (second recogniser,
NOT the scoring recogniser) is >= tau. Connected components = candidate identities. Only the LARGEST component is
kept; every other image of that ID is QUARANTINED (dropped everywhere: no training, no genuine pairs, no impostor
pool), never turned into a new person - a split-off image could be the same person and would become a false impostor.
Images without an embedding in a multi-image ID cannot be verified -> quarantined. Single-image IDs are kept.
Known bias: a real same-person image whose cosine to every other image of the ID is < tau (very hard, huge age gap)
is dropped too; this slightly favours recognisers similar to the checker and must be stated in the paper.
"""
import numpy as np
import pandas as pd


def _components(sim, ok_edge):
    n = len(sim)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(n):
        for j in range(i + 1, n):
            if ok_edge[i, j]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def clean_ids(df, emb, tau):
    """df: columns image_id, person (raw ID), gender. emb: dict image_id -> unit vector (NaN if failed).
    Returns DataFrame image_id, person, n_id, comp_size, keep(bool), reason."""
    rows = []
    for pid, g in df.groupby("person", sort=True):
        ids = sorted(g.image_id.astype(str).tolist())
        gen = g.set_index(g.image_id.astype(str)).gender.reindex(ids).values
        n = len(ids)
        if n == 1:
            rows.append((ids[0], pid, 1, 1, True, "singleton"))
            continue
        vec = [emb.get(i) for i in ids]
        has = np.array([v is not None and np.isfinite(v).all() for v in vec])
        idx = np.flatnonzero(has)
        if len(idx) == 0:
            rows += [(i, pid, n, 0, False, "no_embedding") for i in ids]
            continue
        V = np.stack([vec[k] for k in idx]).astype(np.float64)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        S = V @ V.T
        gg = np.array([gen[k] for k in idx], dtype=object)
        same_g = np.array([[(pd.isna(a) or pd.isna(b) or a == b) for b in gg] for a in gg])
        comp = _components(S, (S >= tau) & same_g)
        labels, counts = np.unique(comp, return_counts=True)
        # largest component; ties -> the one containing the alphabetically first image (deterministic)
        best = max(labels, key=lambda c: (counts[list(labels).index(c)], -min(idx[comp == c])))
        size = dict(zip(labels, counts))
        keep_set = {idx[k] for k in range(len(idx)) if comp[k] == best}
        for k in range(n):
            if k in keep_set:
                rows.append((ids[k], pid, n, int(size[best]), True, "main_component"))
            elif not has[k]:
                rows.append((ids[k], pid, n, 0, False, "no_embedding"))
            else:
                rows.append((ids[k], pid, n, int(size[comp[list(idx).index(k)]]), False, "minor_component"))
    return pd.DataFrame(rows, columns=["image_id", "person", "n_id", "comp_size", "keep", "reason"])
