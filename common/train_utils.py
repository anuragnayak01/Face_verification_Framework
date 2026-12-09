"""Shared training utilities for the learned views (AFN-style, graph). Needs torch (GPU or CPU)."""
import math
from common.tableio import write_table
import os

import numpy as np
import pandas as pd


def set_seed(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def torch_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ArcMarginHead:
    """ArcFace additive-angular-margin softmax head (factory returns an nn.Module)."""

    def __new__(cls, in_dim, n_classes, s=30.0, m=0.30):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class _H(nn.Module):
            def __init__(self):
                super().__init__()
                self.W = nn.Parameter(torch.randn(n_classes, in_dim) * 0.01)
                self.s, self.m = s, m

            def forward(self, x, y):
                cos = F.linear(F.normalize(x), F.normalize(self.W)).clamp(-1 + 1e-6, 1 - 1e-6)
                th = torch.acos(cos)
                # standard ArcFace guard: cos(th+m) is non-monotonic once th+m > pi
                target = torch.where(th + self.m < 3.14159265, torch.cos(th + self.m), cos - self.m * math.sin(self.m))
                oh = F.one_hot(y, cos.shape[1]).bool()
                logits = torch.where(oh, target, cos) * self.s
                return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()
        return _H()


def pk_batches(person_to_idx, ages, P, K, n_batches, rng):
    """P persons x K images; each person's youngest and oldest images are always included
    so large-gap positives are seen in every batch (hard genuines, notes/08)."""
    persons = list(person_to_idx)
    for _ in range(n_batches):
        chosen = rng.choice(len(persons), size=min(P, len(persons)), replace=False)
        batch = []
        for pi in chosen:
            idx = np.array(person_to_idx[persons[pi]])
            a = ages[idx]
            fixed = [idx[a.argmin()], idx[a.argmax()]]
            rest = [i for i in idx if i not in fixed]
            extra = list(rng.choice(rest, size=min(max(K - 2, 0), len(rest)), replace=False)) if rest else []
            sel = list(dict.fromkeys(fixed + extra))
            batch.extend(sel)
        yield np.array(batch)


def distance_correlation_sq(x, y):
    """Squared sample distance correlation (batch). Differentiable; 0 iff independent (in population)."""
    import torch

    def centered(a):
        d = ((a.unsqueeze(1) - a.unsqueeze(0)) ** 2).sum(-1).add(1e-9).sqrt()   # cdist has NaN grads at 0
        return d - d.mean(0, keepdim=True) - d.mean(1, keepdim=True) + d.mean()
    A, B = centered(x), centered(y)
    dcov = (A * B).mean()
    va, vb = (A * A).mean(), (B * B).mean()
    return dcov / torch.sqrt(va * vb + 1e-12)


def cross_cov_penalty(x, y):
    """Squared Frobenius norm of the cross-covariance of two batches (linear decorrelation)."""
    import torch
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    c = x.T @ y / max(x.shape[0] - 1, 1)
    return (c ** 2).sum()


def write_scores(path, df):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_table(df, path)


def split_persons(wd):
    import json
    return json.load(open(os.path.join(wd, "splits.json")))


def holdout_persons(persons, frac, seed):
    rng = np.random.default_rng(seed)
    p = np.array(sorted(persons))
    rng.shuffle(p)
    k = max(1, int(len(p) * frac))
    return set(p[:k]), set(p[k:])


def make_val_pairs_matched(persons, ages, genders, va_persons, rng, n=4000, min_gap=3, valid=None, neg_per_pos=5):
    """VALIDATION pairs for early stopping on held-out persons: genuine pairs (>= min_gap years apart) and impostors that are
    SAME-GENDER with the SAME age gap (+-0, same rule as the evaluation pairs). Random impostors are far too easy: after
    identity cleaning the validation AUC saturates at 1.0000 and early stopping cannot select anything.
    Returns index arrays (a, b, y)."""
    from collections import defaultdict
    persons = np.asarray(persons)
    idx = [i for i, p in enumerate(persons) if p in va_persons and (valid is None or valid[i])]
    by_p = defaultdict(list)
    for i in idx:
        by_p[persons[i]].append(i)
    pos = [(v[i], v[j]) for v in by_p.values() for i in range(len(v)) for j in range(i + 1, len(v))
           if abs(ages[v[i]] - ages[v[j]]) >= min_gap]
    if not pos:
        raise RuntimeError("no validation genuine pairs; enlarge hold-out")
    pos = [pos[k] for k in rng.permutation(len(pos))[:n]]
    pool = defaultdict(list)
    for i in idx:
        pool[(str(genders[i]), int(round(ages[i])))].append(i)
    neg = []
    for (i, j) in pos:
        g = abs(ages[i] - ages[j])
        for _ in range(neg_per_pos):                       # several impostors per genuine pair -> steadier, tail-aware metrics
            for _try in range(60):
                a = idx[int(rng.integers(len(idx)))]
                c = pool.get((str(genders[a]), int(round(ages[a] + rng.choice([-1, 1]) * g))))
                if not c:
                    continue
                b = c[int(rng.integers(len(c)))]
                if persons[b] != persons[a]:
                    neg.append((a, b))
                    break
    a_ = np.array([q[0] for q in pos + neg]); b_ = np.array([q[1] for q in pos + neg])
    return a_, b_, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
