"""Plain-assert tests (no pytest needed):  python tests/test_core.py"""
import os
import sys
import time
import tempfile
import importlib.util
import multiprocessing as mp

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.ages import gap_category, sam_n_steps, validate_ages  # noqa: E402
from common import metrics as M  # noqa: E402
from common import queue as q  # noqa: E402
from common.cache import make_key  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_ages():
    assert gap_category(5) == "small" and gap_category(6) == "medium" and gap_category(15) == "medium" and gap_category(16) == "large"
    assert sam_n_steps(10) == 1 and sam_n_steps(11) == 3 and sam_n_steps(30) == 6
    for bad in ([0, 30, 30, 0], [1, np.nan], [-3, 5, 7]):
        try:
            validate_ages(bad, "x")
            raise AssertionError(f"should reject {bad}")
        except ValueError:
            pass
    validate_ages([20, 33, 41, 60], "ok")


def test_metrics():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    r = M.rates(y, pred)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (3, 1, 1, 3)
    assert r["far"] == 0.25 and r["frr"] == 0.25 and r["fdr"] == 0.25
    # FDR != FAR when class sizes differ
    r2 = M.rates(np.array([1] * 10 + [0] * 2), np.array([1] * 10 + [1, 0]))
    assert abs(r2["far"] - 0.5) < 1e-9 and abs(r2["fdr"] - 1 / 11) < 1e-9
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(1, 1, 5000), rng.normal(-1, 1, 5000)]
    yy = np.r_[np.ones(5000), np.zeros(5000)]
    assert abs(M.auc(yy, s) - 0.9214) < 0.01          # d'=2 -> AUC ~ 0.921
    e, _ = M.eer(yy, s)
    assert abs(e - 0.1587) < 0.015
    lo, hi = M.clopper_pearson(0, 100)
    assert lo == 0 and 0.03 < hi < 0.04
    t_acc, t_rej = M.np_thresholds(yy, s, 0.01, 0.05)
    d = M.three_class(s, t_acc, t_rej)
    rep = M.three_class_report(yy, d)
    assert rep["far"] <= 0.02 and rep["frr"] <= 0.06, rep   # in-sample here, so targets hold approximately
    assert 0 < rep["review_rate"] < 1
    rc = M.risk_coverage(yy, s)
    assert rc[-1]["review"] > rc[0]["review"] and rc[-1]["acc"] >= rc[0]["acc"]
    # collapse when bands cross
    dd = M.three_class(np.array([0.1, 0.9]), 0.4, 0.6)
    assert list(dd) == [-1, 1]


def test_bootstrap_clusters():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"cluster": rng.integers(0, 40, 400), "y": rng.integers(0, 2, 400)})
    df["s"] = df["y"] + rng.normal(0, 1, 400)
    p, lo, hi = M.cluster_bootstrap(df, "cluster", lambda d: M.auc(d["y"], d["s"]), n_boot=200)
    assert lo < p < hi


def _claimer(args):
    qdir, wid, n = args
    got = []
    for cid in q.iter_claims(qdir, n, wid, stale_s=3600):
        got.append(cid)
        q.mark_done(qdir, cid)
    return got


def test_queue_concurrency_and_stale():
    with tempfile.TemporaryDirectory() as d:
        n = 60
        with mp.Pool(8) as pool:
            res = pool.map(_claimer, [(d, w, n) for w in range(8)])
        allc = sorted(c for r in res for c in r)
        assert allc == list(range(n)), "every chunk claimed exactly once"
        assert q.n_done(d, n) == n
    with tempfile.TemporaryDirectory() as d:        # stale claim is re-claimed, fresh one is not
        assert q.try_claim(d, 0, 1, 3600)
        assert not q.try_claim(d, 0, 2, 3600)
        old = time.time() - 7200
        os.utime(os.path.join(d, "0.claim"), (old, old))
        assert q.try_claim(d, 0, 2, 3600)


def test_poisoned_chunk_not_retried_forever():
    with tempfile.TemporaryDirectory() as d:
        for k in range(q.MAX_FAILURES):
            assert q.try_claim(d, 5, 0, 3600)
            os.rename(os.path.join(d, "5.claim"), os.path.join(d, f"5.failed.0.{k}"))
        assert not q.try_claim(d, 5, 1, 3600)
        assert q.poisoned_chunks(d, 10) == [5]


def test_cache_key():
    assert make_key("a", 30, "v1") == make_key("a", 30, "v1")
    assert make_key("a", 30, "v1") != make_key("a", 31, "v1")
    assert make_key("a", 30, "v1") != make_key("a", 30, "v2")


def test_pairs_logic():
    m = load_script("01_audit_and_pairs")
    cfg = {"ages": {"min_gap": 3, "small_max": 5, "medium_max": 15}, "splits": {"a": .5, "b": .5}}
    rng = np.random.default_rng(0)
    rows = []
    for p in range(200):
        gender = "M" if p % 2 else "F"
        for k in range(int(rng.integers(2, 6))):
            rows.append(dict(dataset="morph", image_id=f"{p}_{k}.jpg", path="x", person=str(p), gender=gender,
                             age=float(rng.integers(16, 60))))
    df = pd.DataFrame(rows)
    spl = m.person_split(df.person.unique(), {"a": .6, "b": .4}, 42)
    assert not (set(spl["a"]) & set(spl["b"])) and len(spl["a"]) + len(spl["b"]) == 200
    gen = m.genuine_pairs(df, cfg, rng, cap_per_cat=10)
    assert (gen.gap >= 3).all() and (gen.person1 == gen.person2).all()
    assert gen.groupby(["person1", gen["gap"].map(lambda g: gap_category(g, 5, 15))]).size().max() <= 10
    imp, fails = m.matched_impostors(df, gen, cfg, rng, 1.0)
    assert (imp.person1 != imp.person2).all()
    gi = df.set_index("image_id")["gender"]
    assert (imp.img1.map(gi) == imp.img2.map(gi)).all(), "same-gender impostors"
    # no gap shortcut: mean gap per category close between classes
    allp = m.finalize(pd.concat([gen, imp]), cfg, "t")
    mg = allp.groupby("label")["gap"].mean()
    assert abs(mg[0] - mg[1]) < 2.0, mg.to_dict()
    # label must carry no gap information: AUC of gap alone ~ 0.5
    a = M.auc(allp["label"].values, allp["gap"].values)
    assert 0.44 < a < 0.56, a


def test_auc_ties():
    from common import metrics as M
    rng = np.random.default_rng(0)
    g = rng.integers(3, 20, 4000)
    y = np.r_[np.ones(4000), np.zeros(4000)].astype(int)
    assert abs(M.auc(y, np.r_[g, rng.permutation(g)]) - 0.5) < 0.02, "identical discrete distributions must give AUC 0.5"
    assert abs(M.auc(np.r_[np.ones(5), np.zeros(5)].astype(int), np.ones(10)) - 0.5) < 1e-9
    assert M.auc(np.r_[np.ones(5), np.zeros(5)].astype(int), np.r_[np.arange(5) + 10, np.arange(5)]) == 1.0


def test_dprime_does_not_saturate():
    from common import metrics as M
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(500), np.zeros(500)].astype(int)
    weak = np.r_[rng.normal(3, 1, 500), rng.normal(0, 1, 500)]
    strong = np.r_[rng.normal(8, 1, 500), rng.normal(0, 1, 500)]
    assert M.auc(y, weak) > 0.98 and M.auc(y, strong) == 1.0              # AUC cannot tell these apart ...
    assert M.dprime(y, strong) > M.dprime(y, weak) + 3                    # ... d' can


def test_val_pairs_matched():
    from common.train_utils import make_val_pairs_matched
    rng = np.random.default_rng(1)
    persons, ages, gender = [], [], []
    for p in range(300):
        g = "M" if p % 3 else "F"
        a0 = int(rng.integers(18, 50))
        for k in range(3):
            persons.append(f"p{p}"); ages.append(float(a0 + 4 * k)); gender.append(g)
    persons, ages, gender = np.array(persons), np.array(ages), np.array(gender)
    a, b, y = make_val_pairs_matched(persons, ages, gender, set(persons), rng, n=500)
    imp, gen = y == 0, y == 1
    assert (persons[a[imp]] != persons[b[imp]]).all() and (persons[a[gen]] == persons[b[gen]]).all()
    assert (gender[a[imp]] == gender[b[imp]]).all(), "impostors must be same gender"
    gp = np.abs(ages[a] - ages[b])
    assert abs(gp[gen].mean() - gp[imp].mean()) < 0.5, "impostor gaps must match genuine gaps"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)")
    print("ALL TESTS PASSED")
