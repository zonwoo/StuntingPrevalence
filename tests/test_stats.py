"""Tes stats.py — seed tetap, reproduktif, data sintetis dengan efek diketahui."""
import numpy as np
import pandas as pd
from stunting import stats


def _mat(vals, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(vals, 0.3, size=(60, 3)),
                        columns=[2010, 2015, 2020])


def test_bootstrap_reproducible():
    d = pd.DataFrame({"2010": [1.0, -2.0, 0.5, 0.3, 1.1],
                      "2015": [0.2, -0.1, 0.4, -0.3, 0.5],
                      "2020": [0.1, 0.2, -0.1, 0.0, 0.3]}, index=list("abcde"))
    p1 = stats.bootstrap_diff(d, n=200, seed=7)
    p2 = stats.bootstrap_diff(d, n=200, seed=7)
    assert p1[0] == p2[0]
    assert np.allclose(p1[3], p2[3])


def test_signflip_known_effect():
    strong = _mat(-1.0, 0)
    p = stats.signflip_pvalue(strong, n=3000, seed=1)
    assert p < 0.05
    null = _mat(0.0, 5)
    p0 = stats.signflip_pvalue(null, n=3000, seed=1)
    assert p0 > 0.05


def test_bootstrap_ci_covers_known_mean():
    d = _mat(-1.0, 3)
    pt, lo, hi, _ = stats.bootstrap_diff(d, n=600, seed=2)
    assert lo <= pt <= hi
    assert abs(pt - (-1.0)) < 0.5


def test_holm_monotone_and_bounds():
    p = np.array([0.001, 0.02, 0.5, 0.9])
    a = stats.holm(p)
    assert np.all(a >= p - 1e-12)
    assert np.all(a <= 1.0)
    assert a[0] <= 0.05


def test_equivalence_tost():
    # efek sangat kecil -> ekuivalen pada delta 0.25
    small = _mat(0.02, 9)
    pt, lo, hi, _ = stats.bootstrap_diff(small, n=600, seed=4)
    assert abs(lo) < 0.25 and abs(hi) < 0.25
    # efek besar -> tidak ekuivalen
    big = _mat(1.0, 11)
    pt2, lo2, hi2, _ = stats.bootstrap_diff(big, n=600, seed=4)
    assert not (abs(lo2) < 0.25 and abs(hi2) < 0.25)
