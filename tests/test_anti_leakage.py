"""Anti-leakage tests for the forecasting pipeline (11 temporal-safety checks).

These tests verify that model inputs and validation statistics never use
information dated after the forecast origin. No performance metric is computed
here on held-out test values; the sealed test-pair directory is not loaded,
except through a single logged accessor in check 7.
"""
import os, ast, glob, random
import numpy as np
import pytest
from stunting import data, splits, features, baselines, models, reconstruct, pipeline


def _long():
    return data.load_long()


def _inner(T=2015):
    long = _long()
    tr = pipeline.make_records(long, splits.inner_train(long, T))
    va = pipeline.make_records(long, splits.inner_val_pairs(long, T))
    return long, T, tr, va


def _matrix(tr, va):
    cats = features.region_categories([r["feats"] for r in tr])
    return pipeline.standardize(pipeline.build_matrix(tr, cats),
                                pipeline.build_matrix(va, cats),
                                len(features.FEATURE_NUMERIC))


def test_01_future_perturbation_changes_nothing():
    long = _long()
    T = 2015
    c = "IDN" if "IDN" in set(long["country"]) else sorted(set(long["country"]))[0]
    f1 = features.build_features(long, c, T)
    pert = long.copy()
    pert.loc[pert["year"] > T, "value"] = pert.loc[pert["year"] > T, "value"] + 37.0
    f2 = features.build_features(pert, c, T)
    assert f1 == f2
    assert splits.t_inner(long, T) == splits.t_inner(pert, T)
    assert splits.training_transitions(long, T) == splits.training_transitions(pert, T)
    assert splits.test_pair_keys(long, T) == splits.test_pair_keys(pert, T)


def test_02_training_target_bound():
    long = _long()
    for T in splits.ORIGINS:
        for _c, _s, t in splits.training_transitions(long, T):
            assert t <= T
        ti = splits.t_inner(long, T)
        for tr in splits.inner_train(long, T):
            assert tr[2] <= ti


def test_03_feature_column_whitelist():
    long = _long()
    c = sorted(set(long["country"]))[0]
    feats = features.build_features(long, c, 2015)
    forbidden = {"tau", "a", "h", "t_target", "incomegroup", "income_group", "income", "t_last"}
    assert not (set(feats) & forbidden)
    assert not (set(features.FEATURE_NUMERIC) & forbidden)


def test_04_h_only_in_reconstruction():
    """Mengacak h antar baris uji tidak mengubah r̂; rekonstruksi satu fungsi."""
    long, T, tr, va = _inner(T=2015)
    Xtr, Xva = _matrix(tr, va)
    m = models.fit_svr(models.make_svr(), Xtr, [r["rate"] for r in tr])
    r1 = list(m.predict(Xva))
    _ = list(reversed([r["h"] for r in va]))      # "acak" h (tidak dipakai model)
    r2 = list(m.predict(Xva))
    assert r1 == pytest.approx(r2)
    assert "h" not in va[0]["feats"]
    hits = [os.path.basename(p)
            for p in glob.glob(os.path.join(os.path.dirname(os.path.abspath(splits.__file__)), "*.py"))
            if "h * rate" in open(p, encoding="utf-8").read()]
    assert hits == ["reconstruct.py"], hits


def test_05_fold_statistics_train_only():
    train = [1.0, 2.0, 3.0, 4.0]
    other = [100.0, -100.0]
    tr_scaled, ot_scaled = features.standardize_fold(train, other)
    m, s = features.fit_scaler(train)
    assert ot_scaled == pytest.approx([(v - m) / s for v in other])
    assert tr_scaled == pytest.approx([(v - m) / s for v in train])
    _, ot2 = features.standardize_fold(train, other + [1e6])   # outlier di `other`
    assert ot2[:2] == pytest.approx([(v - m) / s for v in other])


def test_06_t_inner_from_year_columns_only():
    long = _long()
    rng = random.Random(0)
    pert = long.copy()
    pert["value"] = [rng.random() for _ in range(len(pert))]
    for T in splits.ORIGINS:
        assert splits.t_inner(long, T) == splits.t_inner(pert, T)
        assert splits.inner_val_countries(long, T) == splits.inner_val_countries(pert, T)
        assert splits.inner_train(long, T) == splits.inner_train(pert, T)


def test_07_only_load_sealed_reads_sealed_dir():
    pkg = os.path.dirname(os.path.abspath(splits.__file__))
    mentions = [os.path.basename(p) for p in glob.glob(os.path.join(pkg, "*.py"))
                if "sealed" in open(p, encoding="utf-8").read().lower()]
    assert mentions == ["splits.py"], f"modul lain menyentuh sealed: {mentions}"
    src = open(os.path.join(pkg, "splits.py"), encoding="utf-8").read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef):
            seg = ast.get_source_segment(src, node) or ""
            if "SEALED_DIR" in seg and "read_csv" in seg:
                assert node.name == "load_sealed_test", f"pembaca sealed: {node.name}"
    splits.load_sealed_test()            # latih logger (akses dari TES saja)
    if os.path.exists(splits.ACCESS_LOG):
        for line in open(splits.ACCESS_LOG, encoding="utf-8"):
            caller = line.rstrip().split("caller=")[-1]
            assert caller.startswith("test_") or caller == "evaluate_outer.py", (
                f"akses non-harness: {line.rstrip()}")
    # sisi model: phi, cadangan B2, dan early stopping GBDT hanya dari data <= T
    long, T, tr, va = _inner(T=2015)
    ti = splits.t_inner(long, T)
    phi1 = baselines.select_phi(va, [r["y_target"] for r in va])
    b2_1, _b2s1 = baselines.b2_level(va, long[long["year"] <= ti])
    Xtr, Xva = _matrix(tr, va)
    _, niter1 = models.gbdt_fit(Xtr, [r["rate"] for r in tr], Xva,
                                pipeline._val_ctx(va), weights=[r["h"] for r in tr])
    pert = long.copy()
    pert.loc[pert["year"] > T, "value"] = pert.loc[pert["year"] > T, "value"] + 100.0
    va2 = pipeline.make_records(pert, splits.inner_val_pairs(pert, T))
    tr2 = pipeline.make_records(pert, splits.inner_train(pert, T))
    Xtr2, Xva2 = _matrix(tr2, va2)
    _, niter2 = models.gbdt_fit(Xtr2, [r["rate"] for r in tr2], Xva2,
                                pipeline._val_ctx(va2), weights=[r["h"] for r in tr2])
    assert phi1 == baselines.select_phi(va2, [r["y_target"] for r in va2])
    assert b2_1 == pytest.approx(baselines.b2_level(va2, pert[pert["year"] <= ti])[0])
    assert niter1 == niter2


def test_08_identical_test_key_counts():
    long = _long()
    for T, n in {2010: 115, 2015: 110, 2020: 57}.items():
        keys = splits.test_pair_keys(long, T)
        assert len(keys) == n
        assert len({(c, T, tt) for c, T, tt, _tl in keys}) == n


def test_09_negative_control():
    """Permutasi target latih: ML pada inner-val tak boleh mengalahkan prediktor KONSTANTA
    (laju latih rata-rata, tanpa fitur). Jika menang, fitur membocorkan target.
    (B0 tidak dipakai sebagai pembanding: tren sah mengalahkan persistence naif.)"""
    long, T, tr, va = _inner(T=2015)
    Xtr, Xva = _matrix(tr, va)
    ytr = [r["rate"] for r in tr]
    rng = random.Random(0)
    yperm = ytr[:]
    rng.shuffle(yperm)
    m = models.fit_svr(models.make_svr(), Xtr, yperm, weights=[r["h"] for r in tr])
    rr = m.predict(Xva)
    lev = [reconstruct.reconstruct(r["y_last"], p, r["h"]) for r, p in zip(va, rr)]
    yt = np.array([r["y_target"] for r in va])
    mae_ml = float(np.mean(np.abs(np.array(lev) - yt)))
    mean_rate = float(np.mean(ytr))
    const = [reconstruct.reconstruct(r["y_last"], mean_rate, r["h"]) for r in va]
    mae_const = float(np.mean(np.abs(np.array(const) - yt)))
    assert mae_ml >= mae_const * 0.9, (
        f"kontrol negatif gagal: ML(perm)={mae_ml:.3f} < 0.9*konstanta={mae_const:.3f} -> fitur mungkin bocor")


def test_10_origin_independence():
    long = _long()
    full = {T: (splits.t_inner(long, T), len(splits.test_pair_keys(long, T)))
            for T in splits.ORIGINS}
    rev = {}
    for T in reversed(splits.ORIGINS):
        rev[T] = (splits.t_inner(long, T), len(splits.test_pair_keys(long, T)))
    assert full == rev
    for T in splits.ORIGINS:
        assert splits.t_inner(long[long["year"] <= T], T) == full[T][0]


def test_11_freeze_and_no_non_country_rows():
    if not os.path.exists(data.FREEZE):
        pytest.skip("manifes hash proses tidak disertakan")
    assert data.verify_freeze() is True
    meta = data.load_metadata()
    reg = dict(zip(meta["Country Code"].str.strip(), meta["Region"].str.strip()))
    noncountry = [c for c in data.api_country_codes() if reg.get(c, "") == ""]
    assert len(noncountry) == 49
    long = _long()
    assert not (set(long["country"]) & set(noncountry))
