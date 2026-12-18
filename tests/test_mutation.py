"""Uji mutasi: suntikkan kebocoran sengaja ke SALINAN sementara kode, lalu pastikan
tes anti-leakage yang relevan GAGAL. Jika ada mutasi yang lolos, tes ini gagal
(perbaiki tes, bukan protokol).
"""
import os, shutil, subprocess, sys, tempfile
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "stunting")
TESTS = os.path.join(ROOT, "tests")
PY = sys.executable

# (id, file, old, new, tes yang HARUS gagal)
MUTATIONS = [
    ("a_future_values_in_features", "features.py",
     '(long["year"] <= T)]', '(long["year"] <= 3000)]',
     "test_01_future_perturbation_changes_nothing"),
    ("b_scaler_fit_on_all_data", "features.py",
     "    m, s = fit_scaler(train_values)\n"
     "    return apply_scaler(train_values, m, s), apply_scaler(other_values, m, s)",
     "    m, s = fit_scaler(list(train_values) + list(other_values))\n"
     "    return apply_scaler(train_values, m, s), apply_scaler(other_values, m, s)",
     "test_05_fold_statistics_train_only"),
    ("c_h_in_feature_matrix", "features.py",
     '"last_year": last_year, "region": region,',
     '"last_year": last_year, "region": region, "h": 0.0,',
     "test_03_feature_column_whitelist"),
    ("d_t_inner_from_values", "splits.py",
     "    targets = sorted(t for _, _, t in ml_training_transitions(long, T))\n",
     "    targets = sorted(t for _, _, t in ml_training_transitions(long, T))\n"
     '    if long["value"].sum() > 10000:\n        return T - 1\n    return T - 2\n',
     "test_06_t_inner_from_year_columns_only"),
]


def _run_one(mutation):
    mid, fname, old, new, target = mutation
    tmp = tempfile.mkdtemp(prefix="mut_")
    try:
        shutil.copytree(PKG, os.path.join(tmp, "stunting"))
        os.makedirs(os.path.join(tmp, "tests"))
        for f in ("conftest.py", "test_anti_leakage.py"):
            shutil.copy(os.path.join(TESTS, f), os.path.join(tmp, "tests", f))
        p = os.path.join(tmp, "stunting", fname)
        src = open(p, encoding="utf-8").read()
        assert old in src, f"pola mutasi '{mid}' tidak ditemukan di {fname}"
        open(p, "w", encoding="utf-8").write(src.replace(old, new, 1))
        r = subprocess.run([PY, "-m", "pytest",
                            os.path.join(tmp, "tests", "test_anti_leakage.py") + "::" + target, "-q"],
                           cwd=tmp, capture_output=True, text=True)
        return r.returncode, r.stdout
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_mutations_are_all_caught():
    """Setiap mutasi harus membuat tes yang relevan GAGAL."""
    mapping = {}
    for m in MUTATIONS:
        rc, out = _run_one(m)
        mapping[m[0]] = {"target_test": m[4], "caught": rc != 0}
        assert rc != 0, f"mutasi {m[0]} LOLOS — tes {m[4]} tetap lulus:\n{out[-800:]}"
    # semua mutasi terdeteksi
    assert all(v["caught"] for v in mapping.values())
