"""pipeline.py — orkestrasi inner split (pemeriksaan code_freeze.txt opsional).

Hanya memakai data inner (T_inner) dan latih (<= T_inner); tidak menyentuh nilai uji.
"""
import os, json
import numpy as np
from . import data, splits, features, baselines, models, hpo

CODE_FREEZE = os.path.join(data.BASE, "code_freeze.txt")


def _last_obs(long, c, cutoff):
    g = long[(long["country"] == c) & (long["year"] <= cutoff)].sort_values("year")
    return int(g["year"].iloc[-1]), float(g["value"].iloc[-1])


def make_records(long, pairs):
    """records dari pasangan (negara, cutoff, target): fitur dari <= cutoff; target = laju r."""
    recs = []
    for p in pairs:
        c, cutoff, target = p[0], p[1], p[2]
        t_last, y_last = _last_obs(long, c, cutoff)
        y_target = float(long[(long["country"] == c) & (long["year"] == target)]["value"].iloc[0])
        hist = long[(long["country"] == c) & (long["year"] <= cutoff)].sort_values("year")
        recs.append({
            "country": c, "cutoff": cutoff, "target": target, "t_last": t_last,
            "y_last": y_last, "y_target": y_target, "h": target - t_last,
            "rate": (y_target - y_last) / (target - t_last),
            "feats": features.build_features(long, c, cutoff),
            "hist_years": hist["year"].astype(int).tolist(),
            "hist_values": hist["value"].astype(float).tolist(),
        })
    return recs


def build_matrix(records, categories):
    X = []
    for r in records:
        f = r["feats"]
        num = [f[k] if f[k] is not None else 0.0 for k in features.FEATURE_NUMERIC]
        X.append(num + features.onehot(f["region"], categories))
    return X


def standardize(train_X, other_X, n_cont):
    """Standardisasi HANYA kolom kontinu (indeks < n_cont); kolom Region one-hot TETAP 0/1."""
    tr = np.array(train_X, dtype=float)
    ot = np.array(other_X, dtype=float)
    m = tr[:, :n_cont].mean(0)
    s = tr[:, :n_cont].std(0)
    s[s == 0] = 1.0
    tr[:, :n_cont] = (tr[:, :n_cont] - m) / s
    ot[:, :n_cont] = (ot[:, :n_cont] - m) / s
    return tr.tolist(), ot.tolist()


def _val_ctx(va):
    return {"y_last": [r["y_last"] for r in va],
            "y_target": [r["y_target"] for r in va],
            "h": [r["h"] for r in va]}


def run_origin(T, evaluate_on="inner"):
    """Jalankan alur pada inner split. evaluate_on='outer' memeriksa code_freeze.txt (opsional)."""
    if evaluate_on == "outer" and not os.path.exists(CODE_FREEZE):
        print(f"[peringatan] code_freeze.txt tidak ditemukan ({CODE_FREEZE}); "
              "pemeriksaan hash kode dilewati (opsional pada paket rilis).")
    long = data.load_long()
    ti = splits.t_inner(long, T)
    tr = make_records(long, splits.inner_train(long, T))
    va = make_records(long, splits.inner_val_pairs(long, T))
    cats = features.region_categories([r["feats"] for r in tr])   # kategori dari fold latih
    Xtr, Xva = standardize(build_matrix(tr, cats), build_matrix(va, cats),
                           len(features.FEATURE_NUMERIC))
    ytr = [r["rate"] for r in tr]
    wtr = [r["h"] for r in tr]                             # bobot sampel ∝ h
    vctx = _val_ctx(va)

    results = {}
    for name, fn in (("random", hpo.random_search),
                     ("bayesian_tpe", hpo.bayesian_tpe),
                     ("pso", hpo.pso_search)):
        r = fn(Xtr, ytr, wtr, Xva, vctx)
        results[name] = {"n_evals": r["n_evals"], "seconds": r["seconds"],
                         "curve_len": len(r["curve"])}

    # baselines + GBDT (dihitung; MAE inner TIDAK dilaporkan di chat)
    _ = baselines.b0_level(va)
    _ = baselines.b1_level(va)
    phi = baselines.select_phi(va, vctx["y_target"])
    _ = baselines.b1d_level(va, phi)
    _b2, b2_status = baselines.b2_level(va, long[long["year"] <= ti])
    _, gbdt_iter = models.gbdt_fit(Xtr, ytr, Xva, vctx, weights=wtr)

    out = {"origin": T, "T_inner": ti, "n_train": len(tr), "n_val": len(va),
           "hpo": results, "gbdt_n_iter": gbdt_iter, "phi_selected": phi,
           "b2_status": b2_status}
    os.makedirs(os.path.join(data.BASE, "results"), exist_ok=True)
    with open(os.path.join(data.BASE, "results", f"smoke_origin_{T}.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out
