#!/usr/bin/env python3
"""evaluate_outer.py — evaluasi uji luar. Nilai uji HANYA lewat load_sealed_test().

Menjalankan semua model (B0,B1,B1d,B2,SVR default,SVR+random,SVR+TPE,SVR+PSO,GBDT)
per origin; 10 seed untuk model stokastik. Tidak menghitung bootstrap/nilai-p/interpretasi.
Tidak mencetak MAE.

Pakai: python evaluate_outer.py --origins 2010,2015,2020 --outdir results
"""
import argparse, csv, os, sys, time, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stunting import data, splits, features, baselines, models, hpo, reconstruct, pipeline
from sklearn.ensemble import GradientBoostingRegressor

SEEDS = list(range(10))
DET = ["B0", "B1", "B1d", "B2", "SVR_default"]
HPO_MAP = [("SVR_random", hpo.random_search),
           ("SVR_tpe", hpo.bayesian_tpe),
           ("SVR_pso", hpo.pso_search)]


def _y_at(long, c, year):
    return float(long[(long["country"] == c) & (long["year"] == year)]["value"].iloc[0])


def test_records(long, sealed, T):
    """Records uji: y_target HANYA dari sealed; y_last/fitur dari riwayat <= T."""
    recs = []
    for c, tort, t_target, t_last in splits.test_pair_keys(long, T):
        row = sealed[(sealed["country"] == c) & (sealed["t_target"] == t_target)]
        hist = long[(long["country"] == c) & (long["year"] <= T)].sort_values("year")
        recs.append({"country": c, "cutoff": T, "target": t_target, "t_last": t_last,
                     "y_last": _y_at(long, c, t_last), "y_target": float(row["value"].iloc[0]),
                     "h": t_target - t_last, "feats": features.build_features(long, c, T),
                     "hist_years": hist["year"].astype(int).tolist(),
                     "hist_values": hist["value"].astype(float).tolist()})
    return recs


def run(origins, outdir):
    os.makedirs(os.path.join(outdir, "predictions"), exist_ok=True)
    log = ["# run_log (5c evaluasi uji luar)", "", f"waktu mulai: {datetime.datetime.now().isoformat()}",
           "python venv proyek; seed stokastik: 0-9; tanpa bootstrap/nilai-p/interpretasi.", ""]
    import sklearn, scipy, statsmodels, optuna
    log += [f"scikit-learn {sklearn.__version__}; scipy {scipy.__version__}; "
            f"statsmodels {statsmodels.__version__}; optuna {optuna.__version__}", ""]
    all_err, all_curve, all_diag = [], [], []

    for T in origins:
        t0 = time.time()
        long = data.load_long()
        ti = splits.t_inner(long, T)
        sealed = splits.load_sealed_test(origin=T)                       # nilai uji
        itr = pipeline.make_records(long, splits.inner_train(long, T))
        iva = pipeline.make_records(long, splits.inner_val_pairs(long, T))
        cats = features.region_categories([r["feats"] for r in itr])
        ncont = len(features.FEATURE_NUMERIC)
        Xitr, Xiva = pipeline.standardize(pipeline.build_matrix(itr, cats),
                                          pipeline.build_matrix(iva, cats), ncont)
        yitr, witr = [r["rate"] for r in itr], [r["h"] for r in itr]
        ivctx = pipeline._val_ctx(iva)

        otr = pipeline.make_records(long, splits.ml_training_transitions(long, T))
        ote = test_records(long, sealed, T)
        Xotr, Xote = pipeline.standardize(pipeline.build_matrix(otr, cats),
                                          pipeline.build_matrix(ote, cats), ncont)
        yotr, wotr = [r["rate"] for r in otr], [r["h"] for r in otr]

        preds, clipped, ntot = [], 0, 0

        def add(model, seed, levels, clip_flags=None):
            for r, yh in zip(ote, levels):
                preds.append((model, seed, r["country"], yh))

        add("B0", 0, baselines.b0_level(ote))
        add("B1", 0, baselines.b1_level(ote))
        phi = baselines.select_phi(iva, ivctx["y_target"])
        add("B1d", 0, baselines.b1d_level(ote, phi))
        b2lev, b2status = baselines.b2_level(ote, long[long["year"] <= T])
        add("B2", 0, b2lev)

        m = models.fit_svr(models.make_svr(), Xotr, yotr, weights=wotr)
        add("SVR_default", 0, [reconstruct.reconstruct(r["y_last"], p, r["h"])
                               for r, p in zip(ote, m.predict(Xote))])

        for name, fn in HPO_MAP:
            for sd in SEEDS:
                r = fn(Xitr, yitr, witr, Xiva, ivctx, seed=sd)
                p = r["best_params"]
                mm = models.make_svr(C=p["C"], gamma=p["gamma"], epsilon=p["epsilon"])
                models.fit_svr(mm, Xotr, yotr, weights=wotr)
                levs = []
                for rr, rate in zip(ote, mm.predict(Xote)):
                    raw = rr["y_last"] + rr["h"] * rate
                    ntot += 1; clipped += int(raw < 0 or raw > 100)
                    levs.append(min(100.0, max(0.0, raw)))
                add(name, sd, levs, None)
                for i, v in enumerate(r["curve"]):
                    all_curve.append((T, name, sd, i, v))

        _, niter = models.gbdt_fit(Xitr, yitr, Xiva, ivctx, weights=witr)
        for sd in SEEDS:
            gm = GradientBoostingRegressor(loss="absolute_error", n_estimators=niter,
                                           learning_rate=0.05, max_depth=3,
                                           min_samples_leaf=5, random_state=sd)
            gm.fit(Xotr, yotr, sample_weight=wotr)
            levs = []
            for rr, rate in zip(ote, gm.predict(Xote)):
                raw = rr["y_last"] + rr["h"] * rate
                ntot += 1; clipped += int(raw < 0 or raw > 100)
                levs.append(min(100.0, max(0.0, raw)))
            add("GBDT", sd, levs, None)

        preds = sorted(preds, key=lambda x: (x[0], x[1], x[2]))
        tmap = {(r["country"]): r for r in ote}
        # predictions file
        ppath = os.path.join(outdir, "predictions", f"pred_{T}.csv")
        with open(ppath, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["origin", "model", "seed", "country", "t_target", "t_last", "h", "yhat"])
            for model, sd, c, yh in preds:
                r = tmap[c]
                w.writerow([T, model, sd, c, r["target"], r["t_last"], r["h"], f"{yh:.6f}"])
        for model, sd, c, yh in preds:
            r = tmap[c]
            all_err.append((T, model, sd, c, r["target"], r["y_target"], f"{yh:.6f}",
                            f"{yh - r['y_target']:.6f}", f"{abs(yh - r['y_target']):.6f}"))
        all_diag.append((T, len(ote), len(otr), ti, phi, b2status,
                         f"{clipped / ntot:.4f}" if ntot else "0"))
        log.append(f"- origin {T}: n_test={len(ote)} n_train={len(otr)} T_inner={ti} "
                   f"phi={phi} b2_status={b2status} prop_clipped={clipped}/{ntot} "
                   f"wall={time.time() - t0:.1f}s")

    with open(os.path.join(outdir, "errors_long.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["origin", "model", "seed", "country", "t_target", "y_true", "yhat", "err", "abs_err"])
        w.writerows(sorted(all_err))
    with open(os.path.join(outdir, "hpo_curves.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["origin", "method", "seed", "eval_index", "best_so_far"])
        w.writerows(all_curve)
    with open(os.path.join(outdir, "diagnostics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["origin", "n_test", "n_train", "T_inner", "phi", "b2_status", "prop_clipped"])
        w.writerows(all_diag)
    log.append("")
    log.append(f"waktu selesai: {datetime.datetime.now().isoformat()}")
    with open(os.path.join(outdir, "run_log.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print("OK ->", outdir, "origins", origins)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--origins", default="2010,2015,2020")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    run([int(x) for x in a.origins.split(",")], a.outdir)
