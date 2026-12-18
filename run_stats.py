#!/usr/bin/env python3
"""run_stats.py — statistik inferensial (bootstrap, permutasi, Holm, ekuivalensi).
Pakai: python run_stats.py
Keluaran: results/stats/ (CSV, Markdown, PNG).
"""
import os, sys, csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stunting import data, splits, stats

BASE = os.environ.get("STUNTING_BASE", os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "results", "stats")
os.makedirs(OUT, exist_ok=True)
NB, NP = 2000, 10000


def write_df(name, df):
    df.to_csv(os.path.join(OUT, name), index=False)


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def main():
    err = stats.load_errors(os.path.join(BASE, "results", "errors_long.csv"))
    long = data.load_long()
    hmap = {}
    for _T in stats.ORIGINS:
        for c, _t, t_target, t_last in splits.test_pair_keys(long, _T):
            hmap[(_T, c)] = t_target - t_last
    err["h"] = [hmap.get((o, c), np.nan) for o, c in zip(err["origin"], err["country"])]
    # IncomeGroup (klasifikasi terkini; hanya deskriptif/H6)
    meta = data.load_metadata()
    ig = dict(zip(meta["Country Code"].str.strip(), meta["IncomeGroup"].str.strip()))
    long_ig = long.copy()
    long_ig["incomegroup"] = long_ig["country"].map(ig)

    mats = {m: stats.err_matrix(err, m) for m in stats.MODELS}
    md = ["# Statistik inferensial (ringkasan angka)\n"]

    # ---- MAE per origin (A) + (B), dengan CI bootstrap (B) ----
    rows = []
    for m in stats.MODELS:
        mat = mats[m]
        pb = _boot_mae(mat, NB, seed=42)
        for o in stats.ORIGINS:
            rows.append({"model": m, "agg": f"A_{o}", "MAE": round(stats.mae_A(mat, o), 4),
                         "lo95": "", "hi95": ""})
        rows.append({"model": m, "agg": "B", "MAE": round(stats.mae_B(mat), 4),
                     "lo95": round(pb[1], 4), "hi95": round(pb[2], 4)})
    mae_tab = pd.DataFrame(rows)
    write_df("mae_table.csv", mae_tab)

    # ---- sebaran antar-seed (model stokastik) ----
    srows = []
    for m in ["SVR_random", "SVR_tpe", "SVR_pso", "GBDT"]:
        for o in stats.ORIGINS:
            sd, mn, n = stats.seed_spread(err, m, o)
            srows.append({"model": m, "origin": o, "mae_mean_aseed": round(mn, 4),
                          "mae_sd_aseed": round(sd, 4), "n_seed": n})
    seed_tab = pd.DataFrame(srows)
    write_df("seed_spread.csv", seed_tab)

    # ---- H1: rasio MAE_B(B2)/MAE_B(B0) ----
    r, lo, hi, _ = stats.bootstrap_ratio(mats["B2"], mats["B0"], NB, seed=1)
    h1 = pd.DataFrame([{"agg": "B", "ratio_B2_over_B0": round(r, 4), "lo95": round(lo, 4),
                        "hi95": round(hi, 4), "supported": bool(hi < 1)}])
    write_df("h1.csv", h1)

    # ---- H5: ekuivalensi TOST (delta=0.25) SVR_PSO vs random, vs tpe ----
    h5rows = []
    for other in ["SVR_random", "SVR_tpe"]:
        d = stats.diff_matrix(mats["SVR_pso"], mats[other])
        pt, lo, hi, _ = stats.bootstrap_diff(d, NB, seed=2)
        equiv = (abs(lo) < stats.DELTA) and (abs(hi) < stats.DELTA)
        incon = (lo < -stats.DELTA and hi > stats.DELTA) or (abs(pt) < stats.DELTA and not equiv)
        h5rows.append({"comparison": f"SVR_pso - {other}", "delta_MAE_B": round(pt, 4),
                       "lo95": round(lo, 4), "hi95": round(hi, 4),
                       "equivalent": bool(equiv)})
    write_df("h5.csv", pd.DataFrame(h5rows))

    # ---- H4: 20 uji (5 kandidat x 4 pembanding) + Holm ----
    h4rows = []
    for cand in stats.CANDIDATES:
        for comp in stats.COMPARATORS:
            d = stats.diff_matrix(mats[cand], mats[comp])
            pt, lo, hi, _ = stats.bootstrap_diff(d, NB, seed=3)
            pv = stats.signflip_pvalue(d, NP, seed=3)
            h4rows.append({"candidate": cand, "comparator": comp, "dMAE_B": round(pt, 4),
                           "lo95": round(lo, 4), "hi95": round(hi, 4), "p_raw": round(pv, 5)})
    h4 = pd.DataFrame(h4rows)
    h4["p_holm"] = np.round(stats.holm(h4["p_raw"].values), 5)
    write_df("h4_holm.csv", h4)
    # keputusan per kandidat: 4 uji Holm<0.05 & selisih negatif
    dec = []
    for cand in stats.CANDIDATES:
        sub = h4[h4["candidate"] == cand]
        ok = bool((sub["p_holm"] < 0.05).all() and (sub["dMAE_B"] < 0).all())
        dec.append({"candidate": cand, "supported_H4": ok,
                    "max_p_holm": round(float(sub["p_holm"].max()), 5),
                    "dMAE_B_vs_B0": round(float(sub[sub.comparator == "B0"]["dMAE_B"].iloc[0]), 4)})
    write_df("h4_decisions.csv", pd.DataFrame(dec))

    # ---- H2: keunggulan B2 atas B0 per strata h (gabungan/B) ----
    mask_le2 = lambda df: df["h"] <= 2
    mask_ge5 = lambda df: df["h"] >= 5
    d2 = stats.diff_matrix(mats["B2"], mats["B0"])  # negara x origin
    # strata pakai h per (origin,country)
    def strata_diff(maskfn):
        dA = err[err["model"] == "B0"].groupby(["origin", "country"])["abs_err"].mean().rename("b0")
        dB = err[err["model"] == "B2"].groupby(["origin", "country"])["abs_err"].mean().rename("b2")
        hh = err.groupby(["origin", "country"])["h"].first()
        df = pd.concat([dA, dB, hh], axis=1).reset_index()
        df = df[maskfn(df)].copy(); df["d"] = df["b2"] - df["b0"]
        return df
    l2 = strata_diff(mask_le2); g5 = strata_diff(mask_ge5)
    def cboot(df, seed=4):
        per = df.groupby("country")["d"].mean().values
        rng = np.random.default_rng(seed)
        dist = np.array([np.mean(per[rng.integers(0, len(per), len(per))]) for _ in range(NB)])
        return float(np.mean(per)), float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5)), len(per)
    h2rows = []
    for lab, df in (("h<=2", l2), ("h>=5", g5)):
        pt, lo, hi, nu = cboot(df)
        h2rows.append({"stratum": lab, "dMAE_B2-B0": round(pt, 4), "lo95": round(lo, 4),
                       "hi95": round(hi, 4), "n_pairs": int(len(df)), "n_countries": nu})
    write_df("h2.csv", pd.DataFrame(h2rows))
    rdiff, rlo, rhi, rA, rB = stats.stratum_ratio_boot(l2, g5, NB, seed=6)
    write_df("h2_ratio.csv", pd.DataFrame([{"stat": "ratio_h>=5 - ratio_h<=2", "diff": round(rdiff, 4),
                                            "lo95": round(rlo, 4), "hi95": round(rhi, 4),
                                            "ratio_h<=2": round(rA, 4), "ratio_h>=5": round(rB, 4),
                                            "supported": bool(rhi < 0)}]))

    # ---- H3: subset 2-3 obs pra-origin; pooled; B2 vs B1d ----
    oy = splits.obs_years(long)
    def npre(row):
        ys = [y for y in oy.get(row["country"], []) if y <= row["origin"]]
        return len(ys)
    pairs = err[["origin", "country"]].drop_duplicates().copy()
    pairs["n_pre"] = pairs.apply(npre, axis=1)
    sub = pairs[(pairs["n_pre"] >= 2) & (pairs["n_pre"] <= 3)]
    key = set(zip(sub["origin"], sub["country"]))
    def mask_h3(df):
        return df.apply(lambda r: (r["origin"], r["country"]) in key, axis=1)
    pt, lo, hi, nu = stats.bootstrap_stratum(err, "B2", "B1d", mask_h3, NB, seed=5)
    p3 = stats.signflip_stratum(err, "B2", "B1d", mask_h3, NP, seed=5)
    write_df("h3.csv", pd.DataFrame([{"scope": "pooled_subset_2-3obs", "dMAE_B2-B1d": round(pt, 4),
                                      "lo95": round(lo, 4), "hi95": round(hi, 4),
                                      "n_countries": nu, "p_signflip": round(p3, 5),
                                      "descriptive": bool(nu < 30)}]))

    # ---- RMSE + MASE (B) ----
    rm_tab = []
    for m in stats.MODELS:
        d = err[err["model"] == m].copy()
        d["sq"] = (d["yhat"] - d["y_true"]) ** 2
        s = d.groupby(["origin", "country"])["sq"].mean().groupby("origin").mean()
        rm_mb = float(np.nanmean([s.get(o, np.nan) for o in stats.ORIGINS]))
        rm_tab.append({"model": m, "RMSE_B": round(rm_mb ** 0.5, 4),
                       "MASE_B": round(stats.mae_B(mats[m]) / stats.mae_B(mats["B0"]), 4)})
    write_df("rmse_mase.csv", pd.DataFrame(rm_tab))

    # ---- H6 ----
    h6 = stats.h6_models(long_ig)
    write_df("h6.csv", pd.DataFrame(h6))

    # ---- HPO optimism ----
    try:
        cur = pd.read_csv(os.path.join(BASE, "results", "hpo_curves.csv"))
        opt = cur.groupby(["origin", "method"])["best_so_far"].last().reset_index()
        write_df("hpo_optimism.csv", opt)
    except Exception:
        pass

    # ---- plots ----
    _plots(mats, h4, h2rows, h5rows)

    # ---- markdown ----
    def blk(title, df):
        return f"\n## {title}\n\n{md_table(df)}\n"
    doc = "# Statistik 5d — tabel (siap Word)\n" + blk("MAE (A per origin, B ko-primer)", mae_tab) \
        + blk("Sebaran antar-seed", seed_tab) + blk("H1 (rasio B2/B0)", h1) \
        + blk("H4 (20 uji + Holm)", h4) + blk("H4 keputusan", pd.DataFrame(dec)) \
        + blk("H2 (strata h)", pd.DataFrame(h2rows)) + blk("H5 (TOST)", pd.DataFrame(h5rows)) \
        + blk("RMSE & MASE", pd.DataFrame(rm_tab)) + blk("H6", pd.DataFrame(h6))
    open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8").write(doc)
    open(os.path.join(OUT, "mae_table.md"), "w", encoding="utf-8").write(md_table(mae_tab))

    # ---- summary.md (angka utama per hipotesis, tanpa interpretasi berlebihan) ----
    h1r = h1.iloc[0]
    h3r = pd.read_csv(os.path.join(OUT, "h3.csv")).iloc[0]
    dec_df = pd.DataFrame(dec)
    line = []
    line.append(f"H1: rasio MAE_B(B2)/MAE_B(B0) = {h1r['ratio_B2_over_B0']} "
                f"[{h1r['lo95']}, {h1r['hi95']}] -> {'didukung' if h1r['supported'] else 'tidak didukung'}")
    h2d = pd.DataFrame(h2rows)
    line.append("H2: " + "; ".join(f"{r['stratum']}: dMAE={r['dMAE_B2-B0']} [{r['lo95']},{r['hi95']}] n_ctry={r['n_countries']}"
                                    for _, r in h2d.iterrows()))
    line.append(f"H2 (rasio): ratio_h>=5 - ratio_h<=2 = {rdiff:.4f} [{rlo:.4f},{rhi:.4f}] "
                f"(ratio<=2={rA:.3f}, ratio>=5={rB:.3f}) -> {'didukung' if rhi < 0 else 'tidak didukung'}")
    line.append(f"H3: pooled subset 2-3obs, dMAE(B2-B1d)={h3r['dMAE_B2-B1d']} "
                f"[{h3r['lo95']},{h3r['hi95']}] n_ctry={h3r['n_countries']} "
                f"p={h3r['p_signflip']} descriptive={h3r['descriptive']}")
    for _, r in dec_df.iterrows():
        line.append(f"H4[{r['candidate']}]: {'didukung' if r['supported_H4'] else 'tidak didukung'} "
                    f"(max_p_holm={r['max_p_holm']}, dMAE_vs_B0={r['dMAE_B_vs_B0']})")
    for _, r in pd.DataFrame(h5rows).iterrows():
        line.append(f"H5[{r['comparison']}]: dMAE_B={r['delta_MAE_B']} [{r['lo95']},{r['hi95']}] "
                    f"equivalent={r['equivalent']}")
    for r in h6:
        line.append(f"H6[{r['factor']}]: LRT={r.get('LRT')} df={r.get('df')} p={r.get('p')} "
                    f"slope={r.get('slope_mean')} [{r.get('slope_lo')},{r.get('slope_hi')}]")
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write(
        "# Ringkasan 5d (angka utama, tanpa interpretasi berlebihan)\n\n" + "\n".join("- " + x for x in line) + "\n")
    print("OK -> results/stats")


def _boot_mae(mat, n, seed):
    M = mat.reindex(columns=stats.ORIGINS).values
    rng = np.random.default_rng(seed)
    N = M.shape[0]
    dist = np.array([stats._stat_B(M[rng.integers(0, N, N)]) for _ in range(n)])
    return stats._stat_B(M), float(np.nanpercentile(dist, 2.5)), float(np.nanpercentile(dist, 97.5))


def _plots(mats, h4, h2rows, h5rows):
    # forest MAE_B per model
    models = [m for m in stats.MODELS]
    pts, los, his = [], [], []
    for m in models:
        p, lo, hi = _boot_mae(mats[m], 1000, seed=42)
        pts.append(p); los.append(lo); his.append(hi)
    fig, ax = plt.subplots(figsize=(7, 5))
    y = np.arange(len(models))
    ax.errorbar(pts, y, xerr=[np.array(pts) - los, np.array(his) - np.array(pts)], fmt="o")
    ax.set_yticks(y); ax.set_yticklabels(models); ax.set_xlabel("MAE_B (pp)")
    ax.set_title("MAE (B) per model, CI 95% bootstrap klaster negara")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_mae_forest.png"), dpi=300); plt.close(fig)

    # H4 p_holm
    fig, ax = plt.subplots(figsize=(8, 5))
    lbl = h4["candidate"] + " vs " + h4["comparator"]
    ax.barh(lbl, -np.log10(h4["p_holm"].clip(lower=1e-4)))
    ax.axvline(-np.log10(0.05), color="r", ls="--")
    ax.set_xlabel("-log10(p_holm)"); ax.set_title("H4: 20 uji, koreksi Holm")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_h4_holm.png"), dpi=300); plt.close(fig)

    # H2 strata
    fig, ax = plt.subplots(figsize=(6, 4))
    labs = [r["stratum"] for r in h2rows]; d = [r["dMAE_B2-B0"] for r in h2rows]
    lo = [r["lo95"] for r in h2rows]; hi = [r["hi95"] for r in h2rows]
    ax.errorbar(d, range(len(labs)), xerr=[np.array(d) - np.array(lo), np.array(hi) - np.array(d)], fmt="o")
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("MAE(B2) - MAE(B0)"); ax.set_title("H2: efek jeda h")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_h2.png"), dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
