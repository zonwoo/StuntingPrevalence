"""stats.py — inferensi: bootstrap klaster negara, permutasi sign-flip,
Holm, ekuivalensi (TOST), MASE/RMSE, H6 (mixed model)."
"""
import numpy as np
import pandas as pd

ORIGINS = [2010, 2015, 2020]
MODELS = ["B0", "B1", "B1d", "B2", "SVR_default", "SVR_random", "SVR_tpe", "SVR_pso", "GBDT"]
CANDIDATES = ["SVR_default", "SVR_random", "SVR_tpe", "SVR_pso", "GBDT"]
COMPARATORS = ["B0", "B1", "B1d", "B2"]
DELTA = 0.25   # poin persentase (terkunci)


def load_errors(path):
    return pd.read_csv(path)


def err_matrix(errors, model, value_col="abs_err"):
    """DataFrame negara x origin: rata-rata (antar-seed) dari `value_col`."""
    d = errors[errors["model"] == model]
    return d.groupby(["country", "origin"])[value_col].mean().unstack("origin")


def mae_A(mat, origin):
    return float(np.nanmean(mat[origin].values))


def mae_B(mat):
    return float(np.nanmean([mae_A(mat, o) for o in ORIGINS]))


def seed_spread(errors, model, origin):
    """Sebaran antar-seed: SD & mean MAE per seed (hanya model stokastik)."""
    d = errors[(errors["model"] == model) & (errors["origin"] == origin)]
    per_seed = d.groupby("seed")["abs_err"].mean()
    return float(per_seed.std(ddof=1)), float(per_seed.mean()), int(per_seed.size)


def diff_matrix(matA, matB):
    """negara x origin: (errA - errB); NaN bila salah satu tak ada."""
    A = matA.reindex(columns=ORIGINS)
    B = matB.reindex(columns=ORIGINS)
    return A - B


def _stat_B(M):
    return np.nanmean([np.nanmean(M[:, j]) for j in range(M.shape[1])])


def bootstrap_diff(dmat, n=2000, seed=42):
    """Bootstrap klaster negara; stat = selisih MAE_B. -> (point, lo, hi, dist)."""
    M = dmat.values
    rng = np.random.default_rng(seed)
    N = M.shape[0]
    dist = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        dist[i] = _stat_B(M[idx])
    return _stat_B(M), float(np.nanpercentile(dist, 2.5)), float(np.nanpercentile(dist, 97.5)), dist


def bootstrap_ratio(matA, matB, n=2000, seed=42):
    """Bootstrap rasio MAE_B(A)/MAE_B(B)."""
    ra, rb = matA.reindex(columns=ORIGINS).values, matB.reindex(columns=ORIGINS).values
    rng = np.random.default_rng(seed)
    N = ra.shape[0]
    dist = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        dist[i] = _stat_B(ra[idx]) / _stat_B(rb[idx])
    return _stat_B(ra) / _stat_B(rb), float(np.nanpercentile(dist, 2.5)), float(np.nanpercentile(dist, 97.5)), dist


def signflip_pvalue(dmat, n=10000, seed=42):
    """Permutasi tukar-tanda per negara (serentak semua origin); stat = selisih MAE_B."""
    M = dmat.values
    rng = np.random.default_rng(seed)
    obs = _stat_B(M)
    cnt = 0
    for _ in range(n):
        s = rng.choice([-1.0, 1.0], size=(M.shape[0], 1))
        if abs(_stat_B(M * s)) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1)


def bootstrap_stratum(errors, modelA, modelB, mask_fn, n=2000, seed=42):
    """Bootstrap klaster negara untuk selisih MAE pada subset pasangan (stratified).
    mask_fn(errors) -> boolean Series; klaster = negara."""
    dA = errors[errors["model"] == modelA].copy()
    dB = errors[errors["model"] == modelB].copy()
    key = ["origin", "country"]
    a = dA.groupby(key)["abs_err"].mean().rename("a")
    b = dB.groupby(key)["abs_err"].mean().rename("b")
    df = pd.concat([a, b], axis=1).reset_index()
    df = df[mask_fn(df)].dropna(subset=["a", "b"])
    df["d"] = df["a"] - df["b"]
    # stat = mean d per negara (bobot sama per negara), klaster negara
    per_ctry = df.groupby("country")["d"].mean()
    vals = per_ctry.values
    rng = np.random.default_rng(seed)
    N = len(vals)
    dist = np.array([np.nanmean(vals[rng.integers(0, N, N)]) for _ in range(n)])
    return (float(np.mean(vals)), float(np.percentile(dist, 2.5)),
            float(np.percentile(dist, 97.5)), int(len(vals)))


def signflip_stratum(errors, modelA, modelB, mask_fn, n=10000, seed=42):
    dA = errors[errors["model"] == modelA].groupby(["origin", "country"])["abs_err"].mean().rename("a")
    dB = errors[errors["model"] == modelB].groupby(["origin", "country"])["abs_err"].mean().rename("b")
    df = pd.concat([dA, dB], axis=1).reset_index()
    df = df[mask_fn(df)].dropna(subset=["a", "b"])
    df["d"] = df["a"] - df["b"]
    per_ctry = df.groupby("country")["d"].mean().values
    rng = np.random.default_rng(seed)
    obs = np.mean(per_ctry)
    cnt = 0
    for _ in range(n):
        s = rng.choice([-1.0, 1.0], size=len(per_ctry))
        if abs(np.mean(per_ctry * s)) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def h6_models(long):
    """H6: tahun x Region dan tahun x IncomeGroup (ML untuk LRT), intersep+slope acak negara."""
    import statsmodels.formula.api as smf
    from scipy import stats as st
    df = long.copy()
    reg = long.groupby("country")["region"].first()
    meta_ig = None
    out = []
    for fac, name in (("C(region)", "Region"), ("C(incomegroup)", "IncomeGroup")):
        df2 = df.copy()
        df2["yc"] = df2["year"] - df2["year"].mean()
        try:
            full = smf.mixedlm(f"value ~ yc*{fac}", df2, groups=df2["country"], re_formula="~yc").fit(reml=False)
            red = smf.mixedlm(f"value ~ yc + {fac}", df2, groups=df2["country"], re_formula="~yc").fit(reml=False)
            lr = 2.0 * (full.llf - red.llf)
            kdf = full.model.exog.shape[1] - red.model.exog.shape[1]
            p = float(1 - st.chi2.cdf(lr, kdf)) if kdf > 0 else float("nan")
            ci = full.conf_int()
            slo = float(ci.loc["yc", 0]) if "yc" in ci.index else np.nan
            shi = float(ci.loc["yc", 1]) if "yc" in ci.index else np.nan
            out.append({"factor": name, "LRT": float(lr), "df": int(kdf), "p": p,
                        "slope_mean": float(full.params.get("yc", np.nan)),
                        "slope_lo": slo, "slope_hi": shi, "n": int(len(df2))})
        except Exception as e:
            out.append({"factor": name, "LRT": np.nan, "df": np.nan, "p": np.nan,
                        "slope_mean": np.nan, "n": int(len(df2)), "error": str(e)})
    return out


def stratum_ratio_boot(df_le2, df_ge5, n=2000, seed=6):
    """H2: CI selisih rasio MAE(B2)/MAE(B0): ratio(h>=5) - ratio(h<=2), klaster negara.
    df: kolom country, b0, b2 (galat absolut per pasangan)."""
    def per(df):
        g = df.groupby("country")[["b0", "b2"]].mean()
        return g["b0"].values, g["b2"].values
    b0a, b2a = per(df_le2)
    b0b, b2b = per(df_ge5)
    ratio = lambda b0, b2: float(np.mean(b2)) / float(np.mean(b0))
    rA, rB = ratio(b0a, b2a), ratio(b0b, b2b)
    rng = np.random.default_rng(seed)
    dist = np.empty(n)
    for i in range(n):
        ia = rng.integers(0, len(b0a), len(b0a))
        ib = rng.integers(0, len(b0b), len(b0b))
        dist[i] = ratio(b0b[ib], b2b[ib]) - ratio(b0a[ia], b2a[ia])
    return rB - rA, float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5)), rA, rB
