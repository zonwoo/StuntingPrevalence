"""features.py — fitur Bagian 2. TANPA tau, a, h, t_target, IncomeGroup.

Fitur waktu memakai HANYA observasi <= T (riwayat). h tidak ada di sini.
"""
FEATURE_NUMERIC = ["last_value", "prev_value", "last_gap", "slope_2pt",
                   "slope_ols", "mean_hist", "n_obs", "last_year"]


def _ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def build_features(long, country, T):
    """Fitur untuk prediksi di origin T dari observasi negara `country` dengan tahun <= T."""
    g = long[(long["country"] == country) & (long["year"] <= T)].sort_values("year")
    if len(g) == 0:
        raise ValueError(f"tidak ada observasi <= {T} untuk {country}")
    years = g["year"].astype(int).tolist()
    vals = g["value"].astype(float).tolist()
    region = g["region"].iloc[0]
    last_year, last = years[-1], vals[-1]
    if len(vals) >= 2:
        prev = vals[-2]
        last_gap = last_year - years[-2]
        slope_2pt = (last - prev) / last_gap if last_gap else 0.0
    else:
        prev, last_gap, slope_2pt = None, None, 0.0
    return {
        "last_value": last, "prev_value": prev, "last_gap": last_gap,
        "slope_2pt": slope_2pt, "slope_ols": _ols_slope(years, vals),
        "mean_hist": sum(vals) / len(vals), "n_obs": len(vals),
        "last_year": last_year, "region": region,
    }


def fit_scaler(values):
    """Mean & std dari HANYA nilai yang diberikan (fold latih)."""
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return (mean, var ** 0.5)


def apply_scaler(values, mean, std):
    if std == 0:
        return [0.0 for _ in values]
    return [(v - mean) / std for v in values]


def standardize_fold(train_values, other_values):
    """Standardisasi: fit HANYA pada train_values, lalu terapkan ke keduanya."""
    m, s = fit_scaler(train_values)
    return apply_scaler(train_values, m, s), apply_scaler(other_values, m, s)


def region_categories(rows):
    """Kategori Region one-hot, di-fit dari fold latih saja."""
    return sorted({r["region"] for r in rows})


def onehot(region, categories):
    return [1.0 if region == c else 0.0 for c in categories]
