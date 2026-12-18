"""baselines.py — B0 persistence, B1 OLS tren, B1d damped geometrik, B2 MixedLM.

Semua prediksi LEVEL melalui reconstruct.reconstruct (fungsi tunggal; h hanya di sana).
"""
import numpy as np
from . import reconstruct

PHI_GRID = (0.0, 0.5, 0.7, 0.8, 0.9, 1.0)


def _ols_slope(years, vals):
    n = len(years)
    if n < 2:
        return 0.0
    mx = sum(years) / n
    my = sum(vals) / n
    den = sum((x - mx) ** 2 for x in years)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(years, vals)) / den


def _damped_sum(phi, h):
    if phi == 0:
        return 0.0
    if abs(phi - 1.0) < 1e-12:
        return float(h)
    return sum(phi ** k for k in range(1, h + 1))


def b0_level(records):
    """Persistence: ŷ = y_last."""
    return [reconstruct.reconstruct(r["y_last"], 0.0, r["h"]) for r in records]


def b1_level(records):
    """Tren linear OLS per negara (slope dari riwayat <= cutoff), diekstrapolasi, via reconstruct."""
    out = []
    for r in records:
        b = _ols_slope(r["hist_years"], r["hist_values"])
        out.append(reconstruct.reconstruct(r["y_last"], b, r["h"]))
    return out


def b1d_level(records, phi):
    """Tren teredam geometrik: rate = b_i·Σ_{k=1..h} φ^k / h, via reconstruct."""
    out = []
    for r in records:
        b = _ols_slope(r["hist_years"], r["hist_values"])
        rate = (b * _damped_sum(phi, r["h"]) / r["h"]) if r["h"] else 0.0
        out.append(reconstruct.reconstruct(r["y_last"], rate, r["h"]))
    return out


def select_phi(records, y_target):
    best = (float("inf"), PHI_GRID[0])
    for phi in PHI_GRID:
        preds = b1d_level(records, phi)
        mae = float(np.mean(np.abs(np.array(preds) - np.array(y_target))))
        if mae < best[0]:
            best = (mae, phi)
    return best[1]


def b2_level(records, hist):
    """Fixed effects WAJIB: tahun + Region (tidak diubah). Cadangan PERSIS protokol:
    (1) optimizer/toleransi terkunci -> (2) kovarians diagonal -> (3) intersep acak saja.
    Jika ketiganya gagal -> raise (berhenti; TIDAK berimprovisasi). Mengembalikan (levels, status)."""
    import statsmodels.formula.api as smf
    h = hist[["country", "year", "value", "region"]].copy()
    fixed = "value ~ year + C(region)"

    def _locked():                                      # 1: optimizer/toleransi terkunci
        return smf.mixedlm(fixed, h, groups=h["country"], re_formula="~year").fit(
            reml=True, method="lbfgs")

    def _diag():                                        # 2: kovarians diagonal
        md = smf.mixedlm(fixed, h, groups=h["country"], re_formula="~year")
        return md.fit(reml=True, method="lbfgs", free=[True, True, False])

    def _intercept():                                   # 3: intersep acak saja
        return smf.mixedlm(fixed, h, groups=h["country"]).fit(reml=True, method="lbfgs")

    chain = [("1_optimizer_tolerance_locked", _locked),
             ("2_diagonal_cov", _diag),
             ("3_random_intercept_only", _intercept)]
    res, status = None, None
    for name, fn in chain:
        try:
            res = fn()
            status = name
            break
        except Exception:
            continue
    if res is None:
        raise RuntimeError("B2: ketiga cadangan gagal; hentikan (tidak berimprovisasi).")
    params = res.params
    re = res.random_effects
    out = []
    for r in records:
        base = params.get("Intercept", 0.0) + params.get("year", 0.0) * r["target"]
        base += params.get(f"C(region)[T.{r['feats']['region']}]", 0.0)
        u = re.get(r["country"])
        u0 = float(u.get("Intercept", 0.0)) if u is not None else 0.0
        u1 = float(u.get("year", 0.0)) if u is not None else 0.0
        out.append(min(100.0, max(0.0, base + u0 + u1 * r["target"])))
    return out, status
