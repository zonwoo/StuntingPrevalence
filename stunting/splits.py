"""splits.py — transisi latih, T_inner, inner-train/val, pasangan uji (DISEGEL).

Nilai uji hanya boleh dibaca lewat load_sealed_test(); fungsi penyegel
seal_test_set() adalah satu-satunya tempat lain yang menulis ke results/sealed/.
"""
import os, csv, glob, sys, datetime
import pandas as pd
from . import data

ORIGINS = (2010, 2015, 2020)
SEALED_DIR = os.environ.get("STUNTING_SEALED_DIR", os.path.join(data.BASE, "results", "sealed"))
ACCESS_LOG = os.environ.get("STUNTING_ACCESS_LOG", os.path.join(data.BASE, "results", "sealed_access.log"))


def obs_years(long):
    return {c: sorted(g["year"].astype(int).tolist()) for c, g in long.groupby("country")}


def training_transitions(long, T):
    """Semua transisi obs k->k+1 dengan tahun target <= T."""
    out = []
    for c, ys in obs_years(long).items():
        for k in range(len(ys) - 1):
            if ys[k + 1] <= T:
                out.append((c, ys[k], ys[k + 1]))
    return sorted(out)


def ml_training_transitions(long, T):
    """Transisi latih ML: buang transisi pertama (k=1->2); target <= T."""
    out = []
    for c, ys in obs_years(long).items():
        for k in range(len(ys) - 1):
            if ys[k + 1] <= T and k >= 1:
                out.append((c, ys[k], ys[k + 1]))
    return sorted(out)


def t_inner(long, T):
    """Tahun terkecil < T dgn >=70% transisi latih ML ber-target <= y; else T-1. Hanya kolom tahun."""
    targets = sorted(t for _, _, t in ml_training_transitions(long, T))
    for y in range(data.YEAR_MIN, T):
        if targets and sum(1 for t in targets if t <= y) >= 0.70 * len(targets):
            return y
    return T - 1


def inner_train(long, T):
    ti = t_inner(long, T)
    return [tr for tr in ml_training_transitions(long, T) if tr[2] <= ti]


def inner_val_countries(long, T):
    ti = t_inner(long, T)
    out = []
    for c, ys in obs_years(long).items():
        pre = [y for y in ys if y <= ti]
        post = [y for y in ys if ti < y <= T]
        if len(pre) >= 2 and len(post) >= 1:
            out.append(c)
    return sorted(out)


def inner_val_pairs(long, T):
    """(negara, cutoff=T_inner, t_target, t_last) untuk inner-val; fitur dari observasi <= T_inner."""
    ti = t_inner(long, T)
    oy = obs_years(long)
    out = []
    for c, ys in oy.items():
        pre = [y for y in ys if y <= ti]
        post = [y for y in ys if ti < y <= T]
        if len(pre) >= 2 and len(post) >= 1:
            out.append((c, ti, min(post), max(pre)))
    return sorted(out)


def eligible_countries(long, T):
    out = []
    for c, ys in obs_years(long).items():
        pre = [y for y in ys if y <= T]
        post = [y for y in ys if y > T]
        if len(pre) >= 2 and len(post) >= 1:
            out.append(c)
    return sorted(out)


def test_pair_keys(long, T):
    """(negara, T, t_target, t_last) TANPA nilai — hanya dari kolom tahun."""
    oy = obs_years(long)
    out = []
    for c in eligible_countries(long, T):
        ys = oy[c]
        pre = [y for y in ys if y <= T]
        post = [y for y in ys if y > T]
        out.append((c, T, min(post), max(pre)))
    return sorted(out)


def seal_test_set(long, T, sealed_dir=None):
    """PENYEGEL: satu-satunya tempat nilai uji dibaca (dari `long`) lalu ditulis ke sealed/."""
    sealed_dir = sealed_dir or SEALED_DIR
    rows = []
    for c, tort, t_target, t_last in test_pair_keys(long, T):
        val = float(long[(long["country"] == c) & (long["year"] == t_target)]["value"].iloc[0])
        rows.append((c, tort, t_target, t_last, val))
    os.makedirs(sealed_dir, exist_ok=True)
    p = os.path.join(sealed_dir, f"test_{T}.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["country", "origin", "t_target", "t_last", "value"])
        w.writerows(rows)
    return p


def load_sealed_test(origin=None, sealed_dir=None, access_log=None):
    """SATU-SATUNYA pembaca nilai uji. Lokasi dan log dapat diberikan sebagai argumen."""
    sealed_dir = sealed_dir or SEALED_DIR
    log_path = ACCESS_LOG if access_log is None else access_log
    files = sorted(glob.glob(os.path.join(sealed_dir, "test_*.csv")))
    if origin is not None:
        files = [p for p in files if os.path.basename(p) == f"test_{origin}.csv"]
    frames = [pd.read_csv(p) for p in files]
    df = (pd.concat(frames, ignore_index=True) if frames else
          pd.DataFrame(columns=["country", "origin", "t_target", "t_last", "value"]))
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        caller = os.path.basename(sys._getframe(1).f_code.co_filename)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{ts}\torigin={origin}\trows={len(df)}\tcaller={caller}\n")
    return df
