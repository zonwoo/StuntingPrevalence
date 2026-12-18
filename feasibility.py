#!/usr/bin/env python3
"""feasibility.py - hitung kelayakan origin tanpa API & tanpa nilai target.

Hanya memakai KOLOM TAHUN (ada/tidak ada observasi) dari API_SH.STA.STNT.ZS.
Keluaran: results/feasibility.csv
Jalankan: python feasibility.py
"""
import csv, os, statistics as st
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
API = os.path.join(RAW, "API_SH.STA.STNT.ZS_DS2_en_csv_v2_77541.csv")
META = os.path.join(RAW, "Metadata_Country_API_SH.STA.STNT.ZS_DS2_en_csv_v2_77541.csv")
OUT = os.path.join(BASE, "results", "feasibility.csv")
YEARS = [str(y) for y in range(1983, 2025)]
ORIGINS = [2010, 2015, 2020]

df = pd.read_csv(API, skiprows=4, dtype=str, keep_default_na=False)
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
meta = pd.read_csv(META, dtype=str, keep_default_na=False)
reg = dict(zip(meta["Country Code"].str.strip(), meta["Region"].str.strip()))

# tahun observasi per negara (hanya keberadaan sel, bukan nilainya)
obs_years = {}
for _, row in df.iterrows():
    code = row["Country Code"].strip()
    if reg.get(code, "") == "":        # lewati agregat & INX (bukan negara asli)
        continue
    obs_years[code] = sorted(int(y) for y in YEARS if row[y].strip() != "")

rows = []
def stats(v):
    if not v:
        return ("", "", "", "")
    return (min(v), st.median(v), max(v), round(sum(v) / len(v), 2))

pooled_pairs = 0
for T in ORIGINS:
    elig, gaps, taus, n_post = [], [], [], 0
    for code, ys in obs_years.items():
        pre = [y for y in ys if y <= T]
        post = [y for y in ys if y > T]
        if len(pre) >= 2 and len(post) >= 1:
            elig.append(code)
            gaps.append(min(post) - max(pre))   # jeda ke observasi berikutnya
            taus.append(min(post) - T)          # horizon dari origin
            n_post += len(post)
    gmin, gmed, gmax, gmean = stats(gaps)
    tmin, tmed, tmax, tmean = stats(taus)
    le2 = sum(1 for g in gaps if g <= 2)
    r34 = sum(1 for g in gaps if 3 <= g <= 4)
    ge5 = sum(1 for g in gaps if g >= 5)
    pooled_pairs += len(elig)
    rows.append([T, len(elig), len(elig), n_post, gmin, gmed, gmax, gmean,
                 tmin, tmed, tmax, le2, r34, ge5])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["origin", "eligible_countries", "test_pairs", "test_obs_after",
                "gap_min", "gap_median", "gap_max", "gap_mean",
                "tau_min", "tau_median", "tau_max",
                "gap_le2", "gap_3to4", "gap_ge5"])
    w.writerows(rows)
    w.writerow(["POOLED", pooled_pairs, pooled_pairs, "", "", "", "", "", "", "", "", "", "", ""])

print("origin | negara_layak | pasangan_uji | obs_pasca | gap min/med/max | strata <=2/3-4/>=5")
for r in rows:
    print(f"{r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]}/{r[5]}/{r[6]} | {r[11]}/{r[12]}/{r[13]}")
print("POOLED pasangan_uji =", pooled_pairs)
print("OK ->", OUT)
