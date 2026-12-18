#!/usr/bin/env python3
"""data_audit.py — audit/pembersihan data API_SH.STA.STNT.ZS (WDI) + Metadata_Country.

Jalankan:  python data_audit.py
Menghasilkan: results/data_audit_numbers.csv  (semua angka untuk artifacts/data_audit.md)
Tidak mengubah data/raw/ (read-only).
"""
import csv, os, statistics as st
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
API = os.path.join(RAW, "API_SH.STA.STNT.ZS_DS2_en_csv_v2_77541.csv")
META = os.path.join(RAW, "Metadata_Country_API_SH.STA.STNT.ZS_DS2_en_csv_v2_77541.csv")
OUT = os.path.join(BASE, "results", "data_audit_numbers.csv")

YEAR_MIN, YEAR_MAX = 1983, 2024
CUT = 2015  # ambang uji berbasis waktu

# ---- muat data (skiprows=4 untuk format WDI) ----
df = pd.read_csv(API, skiprows=4, dtype=str, keep_default_na=False)
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
year_cols = [c for c in df.columns if c.isdigit()]
year_cols = [c for c in year_cols if YEAR_MIN <= int(c) <= YEAR_MAX]

meta = pd.read_csv(META, dtype=str, keep_default_na=False)
meta = meta.loc[:, ~meta.columns.str.startswith("Unnamed")]
meta_codes = set(meta["Country Code"].str.strip())
reg = dict(zip(meta["Country Code"].str.strip(), meta["Region"].str.strip()))
inc = dict(zip(meta["Country Code"].str.strip(), meta["IncomeGroup"].str.strip()))

# ---- long format ----
recs = []
for _, row in df.iterrows():
    code = row["Country Code"].strip()
    for y in year_cols:
        v = row[y].strip()
        if v != "":
            recs.append((code, int(y), float(v), reg.get(code, ""), inc.get(code, "")))
long = pd.DataFrame(recs, columns=["code", "year", "value", "region", "incomegroup"])

# ---- kategori ----
all_codes = df["Country Code"].str.strip().tolist()
cname = dict(zip(df["Country Code"].str.strip(), df["Country Name"]))
agg_codes = [c for c in all_codes if c in meta_codes and reg.get(c, "") == ""]   # agregat WDI (Region kosong)
not_in_meta = [c for c in all_codes if c not in meta_codes]                      # ada di API, tak ada di Metadata
non_country = agg_codes + not_in_meta
ctry_codes = [c for c in all_codes if reg.get(c, "") != ""]                      # negara asli

l_ctry = long[long["code"].isin(ctry_codes)]
l_agg = long[long["code"].isin(non_country)]

# ---- observations per country (negara asli) ----
obs = l_ctry.groupby("code").size()
n_min, n_med, n_max = int(obs.min()), float(obs.median()), int(obs.max())
n_ge1 = int((obs >= 1).sum()); n_ge3 = int((obs >= 3).sum())
n_ge5 = int((obs >= 5).sum()); n_ge8 = int((obs >= 8).sum())

# ---- gaps antar observasi berurutan per negara ----
gaps = []
for _, g in l_ctry.groupby("code"):
    ys = sorted(g["year"].tolist())
    gaps += [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
g_min, g_med, g_max = int(min(gaps)), float(st.median(gaps)), int(max(gaps))

# ---- kelayakan forecasting: >=2 obs sebelum 2015 DAN >=1 obs setelah 2015 ----
feas = 0
for _, g in l_ctry.groupby("code"):
    if (g["year"] < CUT).sum() >= 2 and (g["year"] > CUT).sum() >= 1:
        feas += 1

# ---- rentang nilai ----
vmin, vmax = float(l_ctry["value"].min()), float(l_ctry["value"].max())
oor = l_ctry[(l_ctry["value"] < 0) | (l_ctry["value"] > 100)]

# ---- per tahun / region / income ----
per_year = l_ctry.groupby("year").size().sort_index()
per_region = l_ctry.groupby("region").size().sort_values(ascending=False)
per_inc = l_ctry.groupby("incomegroup").size().sort_values(ascending=False)

# ---- tulis CSV angka ----
rows = []
def add(k, v): rows.append((k, v))
add("year_min", YEAR_MIN); add("year_max", YEAR_MAX)
add("n_year_cols", len(year_cols))
add("n_rows_raw", int(df.shape[0]))
add("aggregates_region_empty_count", len(agg_codes))
add("aggregates_region_empty_list", ";".join(agg_codes))
add("api_not_in_metadata_count", len(not_in_meta))
add("api_not_in_metadata_list", ";".join(f"{c}:{cname.get(c)}" for c in not_in_meta))
add("non_country_total", len(non_country))
add("countries_count", len(ctry_codes))
add("n_obs_total_countries", int(len(l_ctry)))
add("n_obs_total_aggregates", int(len(l_agg)))
add("value_min", vmin); add("value_max", vmax)
add("out_of_range_count", int(len(oor)))
add("out_of_range_list", ";".join(f"{r.code}:{r.year}={r.value}" for r in oor.itertuples()))
add("obs_per_country_min", n_min); add("obs_per_country_median", n_med)
add("obs_per_country_max", n_max)
add("countries_ge1", n_ge1); add("countries_ge3", n_ge3)
add("countries_ge5", n_ge5); add("countries_ge8", n_ge8)
add("gap_min", g_min); add("gap_median", g_med); add("gap_max", g_max)
add("feasible_countries_pre2_post1", feas)
for y, c in per_year.items(): add(f"obs_year_{y}", int(c))
for r, c in per_region.items(): add(f"obs_region__{r}", int(c))
for r, c in per_inc.items(): add(f"obs_income__{r}", int(c))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["metric", "value"]); w.writerows(rows)

print(f"OK -> {OUT} ({len(rows)} baris)")
print(f"negara asli={len(ctry_codes)} | agregat(Region kosong)={len(agg_codes)} | tak-di-metadata={not_in_meta}")
print(f"observasi(negara)={len(l_ctry)} | obs/negara min/med/max = {n_min}/{n_med}/{n_max}")
print(f">=1={n_ge1} >=3={n_ge3} >=5={n_ge5} >=8={n_ge8}")
print(f"gap min/med/max = {g_min}/{g_med}/{g_max} | feasible(pre>=2,post>=1)={feas}")
print(f"nilai min/max = {vmin}/{vmax} | out-of-range={len(oor)}")
print("tahun kosong total:", [y for y in range(YEAR_MIN, YEAR_MAX+1) if per_year.get(y, 0) == 0])
