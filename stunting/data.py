"""data.py — memuat WDI, verifikasi hash, panel panjang (negara, tahun, nilai, Region).

Data mentah TIDAK diubah (read-only). Non-negara (48 agregat + INX) dikeluarkan.
"""
import os, hashlib
import pandas as pd

BASE = os.environ.get("STUNTING_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw")
API = os.path.join(RAW, "API_SH.STA.STNT.ZS_DS2_en_csv_v2_77541.csv")
META = os.path.join(RAW, "Metadata_Country_API_SH.STA.STNT.ZS_DS2_en_csv_v2_77541.csv")
FREEZE = os.environ.get("STUNTING_FREEZE", os.path.join(RAW, "CHECKSUM.txt"))
YEAR_MIN, YEAR_MAX = 1983, 2024


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_hashes():
    exp = {}
    with open(FREEZE, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2 and len(parts[0]) == 64:
                exp[os.path.basename(parts[1])] = parts[0]
    return exp


def verify_freeze():
    """Verifikasi sha256 berkas mentah terhadap manifes hash.

    Bila manifes tidak disertakan (mis. paket rilis tanpa artifacts/), cetak peringatan
    dan lewati verifikasi; bila ada, verifikasi KETAT.
    """
    if not os.path.exists(FREEZE):
        print(f"[peringatan] manifes hash tidak ditemukan: {FREEZE}; "
              "verifikasi integritas data dilewati.")
        return False
    exp = expected_hashes()
    for p in (API, META):
        name = os.path.basename(p)
        got = sha256(p)
        if name not in exp:
            raise RuntimeError(f"hash {name} tidak ada di FREEZE.txt")
        if got != exp[name]:
            raise RuntimeError(f"sha256 {name} BEDA dari FREEZE.txt ({got} != {exp[name]})")
    return True


def load_metadata():
    m = pd.read_csv(META, dtype=str, keep_default_na=False)
    return m.loc[:, ~m.columns.str.startswith("Unnamed")]


def region_map():
    m = load_metadata()
    return dict(zip(m["Country Code"].str.strip(), m["Region"].str.strip()))


def api_country_codes():
    df = pd.read_csv(API, skiprows=4, dtype=str, keep_default_na=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df["Country Code"].str.strip().tolist()


def load_long():
    """Panel panjang negara asli: kolom [country, year, value, region]."""
    verify_freeze()
    reg = region_map()
    df = pd.read_csv(API, skiprows=4, dtype=str, keep_default_na=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    ycols = [c for c in df.columns if c.isdigit() and YEAR_MIN <= int(c) <= YEAR_MAX]
    recs = []
    for _, row in df.iterrows():
        code = row["Country Code"].strip()
        region = reg.get(code, "")
        if region == "":            # agregat WDI / INX -> dikeluarkan
            continue
        for y in ycols:
            v = row[y].strip()
            if v != "":
                recs.append((code, int(y), float(v), region))
    return pd.DataFrame(recs, columns=["country", "year", "value", "region"])
