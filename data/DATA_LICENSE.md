# Data snapshot — World Development Indicators (`SH.STA.STNT.ZS`)

This directory holds a point-in-time (read-only) snapshot of a public World Bank
dataset redistributed under **CC BY 4.0**.

## Files and checksums (sha256)

| File | Bytes | sha256 |
|---|---|---|
| `API_SH.STA.STNT.ZS_DS2_en_csv_v2_77541.csv` | 85463 | `b8868fb99776d544d45f09fde286b57430dd3543badc08bf57a04ed364bc7ee7` |
| `Metadata_Country_API_SH.STA.STNT.ZS_DS2_en_csv_v2_77541.csv` | 65232 | `eb2b248a5a2dd23d0238b210475ca8a3753d0ae7b1207828c7db377c592880a1` |
| `Metadata_Indicator_API_SH.STA.STNT.ZS_DS2_en_csv_v2_77541.csv` | 1291 | `68aa3485e945305059934e03e06d01c44114101bf360c2282cccd98ab0245392` |
| `CHECKSUM.txt` | 363 | `0bad800aa88443f9099f87588a57aba0cfb56f83b7276f3b4103f871318e468b` |

Verify with:

```bash
python -c "from stunting import data; print(data.verify_freeze())"
```

`CHECKSUM.txt` is the manifest consumed by `verify_freeze()`; its format is one
line per file, `<64-char sha256><whitespace><basename>`.

## Provenance

- **Source:** World Bank, *World Development Indicators*, indicator
  **SH.STA.STNT.ZS** — "Prevalence of stunting, height for age (% of children
  under 5)".
- **URL:** https://data.worldbank.org/indicator/SH.STA.STNT.ZS
- **Underlying source:** UNICEF–WHO–World Bank *Joint Child Malnutrition
  Estimates* (JME).
- **File version:** `v2_77541`; internal "Last Updated Date: 2026-11-11".
- **Access date:** 9 December 2026.

## License and redistribution terms

- The WDI snapshot is redistributed under **Creative Commons Attribution 4.0
  International (CC BY 4.0)** — https://creativecommons.org/licenses/by/4.0/.
- **Attribution is mandatory.** Any reuse or redistribution must carry the
  statement: *"Data: World Bank, World Development Indicators, indicator
  SH.STA.STNT.ZS (Prevalence of stunting, height for age, % of children under 5);
  underlying source UNICEF–WHO–World Bank Joint Child Malnutrition Estimates
  (JME). Accessed 9 December 2026."*
- **Caveat:** the CSV files as downloaded do **not** embed an explicit licence
  statement; the CC BY 4.0 terms are taken from the World Bank Data Catalogue and
  should be reconfirmed there before publication.
- The data are national-level country–year aggregates; they contain **no
  individual-level or personal data**.

## Scope of use

The snapshot is the sole input to the forecasting experiment. `data/raw/` is
treated as read-only; all derived artefacts live under `results/`.
