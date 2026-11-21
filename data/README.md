# Data

This repository **contains no third-party data files**. Everything is generated or downloaded by scripts.

| layer | path | produced by |
|---|---|---|
| raw (bronze) | `data/raw/events.parquet` | simulator or UCI loader |
| quarantine | `data/quarantine/events.parquet` | data contract (Pandera) |
| validated (silver) | `data/validated/events.parquet` | data contract |
| processed (silver) | `data/processed/windows.parquet` | event-time windowing (dedup + watermark) |
| features (gold) | `data/features/features.parquet` | feature transformers + targets |
| ground truth | `data/simulated/truth.parquet` | simulator (anomaly labels, kept out of band) |
| external | `data/external/` | downloaded public datasets (git-ignored) |
| lineage | `data/lineage.jsonl`, `data/build_report.json` | every layer write |

```bash
python scripts/download_data.py                  # synthetic (default, offline)
python scripts/download_data.py --dataset uci    # public UCI dataset (internet required)
```

---

## Dataset 1 — Synthetic smart-meter events (default)

1. **Name:** Decision-Engine Synthetic Household Load
2. **Official source:** this repository — `src/decision_engine/simulator/generator.py`
3. **Download URL:** n/a (generated: `make data`)
4. **Documentation:** `docs/data_card.md`, `config/streaming_config.yaml`
5. **License:** MIT (same as the code)
6. **Citation:** cite this repository (see `CITATION` section of the README)
7. **Format:** Parquet (also JSON lines via `scripts/generate_events.py`)
8. **Size:** ~272k events (3 meters × 63 days × 1440 min), ~25 MB across layers
9. **Features:** `global_active_power` (kW), `global_reactive_power` (kW), `voltage` (V), `global_intensity` (A),
   `sub_metering_1/2/3` (Wh/min), `meter_id`, `event_time`, `ingest_time`
10. **Target:** derived — `y_future_kw` (mean load over the next 60 min) and `y_peak` (> train 85th percentile);
    anomaly labels `is_anomaly`, `anomaly_type` for detector evaluation
11. **Why appropriate:** realistic daily/weekly/annual structure, appliance bursts, electrical consistency, *and known ground
    truth* for anomalies and drift — impossible with real unlabelled meter data
12. **How used:** training, research experiments (ablation, drift, robustness, anomaly evaluation), live stream demo
13. **Preprocessing:** contract validation → quarantine; dedup; watermark windowing (5 min, 10 min lateness); regular grid; causal features

## Dataset 2 — UCI Individual Household Electric Power Consumption (optional, real)

1. **Name:** Individual Household Electric Power Consumption
2. **Official source:** UCI Machine Learning Repository (dataset id 235); donated by Georges Hébrail and Alice Bérard (EDF R&D)
3. **Download URL:** https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip
4. **Documentation URL:** https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
5. **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
6. **Citation requirement (attribution required):**
   > Hebrail, G. & Berard, A. (2006). *Individual Household Electric Power Consumption* [Dataset].
   > UCI Machine Learning Repository. https://doi.org/10.24432/C58K54
7. **Format:** zip containing a `;`-separated text file; missing values encoded as `?`
8. **Size:** ~20 MB zip (~127 MB uncompressed); 2,075,259 rows; Dec 2006 – Nov 2010, 1-minute resolution, one house in Sceaux, France
9. **Features:** `Date`, `Time`, `Global_active_power`, `Global_reactive_power`, `Voltage`, `Global_intensity`,
   `Sub_metering_1`, `Sub_metering_2`, `Sub_metering_3`
10. **Target:** derived exactly as for the synthetic data (next-hour mean load / peak indicator); no anomaly labels
11. **Why appropriate:** the canonical public smart-meter dataset; same schema as the event contract, so it replays through the
    identical pipeline; permissive license
12. **How used:** real-data validation path (`make data-uci && make train && make research`) — results *to be generated after
    running experiments*; anomaly-label-dependent experiments are skipped
13. **Preprocessing:** parse `dd/mm/yyyy hh:mm:ss` to UTC; `?` → null; deterministic event ids; `ingest_time = event_time`; then the
    same contract / windowing / feature pipeline

**Redistribution:** CC BY 4.0 permits redistribution with attribution, but to keep the repository small the file is downloaded
on demand into `data/external/` (git-ignored). *Before publishing derived results, re-confirm the license and citation on the
documentation URL above (verified from the UCI listing at the time of writing; the automated re-check could not be run in
the build environment).*
