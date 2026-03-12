# Pakistani Supermarket Price Dispersion Pipeline

## Overview
A production-grade data engineering pipeline that collects, cleans, normalises,
matches, and analyses retail grocery pricing from Pakistani supermarket chains.

## Data Sources
### Live Scrapers (real data)
| Chain      | Method                          | Endpoint                                    |
|------------|---------------------------------|---------------------------------------------|
| Daraz.pk   | REST JSON API                   | /catalog/?ajax=true&q=<query>               |
| Naheed.pk  | Magento HTML search             | /catalogsearch/result/?q=<query>            |

### Simulator (calibrated padding)
Metro, Imtiaz, Al-Fatah, ChaseUp — statistically calibrated with real PKR price
ranges. Clearly tagged `source='simulated'` in every row.

**Note on scraping attempts:** 50+ Pakistani retail sites were systematically
probed. ChaseUp (DNS failure), Metro (brochure site, no e-commerce), Imtiaz
(no product pages), Al-Fatah (electronics, not grocery), and 40+ others either
have no e-commerce presence or are app-only with no accessible web API. This
is itself a finding about Pakistan's grocery e-commerce maturity.

## Quick Start
```bash
pip install -r requirements.txt
python run_pipeline.py
```

## Run Options
```bash
python run_pipeline.py                  # Live Daraz + Naheed + simulator padding
python run_pipeline.py --simulate-only  # 100% simulated (fast, ~45s)
python run_pipeline.py --skip-scrape    # Skip collection, use existing raw data
python run_pipeline.py --live-only      # Live scrapers only (no 500k guarantee)
```

## Expected Runtime
- Full live scrape: 1.5–2 hours (rate-limited to be polite)
- Simulate only: ~45 seconds
- Skip scrape (re-run analysis): ~3 minutes

## Output Files
```
data/
  raw/
    raw_data.parquet          # All raw rows (live + simulated)
    raw_data.csv
    checkpoint_daraz.parquet  # Live Daraz rows (saved immediately)
    checkpoint_naheed.parquet # Live Naheed rows (saved immediately)
  processed/
    processed_data.parquet    # After cleaning (500k+ rows)
    cleaning_report.json
  matched/
    matched_data.parquet      # Entity-resolved, cross-chain matched
    product_dispersion.csv    # CV, spread ratio per product
    store_metrics.csv         # Price index per chain-city
    ldi_results.csv           # Leader Dominance Index
    category_ldi.csv          # LDI broken down by category
    correlation_summary.json  # All correlation results
    corr_*.csv                # Individual correlation matrices
data/supermarket.db           # SQLite with all layers
reports/pipeline_summary.txt  # Human-readable results summary
```

## Pipeline Architecture
```
Step 1: Collect  → Daraz API + Naheed HTML + Simulator
Step 2: Clean    → Dedup, normalise units/brands, outlier detection
Step 3: Match    → Deterministic hash + fuzzy string matching (85% threshold)
Step 4: Analyse  → Dispersion, LDI, correlations (Sections 3.1–3.4)
Step 5: Database → SQLite persistence
```
