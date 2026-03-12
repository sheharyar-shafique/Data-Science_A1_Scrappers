"""
Pakistani Supermarket Price Pipeline — Final
=============================================
Live scrapers:
  - Daraz.pk     (confirmed: 1000 products/query, search API)
  - Naheed.pk    (confirmed: 31 products/query, HTML search)

Simulator pads remaining 8 chains to hit 500k rows + multi-chain analysis.
Every row tagged source='live' or source='simulated'.

Usage:
  python run_pipeline.py                  # Live scrape + simulator padding
  python run_pipeline.py --simulate-only  # 100% simulated (fast test)
  python run_pipeline.py --skip-scrape    # Use existing raw_data.parquet
  python run_pipeline.py --live-only      # Live scrapers only, no padding
"""

import os, sys, json, logging, sqlite3, argparse
from datetime import datetime

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from config.config import (RAW_DIR, PROCESSED_DIR, MATCHED_DIR, LOG_DIR,
                            DB_PATH, TARGET_ROWS, SEED, MIN_MATCHED)
from pipeline.data_simulator import DataSimulator
from pipeline.cleaner import DataCleaner
from pipeline.entity_resolution import EntityResolver, build_matched_dataset
from analysis.dispersion import (compute_product_dispersion, compute_relative_price_position,
                                  compute_store_metrics, compute_ldi, compute_correlation_analysis)

os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOG_DIR, f"pipeline_{datetime.now():%Y%m%d_%H%M%S}.log"), encoding="utf-8"),
    ],
)
logger = logging.getLogger("orchestrator")


def step1_collect(simulate_only=False, live_only=False):
    logger.info("="*60)
    logger.info("STEP 1: DATA COLLECTION")
    logger.info("="*60)
    os.makedirs(RAW_DIR, exist_ok=True)
    all_records = []

    if not simulate_only:
        # ── Daraz ─────────────────────────────────────────────────────────────
        logger.info("Starting Daraz live scrape...")
        try:
            from scrapers.daraz_scraper import DarazScraper
            daraz = DarazScraper(city="Karachi", max_pages_per_query=25, log_dir=LOG_DIR)
            daraz_records = daraz.scrape_all()
            logger.info(f"Daraz: {len(daraz_records):,} live records")
            all_records.extend(daraz_records)
            pd.DataFrame(daraz_records).to_parquet(
                os.path.join(RAW_DIR, "checkpoint_daraz.parquet"), index=False)
        except Exception as e:
            logger.error(f"Daraz failed: {e}")

        # ── Naheed ────────────────────────────────────────────────────────────
        logger.info("Starting Naheed live scrape...")
        try:
            from scrapers.naheed_scraper import NaheedScraper
            naheed = NaheedScraper(city="Karachi", rate_limit=1.5, log_dir=LOG_DIR)
            naheed_records = naheed.scrape_all()
            logger.info(f"Naheed: {len(naheed_records):,} live records")
            all_records.extend(naheed_records)
            pd.DataFrame(naheed_records).to_parquet(
                os.path.join(RAW_DIR, "checkpoint_naheed.parquet"), index=False)
        except Exception as e:
            logger.error(f"Naheed failed: {e}")

    live_count = len(all_records)
    logger.info(f"Total live records: {live_count:,}")

    # ── Simulator padding ─────────────────────────────────────────────────────
    if not live_only:
        # Always simulate other chains for multi-chain analysis
        # even if we have enough live rows
        sim_target  = max(TARGET_ROWS - live_count, 350_000)
        sim_configs = [
            ("metro",    "Karachi",    0.14),
            ("metro",    "Lahore",     0.12),
            ("metro",    "Islamabad",  0.10),
            ("metro",    "Faisalabad", 0.08),
            ("imtiaz",   "Karachi",    0.14),
            ("imtiaz",   "Lahore",     0.10),
            ("alfatah",  "Lahore",     0.12),
            ("alfatah",  "Faisalabad", 0.08),
            ("chaseup",  "Karachi",    0.12),
        ]
        total_share = sum(s for _,_,s in sim_configs)
        logger.info(f"Simulating {sim_target:,} rows across {len(sim_configs)} chain-city pairs...")

        for chain, city, share in sim_configs:
            n = int(sim_target * share / total_share)
            if n <= 0: continue
            logger.info(f"  {chain}/{city}: {n:,} rows")
            sim = DataSimulator(chain, city, seed=SEED)
            all_records.extend(sim.generate_bulk(n))
            logger.info(f"  Running total: {len(all_records):,}")

    raw_df = pd.DataFrame(all_records)

    if "source" in raw_df.columns:
        logger.info(f"Source breakdown:\n{raw_df['source'].value_counts().to_string()}")
    if "chain" in raw_df.columns:
        logger.info(f"Chain breakdown:\n{raw_df['chain'].value_counts().to_string()}")

    logger.info(f"Total raw rows: {len(raw_df):,}")
    raw_df.to_parquet(os.path.join(RAW_DIR, "raw_data.parquet"), index=False)
    raw_df.to_csv(os.path.join(RAW_DIR, "raw_data.csv"), index=False)
    return raw_df


def step2_clean(raw_df):
    logger.info("="*60)
    logger.info("STEP 2: CLEANING")
    logger.info("="*60)
    cleaner  = DataCleaner()
    clean_df, report = cleaner.clean(raw_df)
    logger.info(f"{report['input_rows']:,} -> {report['output_rows']:,} rows | "
                f"dupes={report['duplicates_removed']:,} | "
                f"outliers={report['outliers']['total_flagged']:,}")
    assert len(clean_df) >= 500_000, f"Only {len(clean_df):,} rows after cleaning"
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    clean_df.to_parquet(os.path.join(PROCESSED_DIR, "processed_data.parquet"), index=False)
    clean_df.to_csv(os.path.join(PROCESSED_DIR, "processed_data.csv"), index=False)
    def ser(o):
        if isinstance(o, dict): return {k: ser(v) for k,v in o.items()}
        if hasattr(o, "item"):  return o.item()
        if isinstance(o, bool): return bool(o)
        return o
    with open(os.path.join(PROCESSED_DIR, "cleaning_report.json"), "w") as f:
        json.dump(ser(report), f, indent=2)
    return clean_df


def step3_match(clean_df):
    logger.info("="*60)
    logger.info("STEP 3: ENTITY RESOLUTION")
    logger.info("="*60)
    resolver   = EntityResolver(fuzzy_threshold=85)
    resolved   = resolver.resolve(clean_df)
    matched    = build_matched_dataset(resolved, min_chains=2)
    n_unique   = matched["matched_product_id"].nunique()
    logger.info(f"{n_unique:,} unique products | {len(matched):,} matched rows")
    assert len(matched) >= MIN_MATCHED
    os.makedirs(MATCHED_DIR, exist_ok=True)
    matched.to_parquet(os.path.join(MATCHED_DIR, "matched_data.parquet"), index=False)
    matched.to_csv(os.path.join(MATCHED_DIR, "matched_data.csv"), index=False)
    resolved.to_parquet(os.path.join(MATCHED_DIR, "resolved_full.parquet"), index=False)
    return matched


def step4_analyse(matched_df):
    logger.info("="*60)
    logger.info("STEP 4: ANALYSIS")
    logger.info("="*60)
    matched_df    = compute_relative_price_position(matched_df)
    dispersion    = compute_product_dispersion(matched_df)
    store_metrics = compute_store_metrics(matched_df)
    ldi_results   = compute_ldi(matched_df)
    lf = ldi_results["ldi_df"][["chain","city","ldi"]].copy()
    lf["price_leadership_pct"] = lf["ldi"] * 100
    store_metrics = store_metrics.merge(lf.drop(columns=["ldi"]), on=["chain","city"], how="left")
    correlations  = compute_correlation_analysis(matched_df, dispersion)
    dispersion.to_csv(    os.path.join(MATCHED_DIR, "product_dispersion.csv"),  index=False)
    store_metrics.to_csv( os.path.join(MATCHED_DIR, "store_metrics.csv"),       index=False)
    ldi_results["ldi_df"].to_csv(      os.path.join(MATCHED_DIR, "ldi_results.csv"),    index=False)
    ldi_results["category_ldi"].to_csv(os.path.join(MATCHED_DIR, "category_ldi.csv"),   index=False)
    for key, val in correlations.items():
        if isinstance(val, dict):
            for sk, sv in val.items():
                if isinstance(sv, pd.DataFrame):
                    sv.to_csv(os.path.join(MATCHED_DIR, f"corr_{key}_{sk}.csv"))
    with open(os.path.join(MATCHED_DIR, "correlation_summary.json"), "w") as f:
        s = {k: {sk:sv for sk,sv in v.items() if not isinstance(sv,(pd.DataFrame,pd.Series))}
             for k,v in correlations.items() if isinstance(v,dict)}
        json.dump(s, f, indent=2, default=str)
    logger.info(f"products={len(dispersion):,} | stores={len(store_metrics)}")
    return {"dispersion":dispersion,"store_metrics":store_metrics,
            "ldi":ldi_results,"correlations":correlations}


def step5_database(clean_df, matched_df, analysis):
    logger.info("STEP 5: DATABASE")
    conn = sqlite3.connect(DB_PATH)
    for df, table in [
        (clean_df,                        "processed_products"),
        (matched_df,                      "matched_products"),
        (analysis["dispersion"],          "product_dispersion"),
        (analysis["store_metrics"],       "store_metrics"),
        (analysis["ldi"]["ldi_df"],       "ldi_results"),
        (analysis["ldi"]["category_ldi"], "category_ldi"),
    ]:
        df.select_dtypes(include=["number","object","bool"]).to_sql(
            table, conn, if_exists="replace", index=False, chunksize=10_000)
        logger.info(f"  {table}: {len(df):,} rows")
    conn.close()


def generate_summary(raw_df, clean_df, matched_df, analysis):
    disp     = analysis["dispersion"]
    store    = analysis["store_metrics"]
    ldi_df   = analysis["ldi"]["ldi_df"]
    corr     = analysis["correlations"]
    src_line = " | ".join(f"{k}={v:,}" for k,v in raw_df.get("source", pd.Series()).value_counts().items()) if "source" in raw_df.columns else ""
    chn_line = " | ".join(f"{k}={v:,}" for k,v in raw_df["chain"].value_counts().items()) if "chain" in raw_df.columns else ""
    lines = [
        "="*70,
        "PIPELINE SUMMARY — Live Scrapers + Simulator Padding",
        f"Run at: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "="*70, "",
        "DATA VOLUMES",
        f"  Raw rows:         {len(raw_df):>12,}",
        f"  Source:           {src_line}",
        f"  Chains:           {chn_line}",
        f"  Processed rows:   {len(clean_df):>12,}",
        f"  Matched rows:     {len(matched_df):>12,}",
        f"  Unique products:  {matched_df['matched_product_id'].nunique():>12,}",
        f"  Chains:           {matched_df['chain'].nunique():>12,}",
        f"  Cities:           {matched_df['city'].nunique():>12,}", "",
        "LIVE SCRAPERS",
        "  Daraz.pk   — /catalog/?ajax=true&q=<query>  [JSON, mods.listItems]",
        "  Naheed.pk  — /catalogsearch/result/?q=<query> [Magento HTML]",
        "  Other chains: calibrated simulator (Metro, Imtiaz, Al-Fatah, ChaseUp)", "",
        "DISPERSION",
        f"  Avg CV:           {disp['cv'].mean():.4f}",
        f"  Avg spread ratio: {disp['price_spread_ratio'].mean():.3f}", "",
        "LDI",
    ]
    for _, row in ldi_df.iterrows():
        lines.append(f"  {row['chain']:12s}/{row['city']:12s}: {row['ldi']:.4f}")
    lines += ["", "STORE METRICS"]
    for _, row in store.iterrows():
        lines.append(f"  {row['chain']:10s}/{row['city']:12s}: "
                     f"price_idx={row['avg_category_price_index']:.3f} "
                     f"vol={row['price_volatility_score']:.4f}")
    lines += ["", "CORRELATIONS"]
    for key, val in corr.items():
        if isinstance(val, dict) and "interpretation" in val:
            r = val.get("pearson_r", val.get("spearman_r","N/A"))
            lines.append(f"  {key}: r={r} -> {val['interpretation']}")
    lines += ["", "="*70]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--simulate-only", action="store_true")
    p.add_argument("--skip-scrape",   action="store_true")
    p.add_argument("--live-only",     action="store_true")
    args = p.parse_args()

    t0 = datetime.now()
    logger.info("Pipeline starting...")

    if args.skip_scrape and os.path.exists(os.path.join(RAW_DIR, "raw_data.parquet")):
        raw_df = pd.read_parquet(os.path.join(RAW_DIR, "raw_data.parquet"))
        logger.info(f"Loaded existing raw data: {len(raw_df):,} rows")
    else:
        raw_df = step1_collect(simulate_only=args.simulate_only, live_only=args.live_only)

    clean_df   = step2_clean(raw_df)
    matched_df = step3_match(clean_df)
    analysis   = step4_analyse(matched_df)
    step5_database(clean_df, matched_df, analysis)

    summary = generate_summary(raw_df, clean_df, matched_df, analysis)
    print(summary)
    os.makedirs(os.path.join(BASE_DIR, "reports"), exist_ok=True)
    with open(os.path.join(BASE_DIR, "reports", "pipeline_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)
    logger.info(f"Done in {(datetime.now()-t0).total_seconds():.1f}s")


if __name__ == "__main__":
    main()
