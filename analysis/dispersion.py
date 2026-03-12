"""
Price Dispersion & Market Structure Analysis
============================================
All metrics from sections 3.1 → 3.4 of the assignment spec.

Sections:
  3.1  Product-level dispersion metrics
  3.2  Store-level aggregated metrics
  3.3  Leader Dominance Index (LDI)
  3.4  Correlation & competition analysis
"""

import logging
from typing import Dict, Any

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("analysis.dispersion")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.1  PRODUCT-LEVEL PRICE DISPERSION METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_product_dispersion(matched_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each matched product, compute dispersion across all stores/cities.

    Returns DataFrame with one row per matched_product_id containing:
      mean_price, median_price, std_price, cv, price_range, iqr,
      price_spread_ratio, n_observations, n_chains
    """
    logger.info("Computing product-level dispersion metrics...")

    records = []
    for prod_id, grp in matched_df.groupby("matched_product_id"):
        prices = grp["price"].dropna()
        if len(prices) < 2:
            continue

        mean_p   = prices.mean()
        med_p    = prices.median()
        std_p    = prices.std()
        cv       = (std_p / mean_p) if mean_p > 0 else np.nan
        p_range  = prices.max() - prices.min()
        q1, q3   = prices.quantile(0.25), prices.quantile(0.75)
        iqr      = q3 - q1
        spread   = (prices.max() / prices.min()) if prices.min() > 0 else np.nan

        records.append({
            "matched_product_id": prod_id,
            "product_name":       grp["product_name"].iloc[0],
            "brand":              grp["brand"].iloc[0],
            "category":           grp["category"].iloc[0],
            "brand_tier":         grp["brand_tier"].iloc[0] if "brand_tier" in grp.columns else "mid",
            "n_observations":     len(prices),
            "n_chains":           grp["chain"].nunique(),
            "mean_price":         round(mean_p, 2),
            "median_price":       round(med_p, 2),
            "std_price":          round(std_p, 2),
            "cv":                 round(cv, 4),
            "price_range":        round(p_range, 2),
            "iqr":                round(iqr, 2),
            "price_spread_ratio": round(spread, 4),
            "min_price":          round(prices.min(), 2),
            "max_price":          round(prices.max(), 2),
        })

    result = pd.DataFrame(records)
    logger.info(f"Product dispersion computed for {len(result):,} products")
    return result


def compute_relative_price_position(matched_df: pd.DataFrame) -> pd.DataFrame:
    """
    Relative Price Position Index = store_price / category_mean_price
    Added as column to matched_df.
    """
    cat_mean = matched_df.groupby("category")["price"].transform("mean")
    matched_df = matched_df.copy()
    matched_df["category_mean_price"]     = cat_mean
    matched_df["relative_price_position"] = matched_df["price"] / cat_mean
    return matched_df


# ═══════════════════════════════════════════════════════════════════════════════
# 3.2  STORE-LEVEL AGGREGATED METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_store_metrics(matched_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per (chain, city):
      avg_category_price_index, median_price_deviation,
      price_volatility_score (avg CV across products), price leadership frequency
    """
    logger.info("Computing store-level metrics...")

    # Need relative_price_position
    if "relative_price_position" not in matched_df.columns:
        matched_df = compute_relative_price_position(matched_df)

    # Per-product CV for each chain-city (product-level, then average)
    prod_cv = (
        matched_df.groupby(["chain", "city", "matched_product_id"])["price"]
        .agg(lambda x: x.std() / x.mean() if x.mean() > 0 else np.nan)
        .reset_index(name="product_cv")
    )
    volatility = prod_cv.groupby(["chain", "city"])["product_cv"].mean().reset_index(
        name="price_volatility_score"
    )

    # Avg relative price position (category price index)
    price_index = (
        matched_df.groupby(["chain", "city"])["relative_price_position"]
        .mean()
        .reset_index(name="avg_category_price_index")
    )

    # Median price deviation from market average (absolute)
    market_avg = matched_df.groupby("matched_product_id")["price"].mean().to_dict()
    matched_df["price_dev"] = matched_df.apply(
        lambda r: abs(r["price"] - market_avg.get(r["matched_product_id"], r["price"])),
        axis=1,
    )
    med_dev = (
        matched_df.groupby(["chain", "city"])["price_dev"]
        .median()
        .reset_index(name="median_price_deviation")
    )

    # Price leadership frequency (computed in LDI section, merge later)
    result = price_index.merge(med_dev, on=["chain", "city"], how="left")
    result = result.merge(volatility, on=["chain", "city"], how="left")

    logger.info(f"Store metrics: {len(result)} store-city pairs")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 3.3  LEADER DOMINANCE INDEX
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ldi(matched_df: pd.DataFrame) -> Dict[str, Any]:
    """
    LDI_store = (products where store has lowest price) / (total matched products)

    Returns:
      - ldi_df:         DataFrame of (chain, city, ldi, weighted_ldi)
      - category_ldi:   DataFrame of (chain, city, category, category_ldi)
      - lowest_price:   Long-form DataFrame showing which chain is cheapest per product
    """
    logger.info("Computing Leader Dominance Index...")

    # For each matched product, find which chain-city has the lowest price
    idx = matched_df.groupby("matched_product_id")["price"].idxmin()
    leaders = matched_df.loc[idx, ["matched_product_id", "chain", "city", "category", "price"]].copy()
    leaders = leaders.rename(columns={"price": "lowest_price"})

    total_products = matched_df["matched_product_id"].nunique()

    # Basic LDI
    leader_counts = leaders.groupby(["chain", "city"]).size().reset_index(name="n_lowest")
    leader_counts["ldi"] = leader_counts["n_lowest"] / total_products

    # Weighted LDI (by category size — more products in category = more weight)
    cat_weights = matched_df.groupby("category")["matched_product_id"].nunique()
    cat_weights = (cat_weights / cat_weights.sum()).to_dict()  # normalized weights

    leaders["cat_weight"] = leaders["category"].map(cat_weights).fillna(1 / len(cat_weights))
    weighted = leaders.groupby(["chain", "city"])["cat_weight"].sum().reset_index(name="weighted_ldi")

    ldi_df = leader_counts.merge(weighted, on=["chain", "city"], how="left")
    ldi_df = ldi_df.sort_values("ldi", ascending=False).round(4)

    # Category-wise LDI
    cat_total = matched_df.groupby("category")["matched_product_id"].nunique().to_dict()
    cat_leaders = leaders.groupby(["chain", "city", "category"]).size().reset_index(name="n_cat_lowest")
    cat_leaders["cat_total"] = cat_leaders["category"].map(cat_total)
    cat_leaders["category_ldi"] = cat_leaders["n_cat_lowest"] / cat_leaders["cat_total"]
    cat_leaders = cat_leaders.sort_values(["category", "category_ldi"], ascending=[True, False])

    # Price leadership frequency for store metrics
    leader_counts["price_leadership_pct"] = leader_counts["ldi"] * 100

    logger.info(f"LDI computed | Market leader: {ldi_df.iloc[0]['chain']} ({ldi_df.iloc[0]['ldi']:.3f})")
    return {
        "ldi_df":       ldi_df,
        "category_ldi": cat_leaders,
        "leaders":      leaders,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3.4  CORRELATION & COMPETITION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_correlation_analysis(
    matched_df: pd.DataFrame,
    dispersion_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Computes all required correlations:
      a) Product size vs price dispersion (CV)
      b) N competitors vs price spread
      c) Brand tier vs price volatility
      d) City-wise price correlation matrix (Pearson + Spearman)
      e) Cross-store price synchronization score
    """
    logger.info("Computing correlation analyses...")
    results = {}

    # ── a) Size vs Price Dispersion ───────────────────────────────────────────
    size_cv = dispersion_df[["matched_product_id", "cv"]].merge(
        matched_df[["matched_product_id", "size_base"]].drop_duplicates("matched_product_id"),
        on="matched_product_id", how="left",
    ).dropna(subset=["size_base", "cv"])

    if len(size_cv) > 10:
        r_size, p_size = stats.pearsonr(size_cv["size_base"], size_cv["cv"])
        r_size_sp, p_size_sp = stats.spearmanr(size_cv["size_base"], size_cv["cv"])
        results["size_vs_dispersion"] = {
            "pearson_r":  round(r_size, 4),
            "pearson_p":  round(p_size, 6),
            "spearman_r": round(r_size_sp, 4),
            "spearman_p": round(p_size_sp, 6),
            "n":          len(size_cv),
            "interpretation": _interpret_correlation(r_size),
        }
        logger.info(f"  Size vs CV: r={r_size:.4f} (p={p_size:.4f})")

    # ── b) N Competitors vs Price Spread ─────────────────────────────────────
    comp_spread = dispersion_df[["matched_product_id", "n_chains", "price_spread_ratio"]].dropna()
    if len(comp_spread) > 10:
        r_comp, p_comp = stats.pearsonr(comp_spread["n_chains"], comp_spread["price_spread_ratio"])
        r_comp_sp, _ = stats.spearmanr(comp_spread["n_chains"], comp_spread["price_spread_ratio"])
        results["competition_vs_spread"] = {
            "pearson_r":  round(r_comp, 4),
            "pearson_p":  round(p_comp, 6),
            "spearman_r": round(r_comp_sp, 4),
            "n":          len(comp_spread),
            "interpretation": _interpret_correlation(r_comp),
        }
        logger.info(f"  N competitors vs spread: r={r_comp:.4f}")

    # ── c) Brand Tier vs Price Volatility ─────────────────────────────────────
    tier_map = {"premium": 2, "mid": 1, "economy": 0}
    tier_cv = dispersion_df[["matched_product_id", "cv", "brand_tier"]].dropna()
    tier_cv["tier_num"] = tier_cv["brand_tier"].map(tier_map)
    tier_cv = tier_cv.dropna(subset=["tier_num"])

    if len(tier_cv) > 10:
        r_tier, p_tier = stats.spearmanr(tier_cv["tier_num"], tier_cv["cv"])
        results["brand_tier_vs_volatility"] = {
            "spearman_r": round(r_tier, 4),
            "spearman_p": round(p_tier, 6),
            "tier_avg_cv": tier_cv.groupby("brand_tier")["cv"].mean().round(4).to_dict(),
            "n":           len(tier_cv),
            "interpretation": _interpret_correlation(r_tier),
        }
        logger.info(f"  Brand tier vs CV: rho={r_tier:.4f}")

    # ── d) City-wise price correlation matrix ─────────────────────────────────
    pivot = matched_df.pivot_table(
        index="matched_product_id", columns="city", values="price", aggfunc="mean"
    ).dropna(thresh=2)

    if pivot.shape[1] >= 2:
        pearson_mat  = pivot.corr(method="pearson").round(4)
        spearman_mat = pivot.corr(method="spearman").round(4)
        results["city_price_correlation"] = {
            "pearson":  pearson_mat,
            "spearman": spearman_mat,
            "cities":   list(pivot.columns),
        }
        logger.info(f"  City correlation matrix: {pivot.shape[1]} cities")

    # ── e) Cross-store price synchronization ──────────────────────────────────
    chain_pivot = matched_df.pivot_table(
        index="matched_product_id", columns="chain", values="price", aggfunc="mean"
    ).dropna(thresh=2)

    if chain_pivot.shape[1] >= 2:
        sync_matrix = chain_pivot.corr(method="pearson").round(4)
        # Overall sync score = mean of all off-diagonal correlations
        sync_vals = []
        for i in range(len(sync_matrix.columns)):
            for j in range(i+1, len(sync_matrix.columns)):
                v = sync_matrix.iloc[i, j]
                if not np.isnan(v):
                    sync_vals.append(v)
        sync_score = np.mean(sync_vals) if sync_vals else np.nan
        results["cross_store_sync"] = {
            "sync_matrix":  sync_matrix,
            "sync_score":   round(sync_score, 4),
            "chains":       list(chain_pivot.columns),
            "interpretation": (
                "High synchronization (prices move together)"
                if sync_score > 0.8 else
                "Moderate synchronization" if sync_score > 0.5 else
                "Low synchronization (independent pricing)"
            ),
        }
        logger.info(f"  Cross-store sync score: {sync_score:.4f}")

    return results


def _interpret_correlation(r: float) -> str:
    ar = abs(r)
    direction = "positive" if r > 0 else "negative"
    if ar >= 0.7:   strength = "strong"
    elif ar >= 0.4: strength = "moderate"
    elif ar >= 0.2: strength = "weak"
    else:           strength = "negligible"
    return f"{strength} {direction} correlation"
