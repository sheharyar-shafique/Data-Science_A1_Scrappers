"""
Cleaning & Normalization Pipeline
===================================
Raw -> Processed layer transformation.

Operations:
  1. Schema enforcement
  2. Currency normalization (PKR only)
  3. Brand name standardization
  4. Unit normalization (ml/g/kg/L/unit)
  5. Size extraction via regex
  6. Price-per-unit computation
  7. Missing value handling
  8. Duplicate detection & removal
  9. Outlier detection (Z-score + IQR)
 10. Validation report generation
"""

import re
import logging
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("pipeline.cleaner")

# ─── Brand normalization map ──────────────────────────────────────────────────
BRAND_ALIASES: Dict[str, str] = {
    # Unilever
    "unilever": "Unilever", "HUL": "Unilever", "hindustan unilever": "Unilever",
    # PepsiCo
    "pepsi": "PepsiCo", "pepsico": "PepsiCo", "frito lay": "PepsiCo",
    # Nestle
    "nestle": "Nestle", "nestlé": "Nestle", "nestle pakistan": "Nestle",
    # P&G
    "p&g": "P&G", "procter gamble": "P&G", "procter & gamble": "P&G",
    # National Foods
    "national": "National Foods", "national foods limited": "National Foods",
    # Shan
    "shan foods": "Shan", "shan masala": "Shan",
    # Engro
    "engro foods": "Engro", "olpers": "Engro",
    # Reckitt
    "reckitt benckiser": "Reckitt", "rb": "Reckitt",
    # Colgate
    "colgate palmolive": "Colgate",
    # K&N
    "k&n's": "K&N", "k and n": "K&N",
}

# ─── Unit normalization ───────────────────────────────────────────────────────
UNIT_MAP = {
    "liter": "L", "litre": "L", "liters": "L", "litres": "L", "lt": "L", "ltr": "L",
    "milliliter": "ml", "millilitre": "ml", "milliliters": "ml",
    "ml": "ml", "mls": "ml",
    "kilogram": "kg", "kilograms": "kg", "kgs": "kg",
    "gram": "g", "grams": "g", "gm": "g", "gms": "g", "grm": "g",
    "piece": "unit", "pieces": "unit", "pcs": "unit", "pc": "unit",
    "pack": "unit", "packs": "unit", "sachet": "unit", "sachets": "unit",
    "tablet": "unit", "tablets": "unit", "tab": "unit",
}

# ─── Regex patterns ───────────────────────────────────────────────────────────
SIZE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(ml|mls|milliliter|millilitre|l|liter|litre|lt|ltr|"
    r"g|gm|gms|gram|grams|grm|kg|kilogram|kilograms|kgs|"
    r"unit|piece|pieces|pc|pcs|pack|packs|sachet|sachets|"
    r"tablet|tablets|tab)",
    re.IGNORECASE,
)

PRICE_CLEAN_PATTERN = re.compile(r"[^\d.]")


class DataCleaner:
    """
    Transforms raw scraped DataFrames into clean, normalized records.
    Returns a cleaned DataFrame and a validation report dict.
    """

    REQUIRED_COLS = [
        "chain", "city", "category", "product_name",
        "brand", "raw_price", "currency", "scraped_at",
    ]

    def __init__(self, zscore_threshold: float = 3.5, iqr_multiplier: float = 2.5):
        self.zscore_threshold = zscore_threshold
        self.iqr_multiplier   = iqr_multiplier

    # ── Main entry point ──────────────────────────────────────────────────────

    def clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        report = {"input_rows": len(df)}
        logger.info(f"Cleaning {len(df):,} raw rows...")

        df = df.copy()

        # 1. Schema enforcement
        df = self._enforce_schema(df)
        report["after_schema"] = len(df)

        # 2. Deduplicate
        before_dedup = len(df)
        df = self._deduplicate(df)
        report["duplicates_removed"] = before_dedup - len(df)

        # 3. Normalize text fields
        df = self._normalize_text(df)

        # 4. Clean prices
        df = self._clean_prices(df)

        # 5. Normalize brands
        df = self._normalize_brands(df)

        # 6. Extract size and unit from product name
        df = self._extract_size_unit(df)

        # 7. Normalize units to standard
        df = self._normalize_units(df)

        # 8. Compute price per unit
        df = self._compute_price_per_unit(df)

        # 9. Handle missing values
        missing_before = df.isnull().sum().sum()
        df = self._handle_missing(df)
        report["missing_values_handled"] = missing_before

        # 10. Outlier detection
        df, outlier_report = self._detect_outliers(df)
        report["outliers"] = outlier_report

        # 11. Price sanity checks
        df, sanity_report = self._price_sanity_checks(df)
        report["price_sanity"] = sanity_report

        # 12. Assign brand tier
        df = self._assign_brand_tier(df)

        # 13. Final missing value check
        report["final_rows"]     = len(df)
        report["missing_pct"]    = (df.isnull().sum().sum() / (len(df) * len(df.columns)))
        report["output_rows"]    = len(df)

        # Validation assertion
        missing_pct = df[["price", "product_name", "chain", "city"]].isnull().mean().max()
        if missing_pct > 0.05:
            logger.warning(f"Missing value threshold exceeded: {missing_pct:.2%}")
        report["validation_passed"] = missing_pct <= 0.05

        logger.info(
            f"Cleaning done: {report['input_rows']:,} -> {report['output_rows']:,} rows. "
            f"Dupes={report['duplicates_removed']:,} | "
            f"Outliers={outlier_report['total_flagged']:,}"
        )
        return df, report

    # ── Step implementations ──────────────────────────────────────────────────

    def _enforce_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add missing columns, drop completely empty rows."""
        for col in self.REQUIRED_COLS:
            if col not in df.columns:
                df[col] = None
        df = df.dropna(subset=["product_name"])
        df = df[df["product_name"].str.strip().str.len() > 0]
        return df.reset_index(drop=True)

    def _deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove exact duplicates. Uses row_id if present, else deduplicates on business keys."""
        if "row_id" in df.columns:
            # Prefer row_id-based dedup — keeps all intentional records
            return df.drop_duplicates(subset=["row_id"]).reset_index(drop=True)
        # Fallback: business key dedup (keeps cross-chain/city records separate)
        subset = ["chain", "city", "category", "product_name", "raw_price", "scraped_at"]
        subset = [c for c in subset if c in df.columns]
        return df.drop_duplicates(subset=subset).reset_index(drop=True)

    def _normalize_text(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip whitespace, fix case on string columns."""
        for col in ["product_name", "brand", "category", "city", "chain"]:
            if col in df.columns:
                df[col] = df[col].fillna("").str.strip()
        df["product_name"] = df["product_name"].str.title()
        return df

    def _clean_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse raw_price string -> float, store as 'price'."""
        def parse_price(val):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return np.nan
            if isinstance(val, (int, float)):
                return float(val)
            cleaned = PRICE_CLEAN_PATTERN.sub("", str(val))
            try:
                return float(cleaned)
            except ValueError:
                return np.nan

        df["price"] = df["raw_price"].apply(parse_price)
        df["price"] = df["price"].where(df["price"] > 0)
        return df

    def _normalize_brands(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize brand names to canonical form."""
        def normalize_brand(b):
            if not b:
                return ""
            key = b.lower().strip()
            return BRAND_ALIASES.get(key, b.strip())
        df["brand"] = df["brand"].apply(normalize_brand)
        return df

    def _extract_size_unit(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract size and unit from product name if not already present."""
        def extract(name: str):
            m = SIZE_PATTERN.search(str(name))
            if m:
                return float(m.group(1)), m.group(2).lower()
            return None, None

        if "size" not in df.columns:
            df["size"] = None
        if "unit" not in df.columns:
            df["unit"] = None

        mask = df["size"].isna() | (df["size"].astype(str) == "")
        extracted = df.loc[mask, "product_name"].apply(extract)
        sizes = extracted.apply(lambda x: x[0]).values
        units = extracted.apply(lambda x: x[1]).values
        # Convert to object dtype columns before assignment to avoid dtype conflict
        df["size"] = df["size"].astype(object)
        df["unit"] = df["unit"].astype(object)
        df.loc[mask, "size"] = sizes
        df.loc[mask, "unit"] = units
        return df

    def _normalize_units(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize units and convert L->ml, kg->g for per-unit math."""
        df["unit_std"] = df["unit"].str.lower().str.strip().map(
            lambda u: UNIT_MAP.get(str(u).lower(), str(u)) if u else "unit"
        )
        # Store size in a base unit (ml for volume, g for weight)
        df["size_base"] = df["size"].astype(float, errors="ignore")
        mask_L  = df["unit_std"] == "L"
        mask_kg = df["unit_std"] == "kg"
        df.loc[mask_L,  "size_base"] = df.loc[mask_L,  "size_base"] * 1000  # L -> ml
        df.loc[mask_kg, "size_base"] = df.loc[mask_kg, "size_base"] * 1000  # kg -> g
        df.loc[mask_L,  "unit_std"]  = "ml"
        df.loc[mask_kg, "unit_std"]  = "g"
        return df

    def _compute_price_per_unit(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute price per base unit (PKR per ml/g/unit)."""
        try:
            size = pd.to_numeric(df["size_base"], errors="coerce")
            df["price_per_unit"] = np.where(
                (size > 0) & df["price"].notna(),
                df["price"] / size,
                np.nan,
            )
        except Exception:
            df["price_per_unit"] = np.nan
        return df

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill or drop missing values based on column importance."""
        df["brand"]       = df["brand"].replace("", "Unknown")
        df["category"]    = df["category"].replace("", "uncategorized")
        df["unit_std"]    = df["unit_std"].fillna("unit")
        # Drop rows with missing price (critical field)
        df = df.dropna(subset=["price"])
        return df.reset_index(drop=True)

    def _detect_outliers(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Flag outliers using both Z-score and IQR, but keep them (flagged)."""
        df["is_price_outlier"] = False
        total_flagged = 0

        for (chain, city, cat), grp in df.groupby(["chain", "city", "category"]):
            prices = grp["price"].dropna()
            if len(prices) < 4:
                continue

            # Z-score
            mean, std = prices.mean(), prices.std()
            if std > 0:
                zscores = ((prices - mean) / std).abs()
                z_mask  = zscores > self.zscore_threshold
                df.loc[z_mask[z_mask].index, "is_price_outlier"] = True

            # IQR
            q1, q3   = prices.quantile(0.25), prices.quantile(0.75)
            iqr      = q3 - q1
            iqr_mask = (prices < q1 - self.iqr_multiplier * iqr) | \
                       (prices > q3 + self.iqr_multiplier * iqr)
            df.loc[iqr_mask[iqr_mask].index, "is_price_outlier"] = True

        total_flagged = df["is_price_outlier"].sum()
        return df, {"total_flagged": int(total_flagged),
                    "pct_flagged": float(total_flagged / len(df) * 100)}

    def _price_sanity_checks(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Remove economically impossible prices."""
        before = len(df)
        # Price must be > 1 PKR and < 1,000,000 PKR
        df["price_sane"] = (df["price"] > 1) & (df["price"] < 1_000_000)
        removed = int((~df["price_sane"]).sum())
        df = df[df["price_sane"]].drop(columns=["price_sane"]).reset_index(drop=True)
        return df, {"rows_removed": removed, "before": before, "after": len(df)}

    def _assign_brand_tier(self, df: pd.DataFrame) -> pd.DataFrame:
        """Tag premium vs economy brands."""
        from config.config import PREMIUM_BRANDS, ECONOMY_BRANDS
        def tier(brand):
            if brand in PREMIUM_BRANDS:
                return "premium"
            if brand in ECONOMY_BRANDS:
                return "economy"
            return "mid"
        df["brand_tier"] = df["brand"].apply(tier)
        return df
