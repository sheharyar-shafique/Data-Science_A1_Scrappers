"""
Pipeline Configuration
======================
Central config for all pipeline parameters.
"""

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR         = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR   = os.path.join(BASE_DIR, "data", "processed")
MATCHED_DIR     = os.path.join(BASE_DIR, "data", "matched")
LOG_DIR         = os.path.join(BASE_DIR, "logs")
REPORT_DIR      = os.path.join(BASE_DIR, "reports")
DB_PATH         = os.path.join(BASE_DIR, "data", "supermarket.db")

# ─── Scraping ─────────────────────────────────────────────────────────────────
RETRY_MAX       = 3
RETRY_BACKOFF   = 2.0          # seconds, doubled each retry
RATE_LIMIT_SEC  = 1.5          # min seconds between requests
REQUEST_TIMEOUT = 15

# ─── Target chains & cities ───────────────────────────────────────────────────
CHAINS = {
    "metro": {
        "display_name": "Metro Cash & Carry",
        "cities": ["Karachi", "Lahore", "Islamabad", "Faisalabad"],
        "base_url": "https://www.metro.pk",
    },
    "imtiaz": {
        "display_name": "Imtiaz Super Store",
        "cities": ["Karachi", "Lahore"],
        "base_url": "https://www.imtiaz.com.pk",
    },
    "alfatah": {
        "display_name": "Al-Fatah",
        "cities": ["Lahore", "Faisalabad"],
        "base_url": "https://www.alfatah.com.pk",
    },
    "chaseup": {
        "display_name": "Chase Up",
        "cities": ["Karachi", "Islamabad"],
        "base_url": "https://chaseup.pk",
    },
    "naheed": {
        "display_name": "Naheed Super Market",
        "cities": ["Karachi", "Lahore"],
        "base_url": "https://www.naheed.pk",
    },
}

# ─── Data generation ──────────────────────────────────────────────────────────
TARGET_ROWS     = 550_000      # > 500k with headroom
SEED            = 42

# ─── Validation thresholds ────────────────────────────────────────────────────
MAX_MISSING_PCT = 0.05         # 5%
ZSCORE_OUTLIER  = 3.5
IQR_MULTIPLIER  = 2.5

# ─── Entity resolution ────────────────────────────────────────────────────────
FUZZY_THRESHOLD = 85           # fuzzywuzzy token_sort_ratio
MIN_MATCHED     = 10_000

# ─── Brand tiers ─────────────────────────────────────────────────────────────
PREMIUM_BRANDS = {
    "Nestle", "Unilever", "P&G", "Reckitt", "Coca-Cola", "PepsiCo",
    "Walls", "Olpers", "Engro", "Shan", "National Foods", "Knorr",
    "Tapal", "Lipton", "Surf Excel", "Ariel", "Pampers", "Always",
}
ECONOMY_BRANDS = {
    "Lala", "Gourmet", "Shezan", "Shangrila", "Guard", "Unity",
    "Rafhan", "Kolson", "Peek Freans", "Bisconni", "Candyland",
    "Fauji", "Chaman", "Daily", "Super Asia",
}
