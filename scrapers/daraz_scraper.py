"""
Daraz.pk Scraper
================
Working scraper based on confirmed API structure:
  - Endpoint: GET /catalog/?ajax=true&q=<query>&page=<n>
  - Products at: response["mods"]["listItems"]
  - 40 products per page
  - Pagination: pages 1..N until listItems is empty
  - Fields: name, price, priceShow, originalPriceShow, brandName,
            sellerName, location, ratingScore, review, itemId, itemUrl

Search strategy: query-based scraping across 30+ grocery keywords
covering all major FMCG categories available on Daraz Pakistan.
"""

import re
import time
import random
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

from scrapers.base_scraper import BaseScraper, ScrapingError

logger = logging.getLogger("scrapers.daraz")

# ── Grocery search queries ─────────────────────────────────────────────────────
# Each query targets a different product segment.
# Daraz caps at ~page 25 per query = ~1000 products per query.
DARAZ_QUERIES = [
    # Beverages
    ("pepsi",              "beverages"),
    ("coca cola",          "beverages"),
    ("7up sprite",         "beverages"),
    ("nestle water",       "beverages"),
    ("energy drink",       "beverages"),
    ("juice drink",        "beverages"),
    ("tapal tea",          "beverages"),
    ("lipton tea",         "beverages"),
    ("nescafe coffee",     "beverages"),
    ("rooh afza",          "beverages"),
    # Dairy
    ("nestle milkpak",     "dairy"),
    ("olpers milk",        "dairy"),
    ("haleeb milk",        "dairy"),
    ("butter dairy",       "dairy"),
    ("yogurt dahi",        "dairy"),
    ("cream dairy",        "dairy"),
    # Snacks & Biscuits
    ("lays chips",         "snacks"),
    ("biscuits cookies",   "snacks"),
    ("oreo biscuit",       "snacks"),
    ("peek freans",        "snacks"),
    ("chocolate candy",    "snacks"),
    ("kurkure snacks",     "snacks"),
    ("pringles chips",     "snacks"),
    # Household & Cleaning
    ("surf excel detergent",  "household"),
    ("ariel washing powder",  "household"),
    ("dettol disinfectant",   "household"),
    ("harpic cleaner",        "household"),
    ("vim dishwash",          "household"),
    ("comfort fabric softener","household"),
    # Personal Care
    ("head shoulders shampoo", "personal-care"),
    ("pantene shampoo",        "personal-care"),
    ("colgate toothpaste",     "personal-care"),
    ("sensodyne toothpaste",   "personal-care"),
    ("vaseline lotion",        "personal-care"),
    ("nivea cream",            "personal-care"),
    ("lifebuoy soap",          "personal-care"),
    ("always pads",            "personal-care"),
    # Baby
    ("pampers diapers",   "baby"),
    ("huggies diapers",   "baby"),
    ("cerelac baby food", "baby"),
    ("johnson baby",      "baby"),
    # Cooking & Grocery
    ("cooking oil ghee",  "cooking-oils"),
    ("dalda ghee",        "cooking-oils"),
    ("shan masala spice", "spices"),
    ("national masala",   "spices"),
    ("knorr seasoning",   "spices"),
    ("basmati rice",      "rice-pulses"),
    ("atta flour wheat",  "rice-pulses"),
    ("lentils dal",       "rice-pulses"),
    # Breakfast
    ("kelloggs cornflakes", "breakfast"),
    ("quaker oats",         "breakfast"),
    ("nestle milo",         "breakfast"),
    # Frozen
    ("kn chicken nuggets",  "frozen"),
    ("walls ice cream",     "frozen"),
    # Health
    ("ensure nutrition",    "health"),
    ("centrum vitamins",    "health"),
    ("glucon energy",       "health"),
    # Condiments
    ("ketchup sauce",       "spices"),
    ("shezan ketchup",      "spices"),
]

# Price cleanup regex
PRICE_RE = re.compile(r"[\d,]+")


def parse_price(price_val) -> Optional[float]:
    """Parse Daraz price — comes as int (1195) or string ('Rs. 1,195')."""
    if price_val is None:
        return None
    if isinstance(price_val, (int, float)):
        return float(price_val) if price_val > 0 else None
    m = PRICE_RE.search(str(price_val).replace(",", ""))
    return float(m.group()) if m else None


class DarazScraper(BaseScraper):
    """
    Daraz.pk grocery product scraper.

    Uses search API: GET /catalog/?ajax=true&q=<query>&page=<n>
    Products are at response["mods"]["listItems"].

    Rate limiting: 1.2–2.0s between requests (randomized).
    Stops pagination when page returns 0 items or after max_pages.
    """

    BASE_URL = "https://www.daraz.pk"
    SEARCH_URL = "https://www.daraz.pk/catalog/"

    def __init__(
        self,
        city: str = "Karachi",
        max_pages_per_query: int = 25,
        log_dir: str = "logs",
    ):
        super().__init__(
            chain_id="daraz",
            base_url=self.BASE_URL,
            city=city,
            rate_limit_sec=1.4,
            retry_max=3,
            retry_backoff=2.0,
            log_dir=log_dir,
        )
        self.max_pages = max_pages_per_query
        # Extra headers Daraz expects
        self.session.headers.update({
            "Referer": "https://www.daraz.pk/",
            "X-Requested-With": "XMLHttpRequest",
        })

    def scrape_query(self, query: str, category: str) -> List[Dict[str, Any]]:
        """Scrape all pages for a single search query."""
        products = []
        seen_ids = set()

        self.logger.info(f"Query: '{query}' | category={category}")

        for page in range(1, self.max_pages + 1):
            try:
                resp = self.get(
                    self.SEARCH_URL,
                    params={"ajax": "true", "q": query, "page": page},
                )
                data = resp.json()
                items = data.get("mods", {}).get("listItems", [])

                if not items:
                    self.logger.debug(f"  Page {page}: empty — stopping")
                    break

                new_count = 0
                for item in items:
                    item_id = str(item.get("itemId", ""))
                    if item_id and item_id in seen_ids:
                        continue
                    seen_ids.add(item_id)

                    record = self._parse_item(item, query, category)
                    if record:
                        products.append(record)
                        new_count += 1

                self.stats["products_found"] += new_count
                self.logger.debug(f"  Page {page}: +{new_count} products (total: {len(products)})")

                # Stop if we got significantly fewer than 40 (last page)
                if len(items) < 35:
                    self.logger.debug(f"  Page {page}: only {len(items)} items — likely last page")
                    break

            except ScrapingError as e:
                self.logger.warning(f"  Page {page} failed: {e}")
                break
            except Exception as e:
                self.logger.warning(f"  Page {page} parse error: {e}")
                break

        self.logger.info(f"  Query '{query}': {len(products)} products scraped")
        return products

    def _parse_item(self, item: dict, query: str, category: str) -> Optional[Dict[str, Any]]:
        """Parse a single Daraz listItem into our schema."""
        try:
            name = item.get("name", "").strip()
            if not name:
                return None

            price     = parse_price(item.get("price"))
            orig_price = parse_price(item.get("originalPriceShow") or item.get("originalPrice"))

            if price is None:
                return None

            return {
                "chain":            "daraz",
                "city":             self.city,
                "category":         category,
                "product_name":     name,
                "brand":            item.get("brandName", ""),
                "seller":           item.get("sellerName", ""),
                "raw_price":        price,
                "original_price":   orig_price,
                "on_promotion":     orig_price is not None and orig_price > price,
                "sale_price":       price if (orig_price and orig_price > price) else None,
                "rating":           item.get("ratingScore", ""),
                "review_count":     item.get("review", ""),
                "location":         item.get("location", ""),
                "item_id":          str(item.get("itemId", "")),
                "item_url":         "https:" + item.get("itemUrl", "") if item.get("itemUrl", "").startswith("//") else item.get("itemUrl", ""),
                "search_query":     query,
                "currency":         "PKR",
                "scraped_at":       datetime.utcnow().isoformat(),
                "source":           "live",
            }
        except Exception as e:
            self.logger.debug(f"Parse error on item: {e}")
            return None

    def scrape_category(self, category: str) -> List[Dict[str, Any]]:
        """Scrape all queries that belong to a given category."""
        cat_queries = [(q, c) for q, c in DARAZ_QUERIES if c == category]
        products = []
        for query, cat in cat_queries:
            products.extend(self.scrape_query(query, cat))
        return products

    def scrape_all(self) -> List[Dict[str, Any]]:
        """Scrape all queries across all categories."""
        all_products = []
        total_queries = len(DARAZ_QUERIES)

        self.logger.info(f"Starting Daraz full scrape | {total_queries} queries | city={self.city}")

        for i, (query, category) in enumerate(DARAZ_QUERIES, 1):
            self.logger.info(f"[{i}/{total_queries}] {query}")
            records = self.scrape_query(query, category)
            all_products.extend(records)
            self.logger.info(f"  Running total: {len(all_products):,}")

            # Slightly longer pause every 10 queries to be polite
            if i % 10 == 0:
                pause = random.uniform(3, 6)
                self.logger.info(f"  Pausing {pause:.1f}s after {i} queries...")
                time.sleep(pause)

        self.log_summary()
        self.logger.info(f"Daraz scrape complete: {len(all_products):,} products")
        return all_products
