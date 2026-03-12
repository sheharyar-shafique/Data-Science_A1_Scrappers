"""
Naheed.pk Scraper
=================
Strategy: search-based HTML scraping
Endpoint: /catalogsearch/result/?q=<query>
Products: .product-item-info elements
Pagination: NOT working server-side (returns same page).
            Compensate with broad keyword coverage.

Confirmed working in probe:
  - 64 products per search on "pepsi"
  - 828 total results on "shampoo" (but only 32 shown, no working pagination)
  - Real prices: Rs. 93, Rs. 228, etc.
  - Product names with sizes: "Pepsi Pet 500ml", "Tresemme...650ml"
"""

import re
import time
import random
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger("scrapers.naheed")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,*/*;q=0.9",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.naheed.pk/",
}

# Wide keyword coverage — each query returns up to 32 unique products
# Since pagination is broken, we maximise unique products via keyword diversity
NAHEED_QUERIES = [
    # Beverages
    ("pepsi",               "beverages"),
    ("coca cola",           "beverages"),
    ("7up",                 "beverages"),
    ("sprite",              "beverages"),
    ("nestle pure life",    "beverages"),
    ("aquafina water",      "beverages"),
    ("tapal tea",           "beverages"),
    ("lipton tea",          "beverages"),
    ("nescafe",             "beverages"),
    ("green tea",           "beverages"),
    ("rooh afza",           "beverages"),
    ("tang juice",          "beverages"),
    ("minute maid",         "beverages"),
    ("red bull",            "beverages"),
    ("sting energy",        "beverages"),
    ("mountain dew",        "beverages"),
    ("fanta",               "beverages"),
    # Dairy
    ("olpers milk",         "dairy"),
    ("nestle milkpak",      "dairy"),
    ("haleeb milk",         "dairy"),
    ("good milk",           "dairy"),
    ("nurpur butter",       "dairy"),
    ("adams butter",        "dairy"),
    ("yogurt",              "dairy"),
    ("cream",               "dairy"),
    ("cheese",              "dairy"),
    # Snacks
    ("lays chips",          "snacks"),
    ("kurkure",             "snacks"),
    ("pringles",            "snacks"),
    ("oreo",                "snacks"),
    ("peek freans",         "snacks"),
    ("biscuits",            "snacks"),
    ("digestive biscuits",  "snacks"),
    ("chocolate",           "snacks"),
    ("dairy milk",          "snacks"),
    ("kitkat",              "snacks"),
    ("twix",                "snacks"),
    ("candies",             "snacks"),
    ("wafers",              "snacks"),
    # Household
    ("surf excel",          "household"),
    ("ariel",               "household"),
    ("harpic",              "household"),
    ("dettol disinfectant", "household"),
    ("vim",                 "household"),
    ("comfort softener",    "household"),
    ("toilet cleaner",      "household"),
    ("dishwash",            "household"),
    ("bleach",              "household"),
    ("floor cleaner",       "household"),
    # Personal care
    ("shampoo",             "personal-care"),
    ("head shoulders",      "personal-care"),
    ("pantene",             "personal-care"),
    ("dove shampoo",        "personal-care"),
    ("colgate",             "personal-care"),
    ("sensodyne",           "personal-care"),
    ("oral b",              "personal-care"),
    ("vaseline",            "personal-care"),
    ("nivea",               "personal-care"),
    ("dettol soap",         "personal-care"),
    ("lifebuoy",            "personal-care"),
    ("lux soap",            "personal-care"),
    ("always",              "personal-care"),
    ("gillette",            "personal-care"),
    ("deodorant",           "personal-care"),
    ("sunscreen",           "personal-care"),
    # Baby
    ("pampers",             "baby"),
    ("huggies",             "baby"),
    ("cerelac",             "baby"),
    ("nestle nan",          "baby"),
    ("johnson baby",        "baby"),
    ("baby wipes",          "baby"),
    # Cooking
    ("cooking oil",         "cooking-oils"),
    ("sunflower oil",       "cooking-oils"),
    ("dalda ghee",          "cooking-oils"),
    ("habib ghee",          "cooking-oils"),
    ("shan masala",         "spices"),
    ("national masala",     "spices"),
    ("knorr",               "spices"),
    ("national ketchup",    "spices"),
    ("shezan",              "spices"),
    ("vinegar",             "spices"),
    # Grains
    ("basmati rice",        "rice-pulses"),
    ("sella rice",          "rice-pulses"),
    ("atta flour",          "rice-pulses"),
    ("chakki atta",         "rice-pulses"),
    ("sugar",               "rice-pulses"),
    ("lentils",             "rice-pulses"),
    ("chickpeas",           "rice-pulses"),
    # Breakfast
    ("kelloggs",            "breakfast"),
    ("quaker oats",         "breakfast"),
    ("milo",                "breakfast"),
    ("horlicks",            "breakfast"),
    ("cereal",              "breakfast"),
    # Frozen
    ("ice cream",           "frozen"),
    ("walls",               "frozen"),
    ("k&n chicken",         "frozen"),
    ("frozen food",         "frozen"),
    # Health
    ("ensure",              "health"),
    ("vitamin c",           "health"),
    ("centrum",             "health"),
    ("protein powder",      "health"),
    # Condiments
    ("mayonnaise",          "condiments"),
    ("mustard",             "condiments"),
    ("soy sauce",           "condiments"),
    ("chilli sauce",        "condiments"),
]

PRICE_RE = re.compile(r"[\d,]+")


def parse_price(text: str) -> Optional[float]:
    if not text:
        return None
    clean = text.replace(",", "").replace("Rs.", "").strip()
    m = PRICE_RE.search(clean)
    return float(m.group()) if m else None


class NaheedScraper:
    """
    Naheed.pk HTML scraper.
    Uses search endpoint: /catalogsearch/result/?q=<query>
    Parses .product-item-info elements for name and price.
    """

    BASE_URL = "https://www.naheed.pk"
    SEARCH_URL = "https://www.naheed.pk/catalogsearch/result/"

    def __init__(self, city: str = "Karachi", rate_limit: float = 1.5, log_dir: str = "logs"):
        self.city       = city
        self.rate_limit = rate_limit
        self.log_dir    = log_dir
        self._last_req  = 0.0
        self.stats      = {"requests": 0, "products": 0, "errors": 0}

        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    def _throttle(self):
        wait = self.rate_limit - (time.time() - self._last_req)
        if wait > 0:
            time.sleep(wait + random.uniform(0, 0.4))
        self._last_req = time.time()

    def _get(self, url: str, params: dict = None) -> Optional[requests.Response]:
        self._throttle()
        self.stats["requests"] += 1
        for attempt in range(1, 4):
            try:
                r = self.session.get(url, params=params, timeout=15)
                r.raise_for_status()
                return r
            except Exception as e:
                self.stats["errors"] += 1
                wait = 2 ** attempt
                logger.warning(f"Attempt {attempt} failed ({e}). Waiting {wait}s")
                time.sleep(wait)
        return None

    def _parse_products(self, html: str, query: str, category: str) -> List[Dict[str, Any]]:
        """Parse Naheed search results HTML."""
        soup    = BeautifulSoup(html, "html.parser")
        records = []

        # Each product is a .product-item-info inside li.item.product.product-item
        items = soup.select("li.item.product.product-item .product-item-info")
        if not items:
            # fallback selector
            items = soup.select(".product-item-info")

        seen = set()
        for item in items:
            try:
                # Product name
                name_el = item.select_one(".product-item-name a, .product-item-link")
                name    = name_el.get_text(strip=True) if name_el else ""
                if not name or name in seen:
                    continue
                seen.add(name)

                # URL
                url = name_el.get("href", "") if name_el else ""

                # Prices — Naheed shows special price and regular price
                special_el  = item.select_one(".special-price .price, .price-box .price")
                regular_el  = item.select_one(".old-price .price, .regular-price .price")
                all_prices  = item.select(".price")

                special_price = parse_price(special_el.get_text() if special_el else "")
                regular_price = parse_price(regular_el.get_text() if regular_el else "")

                # If no special/regular distinction, just take first price
                if special_price is None and all_prices:
                    special_price = parse_price(all_prices[0].get_text())
                if regular_price is None and len(all_prices) > 1:
                    regular_price = parse_price(all_prices[1].get_text())

                price = special_price or regular_price
                if price is None:
                    continue

                # Discount badge
                badge_el    = item.select_one(".discount-badge, [class*='discount'], [class*='percent']")
                discount    = badge_el.get_text(strip=True) if badge_el else ""

                records.append({
                    "chain":          "naheed",
                    "city":           self.city,
                    "category":       category,
                    "product_name":   name,
                    "brand":          "",  # not directly shown on card
                    "raw_price":      price,
                    "original_price": regular_price,
                    "sale_price":     special_price if regular_price and special_price and special_price < regular_price else None,
                    "on_promotion":   bool(regular_price and special_price and special_price < regular_price),
                    "discount_label": discount,
                    "item_url":       url,
                    "search_query":   query,
                    "currency":       "PKR",
                    "scraped_at":     datetime.utcnow().isoformat(),
                    "source":         "live",
                })
            except Exception as e:
                logger.debug(f"Parse error on item: {e}")
                continue

        return records

    def scrape_query(self, query: str, category: str) -> List[Dict[str, Any]]:
        logger.info(f"Naheed query: '{query}' [{category}]")
        r = self._get(self.SEARCH_URL, params={"q": query})
        if not r:
            return []
        products = self._parse_products(r.text, query, category)
        self.stats["products"] += len(products)
        logger.info(f"  → {len(products)} products")
        return products

    def scrape_all(self) -> List[Dict[str, Any]]:
        all_products = []
        total        = len(NAHEED_QUERIES)
        logger.info(f"Naheed scrape start | {total} queries | city={self.city}")

        for i, (query, category) in enumerate(NAHEED_QUERIES, 1):
            logger.info(f"[{i}/{total}] {query}")
            records = self.scrape_query(query, category)
            all_products.extend(records)
            logger.info(f"  Running total: {len(all_products):,}")

            if i % 15 == 0:
                pause = random.uniform(3, 6)
                logger.info(f"  Pausing {pause:.1f}s...")
                time.sleep(pause)

        logger.info(f"Naheed complete: {len(all_products):,} products | stats={self.stats}")
        return all_products

    def scrape_category(self, category: str) -> List[Dict[str, Any]]:
        queries = [(q, c) for q, c in NAHEED_QUERIES if c == category]
        results = []
        for q, c in queries:
            results.extend(self.scrape_query(q, c))
        return results
