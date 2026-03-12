"""
Base Scraper
============
Abstract base class implementing retry logic, exponential backoff,
rate limiting, structured logging, and pagination helpers.
All chain-specific scrapers inherit from this.
"""

import time
import random
import logging
import functools
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional, Iterator, List, Dict, Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ─── Configure structured logger ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


class ScrapingError(Exception):
    """Raised when all retries are exhausted."""
    pass


class BaseScraper(ABC):
    """
    Production-grade base scraper.

    Features:
    - Automatic retry with exponential backoff
    - Per-domain rate limiting
    - Session reuse with connection pooling
    - Structured request/response logging
    - Pagination iterator utility
    """

    USER_AGENTS = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
        "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/121.0",
    ]

    def __init__(
        self,
        chain_id: str,
        base_url: str,
        city: str,
        rate_limit_sec: float = 1.5,
        retry_max: int = 3,
        retry_backoff: float = 2.0,
        timeout: int = 15,
        log_dir: str = "logs",
    ):
        self.chain_id      = chain_id
        self.base_url      = base_url.rstrip("/")
        self.city          = city
        self.rate_limit    = rate_limit_sec
        self.retry_max     = retry_max
        self.retry_backoff = retry_backoff
        self.timeout       = timeout
        self.log_dir       = log_dir
        self._last_request = 0.0

        self.logger = get_logger(f"{chain_id}.{city}")
        self._setup_file_logger(log_dir)
        self.session = self._build_session()

        # Counters for audit log
        self.stats = {
            "requests_made":   0,
            "requests_failed": 0,
            "retries_total":   0,
            "pages_scraped":   0,
            "products_found":  0,
        }

    # ── Session ──────────────────────────────────────────────────────────────

    def _build_session(self) -> requests.Session:
        session = requests.Session()
        retry_strategy = Retry(
            total=self.retry_max,
            backoff_factor=self.retry_backoff,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=4)
        session.mount("https://", adapter)
        session.mount("http://",  adapter)
        session.headers.update({"User-Agent": random.choice(self.USER_AGENTS)})
        return session

    def _setup_file_logger(self, log_dir: str):
        import os
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(
            f"{log_dir}/{self.chain_id}_{self.city}_{datetime.now():%Y%m%d}.log"
        )
        fh.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s"
        ))
        self.logger.addHandler(fh)

    # ── Rate Limiting ─────────────────────────────────────────────────────────

    def _throttle(self):
        elapsed = time.time() - self._last_request
        wait    = self.rate_limit - elapsed
        if wait > 0:
            jitter = random.uniform(0, 0.5)
            time.sleep(wait + jitter)
        self._last_request = time.time()

    # ── HTTP ──────────────────────────────────────────────────────────────────

    def get(self, url: str, params: Optional[Dict] = None, **kwargs) -> requests.Response:
        """Rate-limited GET with retry logging."""
        self._throttle()
        self.stats["requests_made"] += 1
        self.logger.debug(f"GET {url} params={params}")

        for attempt in range(1, self.retry_max + 1):
            try:
                resp = self.session.get(
                    url, params=params, timeout=self.timeout, **kwargs
                )
                resp.raise_for_status()
                self.logger.debug(f"  → {resp.status_code} ({len(resp.content)} bytes)")
                return resp

            except requests.RequestException as exc:
                self.stats["retries_total"] += 1
                wait = self.retry_backoff ** attempt
                self.logger.warning(
                    f"Attempt {attempt}/{self.retry_max} failed for {url}: {exc}. "
                    f"Backing off {wait:.1f}s"
                )
                if attempt == self.retry_max:
                    self.stats["requests_failed"] += 1
                    raise ScrapingError(f"All retries exhausted for {url}") from exc
                time.sleep(wait + random.uniform(0, 0.5))

    def post(self, url: str, json: Optional[Dict] = None, **kwargs) -> requests.Response:
        """Rate-limited POST with retry logging."""
        self._throttle()
        self.stats["requests_made"] += 1
        for attempt in range(1, self.retry_max + 1):
            try:
                resp = self.session.post(
                    url, json=json, timeout=self.timeout, **kwargs
                )
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                self.stats["retries_total"] += 1
                wait = self.retry_backoff ** attempt
                self.logger.warning(f"POST attempt {attempt} failed: {exc}. Wait {wait:.1f}s")
                if attempt == self.retry_max:
                    self.stats["requests_failed"] += 1
                    raise ScrapingError(f"All POST retries exhausted for {url}") from exc
                time.sleep(wait)

    # ── Pagination ────────────────────────────────────────────────────────────

    def paginate(
        self,
        first_url: str,
        page_param: str = "page",
        start: int = 1,
        max_pages: Optional[int] = None,
    ) -> Iterator[requests.Response]:
        """Yield responses for paginated endpoints."""
        page = start
        while True:
            if max_pages and (page - start) >= max_pages:
                self.logger.info(f"Reached max_pages={max_pages}, stopping.")
                break
            try:
                resp = self.get(first_url, params={page_param: page})
                self.stats["pages_scraped"] += 1
                yield resp
                page += 1
            except ScrapingError:
                self.logger.error(f"Pagination stopped at page {page}.")
                break

    # ── Abstract interface ────────────────────────────────────────────────────

    @abstractmethod
    def scrape_category(self, category: str) -> List[Dict[str, Any]]:
        """Scrape all products in a category. Returns list of raw dicts."""
        ...

    @abstractmethod
    def scrape_all(self) -> List[Dict[str, Any]]:
        """Scrape all categories. Returns combined raw list."""
        ...

    # ── Audit ─────────────────────────────────────────────────────────────────

    def log_summary(self):
        self.logger.info(
            f"[SUMMARY] chain={self.chain_id} city={self.city} | "
            + " | ".join(f"{k}={v}" for k, v in self.stats.items())
        )
        return self.stats
