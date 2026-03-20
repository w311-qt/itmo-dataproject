import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yaml
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

LABEL_MAP = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


class DataCollectionAgent:
    """Collects data from multiple sources into a unified DataFrame.

    Supported source types: HuggingFace datasets, REST APIs, web scraping.
    Output schema: text, label, source, collected_at.
    """

    def __init__(self, config="config.yaml"):
        with open(config) as f:
            self.cfg = yaml.safe_load(f)

    # ── skills ──────────────────────────────────────────────────────

    def load_dataset(self, name, source="hf", **kwargs):
        """Load a dataset from HuggingFace Hub."""
        from datasets import load_dataset as hf_load

        split = kwargs.get("split", "train")
        max_samples = kwargs.get("max_samples")

        logger.info(f"Loading HF dataset '{name}' (split={split})")
        ds = hf_load(name, split=split)

        if max_samples and len(ds) > max_samples:
            ds = ds.shuffle(seed=42).select(range(max_samples))

        df = ds.to_pandas()

        if name == "ag_news":
            df["label"] = df["label"].map(LABEL_MAP)

        df["source"] = f"hf:{name}"
        df["collected_at"] = datetime.now(timezone.utc).isoformat()

        return df[["text", "label", "source", "collected_at"]]

    def fetch_api(self, endpoint, params=None, **kwargs):
        """Fetch news articles from a REST API (NewsAPI-compatible)."""
        api_key = os.getenv(kwargs.get("api_key_env", "NEWSAPI_KEY"))
        if not api_key:
            logger.warning("API key not set (%s), skipping API source",
                           kwargs.get("api_key_env", "NEWSAPI_KEY"))
            return pd.DataFrame(columns=["text", "label", "source", "collected_at"])

        categories = kwargs.get("categories", {})
        country = kwargs.get("country", "us")
        page_size = kwargs.get("page_size", 100)

        rows = []
        for cat_name, label in categories.items():
            try:
                resp = requests.get(
                    endpoint,
                    params={
                        "apiKey": api_key,
                        "category": cat_name,
                        "country": country,
                        "pageSize": page_size,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                articles = resp.json().get("articles", [])
            except requests.RequestException as e:
                logger.warning(f"API request failed for category '{cat_name}': {e}")
                continue

            for art in articles:
                title = (art.get("title") or "").strip()
                desc = (art.get("description") or "").strip()
                text = ". ".join(filter(None, [title, desc]))
                if len(text) > 20:
                    rows.append({
                        "text": text,
                        "label": label,
                        "source": "api:newsapi",
                        "collected_at": datetime.now(timezone.utc).isoformat(),
                    })

            time.sleep(1)

        logger.info(f"API: collected {len(rows)} articles")
        return pd.DataFrame(rows)

    def scrape(self, url, selector="h3", **kwargs):
        """Scrape text content from web pages using CSS selectors."""
        sections = kwargs.get("sections", {})
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }

        rows = []
        for path, label in sections.items():
            page_url = url.rstrip("/") + path
            try:
                resp = requests.get(page_url, headers=headers, timeout=30)
                resp.raise_for_status()
            except requests.RequestException as e:
                logger.warning(f"Scraping failed for {page_url}: {e}")
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            seen = set()

            for el in soup.select(selector):
                text = el.get_text(strip=True)
                if len(text) > 20 and text not in seen:
                    seen.add(text)
                    rows.append({
                        "text": text,
                        "label": label,
                        "source": f"scrape:{url}",
                        "collected_at": datetime.now(timezone.utc).isoformat(),
                    })

            logger.info(f"Scraped {page_url}: {len(seen)} items")
            time.sleep(2)

        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["text", "label", "source", "collected_at"]
        )

    def merge(self, sources):
        """Merge multiple DataFrames and deduplicate."""
        valid = [s for s in sources if len(s) > 0]
        if not valid:
            return pd.DataFrame(columns=["text", "label", "source", "collected_at"])

        df = pd.concat(valid, ignore_index=True)
        df = df.dropna(subset=["text"])
        df = df.drop_duplicates(subset=["text"])
        df = df.reset_index(drop=True)

        logger.info(
            f"Merged: {len(df)} samples, "
            f"classes={df['label'].value_counts().to_dict()}, "
            f"sources={df['source'].nunique()}"
        )
        return df

    # ── run ─────────────────────────────────────────────────────────

    def run(self, sources=None):
        """Execute the full collection pipeline from config or explicit sources."""
        if sources is None:
            sources = self.cfg.get("sources", [])

        frames = []
        for src in sources:
            src_type = src["type"]
            name = src.get("name", src.get("url", src.get("endpoint", "")))
            logger.info(f"Collecting [{src_type}]: {name}")

            if src_type == "hf_dataset":
                kw = {k: v for k, v in src.items() if k not in ("type", "name")}
                df = self.load_dataset(src["name"], **kw)
            elif src_type == "api":
                kw = {k: v for k, v in src.items() if k not in ("type", "endpoint")}
                df = self.fetch_api(src["endpoint"], **kw)
            elif src_type == "scrape":
                kw = {k: v for k, v in src.items() if k not in ("type", "url", "selector")}
                df = self.scrape(src["url"], src.get("selector", "h3"), **kw)
            else:
                logger.warning(f"Unknown source type: {src_type}")
                continue

            logger.info(f"  → {len(df)} samples")
            frames.append(df)

        result = self.merge(frames)

        output_path = self.cfg.get("output", {}).get("path", "data/raw/dataset.csv")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False)
        logger.info(f"Saved to {output_path}")

        return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    agent = DataCollectionAgent()
    df = agent.run()
    print(f"\nDataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    print(f"Sources:\n{df['source'].value_counts()}")
