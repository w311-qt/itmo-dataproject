"""DataCollectionAgent — collects news from HuggingFace, NewsAPI, BBC into a unified dataset."""
import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

LABEL_MAP = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

# ── inline config (no config.yaml required) ──────────────────────────────────

SOURCES = [
    {
        "type": "hf_dataset",
        "name": "ag_news",
        "split": "train",
    },
    {
        "type": "api",
        "endpoint": "https://newsapi.org/v2/top-headlines",
        "api_key_env": "NEWSAPI_KEY",
        "country": "us",
        "page_size": 100,
        "categories": {
            "general": "World",
            "sports": "Sports",
            "business": "Business",
            "technology": "Sci/Tech",
        },
    },
    {
        "type": "scrape",
        "url": "https://www.bbc.com",
        "selector": "h3",
        "sections": {
            "/news/world": "World",
            "/sport": "Sports",
            "/news/business": "Business",
            "/news/technology": "Sci/Tech",
        },
    },
]


class DataCollectionAgent:
    """Collects data from multiple sources into a unified DataFrame.

    Output schema: text, label, source, collected_at.
    Skills: load_dataset, fetch_api, scrape, merge.
    """

    def load_dataset(self, name, split="train", max_samples=5000, **kwargs):
        """Load a dataset from HuggingFace Hub."""
        from datasets import load_dataset as hf_load
        logger.info(f"Loading HF dataset '{name}' (split={split}, max={max_samples})")
        ds = hf_load(name, split=split)
        if max_samples and len(ds) > max_samples:
            ds = ds.shuffle(seed=42).select(range(max_samples))
        df = ds.to_pandas()
        if name == "ag_news":
            df["label"] = df["label"].map(LABEL_MAP)
        df["source"] = f"hf:{name}"
        df["collected_at"] = datetime.now(timezone.utc).isoformat()
        return df[["text", "label", "source", "collected_at"]]

    def fetch_api(self, endpoint, api_key_env="NEWSAPI_KEY", country="us",
                  page_size=100, categories=None, **kwargs):
        """Fetch news articles from NewsAPI."""
        api_key = os.getenv(api_key_env, "")
        if not api_key:
            logger.warning(f"{api_key_env} not set — skipping API source")
            return pd.DataFrame(columns=["text", "label", "source", "collected_at"])

        if categories is None:
            categories = {"general": "World", "sports": "Sports",
                          "business": "Business", "technology": "Sci/Tech"}

        rows = []
        for cat_name, label in categories.items():
            try:
                resp = requests.get(endpoint, params={
                    "apiKey": api_key, "category": cat_name,
                    "country": country, "pageSize": page_size,
                }, timeout=30)
                resp.raise_for_status()
                for art in resp.json().get("articles", []):
                    title = (art.get("title") or "").strip()
                    desc = (art.get("description") or "").strip()
                    text = ". ".join(filter(None, [title, desc]))
                    if len(text) > 20:
                        rows.append({"text": text, "label": label,
                                     "source": "api:newsapi",
                                     "collected_at": datetime.now(timezone.utc).isoformat()})
                time.sleep(1)
            except Exception as e:
                logger.warning(f"NewsAPI [{cat_name}]: {e}")

        logger.info(f"NewsAPI: {len(rows)} articles")
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["text", "label", "source", "collected_at"])

    def scrape(self, url, selector="h3", sections=None, **kwargs):
        """Scrape headlines from BBC News."""
        if sections is None:
            sections = {"/news/world": "World", "/sport": "Sports",
                        "/news/business": "Business", "/news/technology": "Sci/Tech"}

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        }

        rows = []
        for path, label in sections.items():
            page_url = url.rstrip("/") + path
            try:
                resp = requests.get(page_url, headers=headers, timeout=30)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")
                seen = set()
                for el in soup.select(selector):
                    text = el.get_text(strip=True)
                    if len(text) > 20 and text not in seen:
                        seen.add(text)
                        rows.append({"text": text, "label": label,
                                     "source": f"scrape:{url}",
                                     "collected_at": datetime.now(timezone.utc).isoformat()})
                logger.info(f"Scraped {page_url}: {len(seen)} items")
                time.sleep(2)
            except Exception as e:
                logger.warning(f"BBC [{path}]: {e}")

        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["text", "label", "source", "collected_at"])

    def merge(self, sources):
        """Merge multiple DataFrames and deduplicate."""
        valid = [s for s in sources if len(s) > 0]
        if not valid:
            raise ValueError("No data collected from any source")
        df = pd.concat(valid, ignore_index=True)
        df = df.dropna(subset=["text"])
        df = df.drop_duplicates(subset=["text"])
        return df.reset_index(drop=True)

    def run(self, sources=None, max_samples=5000):
        """Execute full collection pipeline."""
        if sources is None:
            sources = SOURCES

        Path("data/raw").mkdir(parents=True, exist_ok=True)
        Path("data/labeled").mkdir(parents=True, exist_ok=True)
        Path("reports").mkdir(parents=True, exist_ok=True)
        Path("models").mkdir(parents=True, exist_ok=True)

        frames = []
        for src in sources:
            src_type = src["type"]
            kw = {k: v for k, v in src.items() if k != "type"}

            if src_type == "hf_dataset":
                name = kw.pop("name")
                kw["max_samples"] = max_samples
                frames.append(self.load_dataset(name, **kw))
            elif src_type == "api":
                endpoint = kw.pop("endpoint")
                frames.append(self.fetch_api(endpoint, **kw))
            elif src_type == "scrape":
                url = kw.pop("url")
                selector = kw.pop("selector", "h3")
                frames.append(self.scrape(url, selector, **kw))
            else:
                logger.warning(f"Unknown source type: {src_type}")

        result = self.merge(frames)
        out = Path("data/raw/dataset.csv")
        result.to_csv(out, index=False)

        print(f"\nCOLLECT COMPLETE")
        print(f"  Total: {len(result)} samples")
        print(f"  Sources: {result['source'].value_counts().to_dict()}")
        print(f"  Labels: {result['label'].value_counts().to_dict()}")
        print(f"  Saved: {out}")

        # EDA charts
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 3, figsize=(15, 4))

            result["label"].value_counts().plot(kind="bar", ax=axes[0], color="steelblue")
            axes[0].set_title("Class Distribution")
            axes[0].set_ylabel("Count")
            axes[0].tick_params(axis="x", rotation=45)

            result["source"].value_counts().plot(kind="pie", ax=axes[1], autopct="%1.0f%%")
            axes[1].set_title("Source Distribution")
            axes[1].set_ylabel("")

            result["text"].str.len().plot(kind="hist", ax=axes[2], bins=50, color="coral")
            axes[2].set_title("Text Length Distribution")
            axes[2].set_xlabel("Characters")

            plt.tight_layout()
            plt.savefig("reports/eda_overview.png", dpi=100, bbox_inches="tight")
            plt.close()
            print("  EDA: reports/eda_overview.png")
        except Exception as e:
            print(f"  EDA skipped: {e}")

        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DataCollectionAgent")
    parser.add_argument("--max-samples", type=int, default=5000,
                        help="Max samples from HuggingFace AG News")
    args = parser.parse_args()

    agent = DataCollectionAgent()
    agent.run(max_samples=args.max_samples)
