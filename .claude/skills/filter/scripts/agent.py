"""FilterAgent — filter dataset by categories and collect category-specific news."""
import argparse
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

VALID_LABELS = ["World", "Sports", "Business", "Sci/Tech"]

NEWSAPI_CATEGORY_MAP = {
    "World": "general",
    "Sports": "sports",
    "Business": "business",
    "Sci/Tech": "technology",
}

BBC_SECTION_MAP = {
    "World": "/news/world",
    "Sports": "/sport",
    "Business": "/news/business",
    "Sci/Tech": "/news/technology",
}


def parse_categories(raw: str) -> list[str]:
    """Parse comma-separated category string, case-insensitive."""
    aliases = {
        "world": "World", "мировые": "World", "политика": "World",
        "sports": "Sports", "спорт": "Sports",
        "business": "Business", "бизнес": "Business", "экономика": "Business",
        "sci/tech": "Sci/Tech", "tech": "Sci/Tech", "technology": "Sci/Tech",
        "технологии": "Sci/Tech", "наука": "Sci/Tech", "scitech": "Sci/Tech",
    }
    result = []
    for part in raw.replace(";", ",").split(","):
        key = part.strip().lower()
        if key in aliases:
            result.append(aliases[key])
        else:
            # try direct match
            for label in VALID_LABELS:
                if key == label.lower():
                    result.append(label)
                    break
    return list(dict.fromkeys(result))  # deduplicate, preserve order


def filter_dataset(categories: list[str], input_path: str = None,
                   output_path: str = "data/raw/dataset_filtered.csv") -> pd.DataFrame:
    """Filter existing dataset by selected categories."""
    # try clean first, then raw
    if input_path:
        paths = [input_path]
    else:
        paths = ["data/raw/dataset_clean.csv", "data/raw/dataset.csv"]

    df = None
    used_path = None
    for p in paths:
        if Path(p).exists():
            df = pd.read_csv(p)
            used_path = p
            break

    if df is None:
        raise FileNotFoundError(
            "No dataset found. Run /collect first to gather data."
        )

    print(f"Input: {used_path} ({len(df)} rows)")

    filtered = df[df["label"].isin(categories)].copy()
    filtered = filtered.reset_index(drop=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output_path, index=False)

    print(f"\nFILTER COMPLETE")
    print(f"  Categories: {categories}")
    print(f"  Total: {len(filtered)} rows (from {len(df)})")
    print(f"  Distribution: {filtered['label'].value_counts().to_dict()}")
    print(f"  Sources: {filtered['source'].value_counts().to_dict()}")
    print(f"  Saved: {output_path}")

    return filtered


def collect_fresh(categories: list[str], max_samples_per_class: int = 1000,
                  output_path: str = "data/raw/dataset_filtered.csv") -> pd.DataFrame:
    """Collect fresh data only for the specified categories."""
    frames = []
    Path("data/raw").mkdir(parents=True, exist_ok=True)

    # 1. HuggingFace AG News (filter by label)
    try:
        from datasets import load_dataset as hf_load
        label_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
        print(f"Loading AG News from HuggingFace...")
        ds = hf_load("ag_news", split="train")
        df_hf = ds.to_pandas()
        df_hf["label"] = df_hf["label"].map(label_map)
        df_hf = df_hf[df_hf["label"].isin(categories)]
        # balance per class
        parts = []
        for cat in categories:
            cat_df = df_hf[df_hf["label"] == cat].sample(
                min(max_samples_per_class, len(df_hf[df_hf["label"] == cat])),
                random_state=42
            )
            parts.append(cat_df)
        df_hf = pd.concat(parts, ignore_index=True)
        df_hf["source"] = "hf:ag_news"
        df_hf["collected_at"] = datetime.now(timezone.utc).isoformat()
        df_hf = df_hf[["text", "label", "source", "collected_at"]]
        frames.append(df_hf)
        print(f"  HF: {len(df_hf)} samples for {categories}")
    except Exception as e:
        print(f"  HF failed: {e}")

    # 2. NewsAPI
    api_key = os.getenv("NEWSAPI_KEY", "")
    if api_key:
        rows = []
        for cat in categories:
            api_cat = NEWSAPI_CATEGORY_MAP.get(cat)
            if not api_cat:
                continue
            try:
                resp = requests.get(
                    "https://newsapi.org/v2/top-headlines",
                    params={"apiKey": api_key, "category": api_cat,
                            "country": "us", "pageSize": 100},
                    timeout=30
                )
                resp.raise_for_status()
                for art in resp.json().get("articles", []):
                    title = (art.get("title") or "").strip()
                    desc = (art.get("description") or "").strip()
                    text = ". ".join(filter(None, [title, desc]))
                    if len(text) > 20:
                        rows.append({"text": text, "label": cat,
                                     "source": "api:newsapi",
                                     "collected_at": datetime.now(timezone.utc).isoformat()})
                time.sleep(1)
            except Exception as e:
                print(f"  NewsAPI [{cat}]: {e}")
        if rows:
            frames.append(pd.DataFrame(rows))
            print(f"  NewsAPI: {len(rows)} articles")
    else:
        print("  NewsAPI: skipped (no NEWSAPI_KEY in .env)")

    # 3. BBC scraping
    try:
        from bs4 import BeautifulSoup
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        }
        rows = []
        for cat in categories:
            path = BBC_SECTION_MAP.get(cat)
            if not path:
                continue
            try:
                resp = requests.get(f"https://www.bbc.com{path}", headers=headers, timeout=30)
                soup = BeautifulSoup(resp.text, "html.parser")
                seen = set()
                for el in soup.select("h3"):
                    text = el.get_text(strip=True)
                    if len(text) > 20 and text not in seen:
                        seen.add(text)
                        rows.append({"text": text, "label": cat,
                                     "source": "scrape:bbc.com",
                                     "collected_at": datetime.now(timezone.utc).isoformat()})
                time.sleep(2)
            except Exception as e:
                print(f"  BBC [{cat}]: {e}")
        if rows:
            frames.append(pd.DataFrame(rows))
            print(f"  BBC: {len(rows)} headlines")
    except ImportError:
        print("  BBC: skipped (beautifulsoup4 not installed)")

    if not frames:
        raise ValueError("No data collected from any source")

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\nCOLLECT FILTERED COMPLETE")
    print(f"  Categories: {categories}")
    print(f"  Total: {len(df)} rows")
    print(f"  Distribution: {df['label'].value_counts().to_dict()}")
    print(f"  Sources: {df['source'].value_counts().to_dict()}")
    print(f"  Saved: {output_path}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FilterAgent")
    parser.add_argument("--categories", required=True,
                        help="Comma-separated categories: World,Sports,Business,Sci/Tech")
    parser.add_argument("--mode", default="filter",
                        choices=["filter", "collect"],
                        help="filter=from existing dataset, collect=fetch fresh data")
    parser.add_argument("--max-per-class", type=int, default=1000,
                        help="Max samples per class (collect mode only)")
    parser.add_argument("--output", default="data/raw/dataset_filtered.csv")
    args = parser.parse_args()

    categories = parse_categories(args.categories)
    if not categories:
        print(f"ERROR: No valid categories parsed from '{args.categories}'")
        print(f"Valid: {VALID_LABELS}")
        exit(1)

    print(f"Parsed categories: {categories}")

    if args.mode == "collect":
        collect_fresh(categories, max_samples_per_class=args.max_per_class,
                      output_path=args.output)
    else:
        filter_dataset(categories, output_path=args.output)
