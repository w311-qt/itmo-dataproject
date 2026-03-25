"""DataQualityAgent — detects and fixes data quality issues."""
import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class DataQualityAgent:
    """Detects missing values, duplicates, outliers, class imbalance.
    Skills: detect_issues, fix, compare.
    """

    def detect_issues(self, df):
        """Analyze a DataFrame and return a quality report."""
        report = {"shape": df.shape}

        # missing values
        missing = df.isnull().sum()
        report["missing"] = {
            col: {"count": int(missing[col]), "pct": round(missing[col] / len(df) * 100, 2)}
            for col in df.columns if missing[col] > 0
        }

        # duplicates
        dup_count = int(df.duplicated(subset=["text"]).sum())
        report["duplicates"] = {
            "count": dup_count,
            "pct": round(dup_count / len(df) * 100, 2) if len(df) > 0 else 0,
        }

        # outliers by text length (IQR)
        if "text" in df.columns:
            lengths = df["text"].str.len().dropna()
            q1, q3 = lengths.quantile(0.25), lengths.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_mask = (lengths < lower) | (lengths > upper)
            report["outliers"] = {
                "text_length": {
                    "count": int(outlier_mask.sum()),
                    "pct": round(outlier_mask.sum() / len(lengths) * 100, 2),
                    "bounds": {"lower": round(lower, 1), "upper": round(upper, 1)},
                    "q1": round(q1, 1), "q3": round(q3, 1), "iqr": round(iqr, 1),
                }
            }

        # class imbalance
        if "label" in df.columns:
            counts = df["label"].value_counts()
            ratio = counts.max() / counts.min() if counts.min() > 0 else float("inf")
            report["imbalance"] = {
                "distribution": counts.to_dict(),
                "max_min_ratio": round(ratio, 2),
                "is_imbalanced": ratio > 1.5,
            }

        return report

    def fix(self, df, strategy=None):
        """Apply cleaning strategies.

        strategy dict keys:
            missing: 'drop' | 'fill_empty' | 'mode'
            duplicates: 'drop' | 'keep'
            outliers: 'clip_iqr' | 'drop_iqr' | 'zscore' | 'keep'
        """
        if strategy is None:
            strategy = {"missing": "drop", "duplicates": "drop", "outliers": "clip_iqr"}

        result = df.copy()

        # missing
        missing_strat = strategy.get("missing", "drop")
        if missing_strat == "drop":
            before = len(result)
            result = result.dropna(subset=["text", "label"])
            logger.info(f"Missing (drop): removed {before - len(result)} rows")
        elif missing_strat == "fill_empty":
            for col in ["text", "label"]:
                n = result[col].isna().sum()
                if n > 0:
                    result[col] = result[col].fillna("")
                    logger.info(f"Missing (fill_empty): filled {n} in '{col}'")
        elif missing_strat == "mode":
            for col in result.columns:
                n = result[col].isna().sum()
                if n > 0 and not result[col].dropna().empty:
                    result[col] = result[col].fillna(result[col].mode()[0])

        # duplicates
        if strategy.get("duplicates", "drop") == "drop":
            before = len(result)
            result = result.drop_duplicates(subset=["text"], keep="first")
            logger.info(f"Duplicates (drop): removed {before - len(result)} rows")

        # outliers
        outlier_strat = strategy.get("outliers", "clip_iqr")
        if outlier_strat != "keep" and "text" in result.columns:
            lengths = result["text"].str.len()
            if outlier_strat in ("clip_iqr", "drop_iqr"):
                q1, q3 = lengths.quantile(0.25), lengths.quantile(0.75)
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                if outlier_strat == "drop_iqr":
                    before = len(result)
                    result = result[(lengths >= lower) & (lengths <= upper)]
                    logger.info(f"Outliers (drop_iqr): removed {before - len(result)} rows")
                else:  # clip_iqr
                    long_mask = lengths > upper
                    n_clipped = long_mask.sum()
                    result.loc[long_mask, "text"] = result.loc[long_mask, "text"].str[:int(upper)]
                    short_mask = result["text"].str.len() < lower
                    n_short = short_mask.sum()
                    result = result[~short_mask]
                    logger.info(f"Outliers (clip_iqr): clipped {n_clipped} long, dropped {n_short} short")
            elif outlier_strat == "zscore":
                z = np.abs((lengths - lengths.mean()) / lengths.std())
                before = len(result)
                result = result[z < 3]
                logger.info(f"Outliers (zscore): removed {before - len(result)} rows")

        return result.reset_index(drop=True)

    def compare(self, df_before, df_after):
        """Compare quality metrics before and after cleaning."""
        r_before = self.detect_issues(df_before)
        r_after = self.detect_issues(df_after)

        rows = [
            {"metric": "Total samples",
             "before": r_before["shape"][0], "after": r_after["shape"][0]},
            {"metric": "Missing values",
             "before": sum(v["count"] for v in r_before.get("missing", {}).values()),
             "after": sum(v["count"] for v in r_after.get("missing", {}).values())},
            {"metric": "Duplicates",
             "before": r_before["duplicates"]["count"],
             "after": r_after["duplicates"]["count"]},
            {"metric": "Outliers (text length)",
             "before": r_before.get("outliers", {}).get("text_length", {}).get("count", 0),
             "after": r_after.get("outliers", {}).get("text_length", {}).get("count", 0)},
            {"metric": "Imbalance ratio",
             "before": r_before.get("imbalance", {}).get("max_min_ratio", 0),
             "after": r_after.get("imbalance", {}).get("max_min_ratio", 0)},
        ]

        if "text" in df_before.columns:
            rows.append({"metric": "Mean text length",
                         "before": round(df_before["text"].str.len().mean(), 1),
                         "after": round(df_after["text"].str.len().mean(), 1)})
            rows.append({"metric": "Std text length",
                         "before": round(df_before["text"].str.len().std(), 1),
                         "after": round(df_after["text"].str.len().std(), 1)})

        comp = pd.DataFrame(rows)
        comp["delta"] = comp["after"] - comp["before"]
        return comp


def generate_visualizations(df, df_clean):
    """Generate quality report visualizations."""
    Path("reports").mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Text length distribution: before vs after
    df["text"].str.len().plot(kind="hist", ax=axes[0, 0], bins=50,
                               alpha=0.6, label="Before", color="coral")
    df_clean["text"].str.len().plot(kind="hist", ax=axes[0, 0], bins=50,
                                     alpha=0.6, label="After", color="steelblue")
    axes[0, 0].set_title("Text Length: Before vs After Cleaning")
    axes[0, 0].set_xlabel("Characters")
    axes[0, 0].legend()

    # Class distribution: before vs after
    counts_before = df["label"].value_counts()
    counts_after = df_clean["label"].value_counts()
    x = range(len(counts_before))
    axes[0, 1].bar([i - 0.2 for i in x], counts_before.values, 0.4,
                    label="Before", color="coral", alpha=0.8)
    axes[0, 1].bar([i + 0.2 for i in x], counts_after.reindex(counts_before.index).values,
                    0.4, label="After", color="steelblue", alpha=0.8)
    axes[0, 1].set_xticks(list(x))
    axes[0, 1].set_xticklabels(counts_before.index, rotation=45)
    axes[0, 1].set_title("Class Distribution: Before vs After")
    axes[0, 1].legend()

    # IQR visualization
    lengths = df["text"].str.len()
    q1, q3 = lengths.quantile(0.25), lengths.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    axes[1, 0].boxplot(lengths, vert=False)
    axes[1, 0].axvline(lower, color="red", linestyle="--", label=f"Lower bound ({lower:.0f})")
    axes[1, 0].axvline(upper, color="red", linestyle="--", label=f"Upper bound ({upper:.0f})")
    axes[1, 0].set_title("Text Length Outliers (IQR)")
    axes[1, 0].legend()

    # Source distribution
    df["source"].value_counts().plot(kind="pie", ax=axes[1, 1], autopct="%1.0f%%")
    axes[1, 1].set_title("Data Sources")
    axes[1, 1].set_ylabel("")

    plt.tight_layout()
    plt.savefig("reports/quality_report.png", dpi=100, bbox_inches="tight")
    plt.close()
    print("  Charts: reports/quality_report.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DataQualityAgent")
    parser.add_argument("--strategy", default="clip_iqr",
                        choices=["clip_iqr", "drop_iqr", "zscore"],
                        help="Outlier handling strategy")
    args = parser.parse_args()

    df = pd.read_csv("data/raw/dataset.csv")
    agent = DataQualityAgent()

    print("\nQUALITY REPORT (before)")
    report = agent.detect_issues(df)
    out = report.get("outliers", {}).get("text_length", {})
    print(f"  Shape: {report['shape']}")
    print(f"  Missing: {report.get('missing', {})}")
    print(f"  Duplicates: {report['duplicates']['count']} ({report['duplicates']['pct']}%)")
    print(f"  Outliers: {out.get('count', 0)} ({out.get('pct', 0)}%)")
    print(f"  Imbalance ratio: {report.get('imbalance', {}).get('max_min_ratio', 'N/A')}")

    # Strategy 1: recommended (clip_iqr)
    df_clean1 = agent.fix(df, strategy={
        "missing": "drop", "duplicates": "drop", "outliers": args.strategy
    })

    # Strategy 2: alternative (zscore)
    alt_strat = "zscore" if args.strategy != "zscore" else "drop_iqr"
    df_clean2 = agent.fix(df, strategy={
        "missing": "drop", "duplicates": "drop", "outliers": alt_strat
    })

    print(f"\nCOMPARISON: original vs {args.strategy}")
    comp = agent.compare(df, df_clean1)
    print(comp.to_string(index=False))

    print(f"\nStrategy '{args.strategy}': {df_clean1.shape[0]} rows")
    print(f"Strategy '{alt_strat}': {df_clean2.shape[0]} rows")

    # Save the recommended clean dataset
    df_clean1.to_csv("data/raw/dataset_clean.csv", index=False)
    print(f"\nSaved: data/raw/dataset_clean.csv ({df_clean1.shape[0]} rows)")

    # Labels after cleaning
    print(f"Labels: {df_clean1['label'].value_counts().to_dict()}")

    # Visualizations
    generate_visualizations(df, df_clean1)
