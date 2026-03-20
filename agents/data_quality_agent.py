import logging
from copy import deepcopy

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataQualityAgent:
    """Detects and fixes data quality issues: missing values, duplicates,
    outliers, class imbalance. Returns structured reports for comparison."""

    # ── skill: detect_issues ────────────────────────────────────────

    def detect_issues(self, df):
        """Analyze a DataFrame and return a quality report.

        Returns dict with keys: missing, duplicates, outliers, imbalance, shape.
        """
        report = {"shape": df.shape}

        # missing values
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        report["missing"] = {
            col: {"count": int(missing[col]), "pct": float(missing_pct[col])}
            for col in df.columns if missing[col] > 0
        }

        # duplicates
        dup_count = df.duplicated(subset=["text"]).sum()
        report["duplicates"] = {
            "count": int(dup_count),
            "pct": round(dup_count / len(df) * 100, 2) if len(df) > 0 else 0,
        }

        # outliers by text length (IQR method)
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
                    "q1": round(q1, 1),
                    "q3": round(q3, 1),
                    "iqr": round(iqr, 1),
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

        logger.info(
            f"Quality report: {len(report.get('missing', {}))} cols with missing, "
            f"{report['duplicates']['count']} duplicates, "
            f"{report.get('outliers', {}).get('text_length', {}).get('count', 0)} outliers"
        )
        return report

    # ── skill: fix ──────────────────────────────────────────────────

    def fix(self, df, strategy=None):
        """Apply cleaning strategies to a DataFrame.

        strategy dict keys:
            missing: 'drop' | 'fill_empty' | 'median' | 'mode'
            duplicates: 'drop' | 'keep'
            outliers: 'clip_iqr' | 'drop_iqr' | 'zscore' | 'keep'
        """
        if strategy is None:
            strategy = {"missing": "drop", "duplicates": "drop", "outliers": "clip_iqr"}

        result = df.copy()

        # handle missing values
        missing_strat = strategy.get("missing", "drop")
        if missing_strat == "drop":
            before = len(result)
            result = result.dropna(subset=["text", "label"])
            logger.info(f"Missing ({missing_strat}): dropped {before - len(result)} rows")
        elif missing_strat == "fill_empty":
            for col in ["text", "label"]:
                n_filled = result[col].isna().sum()
                if n_filled > 0:
                    result[col] = result[col].fillna("")
                    logger.info(f"Missing ({missing_strat}): filled {n_filled} in '{col}'")
        elif missing_strat == "mode":
            for col in result.columns:
                n_filled = result[col].isna().sum()
                if n_filled > 0 and not result[col].dropna().empty:
                    result[col] = result[col].fillna(result[col].mode()[0])
                    logger.info(f"Missing ({missing_strat}): filled {n_filled} in '{col}'")

        # handle duplicates
        dup_strat = strategy.get("duplicates", "drop")
        if dup_strat == "drop":
            before = len(result)
            result = result.drop_duplicates(subset=["text"], keep="first")
            logger.info(f"Duplicates ({dup_strat}): dropped {before - len(result)} rows")

        # handle outliers (text length based)
        outlier_strat = strategy.get("outliers", "clip_iqr")
        if outlier_strat != "keep" and "text" in result.columns:
            lengths = result["text"].str.len()

            if outlier_strat in ("clip_iqr", "drop_iqr"):
                q1, q3 = lengths.quantile(0.25), lengths.quantile(0.75)
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                mask = (lengths >= lower) & (lengths <= upper)

                if outlier_strat == "drop_iqr":
                    before = len(result)
                    result = result[mask]
                    logger.info(f"Outliers ({outlier_strat}): dropped {before - len(result)} rows")
                else:  # clip_iqr — truncate long texts
                    long_mask = lengths > upper
                    n_clipped = long_mask.sum()
                    result.loc[long_mask, "text"] = result.loc[long_mask, "text"].str[:int(upper)]
                    short_mask = lengths < lower
                    n_short = short_mask.sum()
                    result = result[~short_mask]  # drop too-short texts
                    logger.info(
                        f"Outliers ({outlier_strat}): clipped {n_clipped} long, "
                        f"dropped {n_short} short"
                    )

            elif outlier_strat == "zscore":
                z = np.abs((lengths - lengths.mean()) / lengths.std())
                before = len(result)
                result = result[z < 3]
                logger.info(f"Outliers ({outlier_strat}): dropped {before - len(result)} rows")

        result = result.reset_index(drop=True)
        return result

    # ── skill: compare ──────────────────────────────────────────────

    def compare(self, df_before, df_after):
        """Compare quality metrics before and after cleaning."""
        report_before = self.detect_issues(df_before)
        report_after = self.detect_issues(df_after)

        rows = []

        # sample count
        rows.append({
            "metric": "Total samples",
            "before": report_before["shape"][0],
            "after": report_after["shape"][0],
        })

        # missing values
        missing_before = sum(v["count"] for v in report_before.get("missing", {}).values())
        missing_after = sum(v["count"] for v in report_after.get("missing", {}).values())
        rows.append({"metric": "Missing values", "before": missing_before, "after": missing_after})

        # duplicates
        rows.append({
            "metric": "Duplicates",
            "before": report_before["duplicates"]["count"],
            "after": report_after["duplicates"]["count"],
        })

        # outliers
        out_before = report_before.get("outliers", {}).get("text_length", {}).get("count", 0)
        out_after = report_after.get("outliers", {}).get("text_length", {}).get("count", 0)
        rows.append({"metric": "Outliers (text length)", "before": out_before, "after": out_after})

        # class imbalance ratio
        ratio_before = report_before.get("imbalance", {}).get("max_min_ratio", 0)
        ratio_after = report_after.get("imbalance", {}).get("max_min_ratio", 0)
        rows.append({"metric": "Imbalance ratio", "before": ratio_before, "after": ratio_after})

        # text length stats
        if "text" in df_before.columns and "text" in df_after.columns:
            len_before = df_before["text"].str.len()
            len_after = df_after["text"].str.len()
            rows.append({
                "metric": "Mean text length",
                "before": round(len_before.mean(), 1),
                "after": round(len_after.mean(), 1),
            })
            rows.append({
                "metric": "Std text length",
                "before": round(len_before.std(), 1),
                "after": round(len_after.std(), 1),
            })

        comparison = pd.DataFrame(rows)
        comparison["delta"] = comparison["after"] - comparison["before"]
        return comparison


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    df = pd.read_csv("data/raw/dataset.csv")
    agent = DataQualityAgent()

    print("=== Quality Report ===")
    report = agent.detect_issues(df)
    for key, val in report.items():
        print(f"  {key}: {val}")

    print("\n=== Cleaning (strategy 1: drop + clip_iqr) ===")
    df_clean1 = agent.fix(df, strategy={
        "missing": "drop",
        "duplicates": "drop",
        "outliers": "clip_iqr",
    })

    print("\n=== Cleaning (strategy 2: drop + zscore) ===")
    df_clean2 = agent.fix(df, strategy={
        "missing": "drop",
        "duplicates": "drop",
        "outliers": "zscore",
    })

    print("\n=== Comparison (original vs strategy 1) ===")
    comp = agent.compare(df, df_clean1)
    print(comp.to_string(index=False))

    print(f"\nStrategy 1 shape: {df_clean1.shape}")
    print(f"Strategy 2 shape: {df_clean2.shape}")
