"""
End-to-end ML pipeline: Collection → Quality → Annotation → Active Learning → Training.

Usage:
    python run_pipeline.py [--skip-annotation] [--config config.yaml]

The pipeline saves intermediate results at each step and includes
a human-in-the-loop checkpoint after auto-labeling.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# load .env if present
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text().strip().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

from agents.data_collection_agent import DataCollectionAgent
from agents.data_quality_agent import DataQualityAgent
from agents.annotation_agent import AnnotationAgent
from agents.al_agent import ActiveLearningAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("pipeline")


def step_collect(config_path):
    """Step 1: Collect data from multiple sources."""
    logger.info("=" * 60)
    logger.info("STEP 1: Data Collection")
    logger.info("=" * 60)

    agent = DataCollectionAgent(config=config_path)
    df = agent.run()

    logger.info(f"Collected {len(df)} samples from {df['source'].nunique()} sources")
    return df


def step_clean(df):
    """Step 2: Detect and fix data quality issues."""
    logger.info("=" * 60)
    logger.info("STEP 2: Data Quality")
    logger.info("=" * 60)

    agent = DataQualityAgent()

    report = agent.detect_issues(df)
    logger.info(f"Issues found: {report}")

    # save quality report
    report_path = Path("reports/quality_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Data Quality Report\n\n")
        f.write(f"**Dataset shape**: {report['shape']}\n\n")
        f.write("## Missing Values\n")
        if report["missing"]:
            for col, info in report["missing"].items():
                f.write(f"- {col}: {info['count']} ({info['pct']}%)\n")
        else:
            f.write("No missing values.\n")
        f.write(f"\n## Duplicates\n{report['duplicates']['count']} "
                f"({report['duplicates']['pct']}%)\n")
        f.write(f"\n## Outliers\n")
        out = report.get("outliers", {}).get("text_length", {})
        if out:
            f.write(f"Text length outliers: {out['count']} ({out['pct']}%)\n")
            f.write(f"IQR bounds: [{out['bounds']['lower']}, {out['bounds']['upper']}]\n")
        f.write(f"\n## Class Imbalance\n")
        imb = report.get("imbalance", {})
        if imb:
            f.write(f"Max/min ratio: {imb['max_min_ratio']}\n")
            f.write(f"Distribution: {imb['distribution']}\n")

    # apply cleaning
    df_clean = agent.fix(df, strategy={
        "missing": "drop",
        "duplicates": "drop",
        "outliers": "clip_iqr",
    })

    comparison = agent.compare(df, df_clean)
    logger.info(f"Cleaning comparison:\n{comparison.to_string(index=False)}")

    df_clean.to_csv("data/raw/dataset_clean.csv", index=False)
    logger.info(f"Cleaned dataset: {len(df_clean)} samples")
    return df_clean


def step_annotate(df, skip=False):
    """Step 3: Auto-label with zero-shot classification."""
    logger.info("=" * 60)
    logger.info("STEP 3: Auto-annotation")
    logger.info("=" * 60)

    if skip:
        logger.info("Skipping annotation (using existing labels)")
        df["predicted_label"] = df["label"]
        df["confidence"] = 1.0
        return df

    agent = AnnotationAgent(modality="text", confidence_threshold=0.7)

    # generate annotation spec
    agent.generate_spec(df, output_path="reports/annotation_spec.md")

    # auto-label
    df_labeled = agent.auto_label(df)

    # quality check
    metrics = agent.check_quality(df_labeled)
    logger.info(f"Annotation metrics: {metrics}")

    # save annotation report
    with open("reports/annotation_report.md", "w", encoding="utf-8") as f:
        f.write("# Annotation Report\n\n")
        for k, v in metrics.items():
            f.write(f"- **{k}**: {v}\n")

    # export to LabelStudio
    agent.export_to_labelstudio(df_labeled, "reports/labelstudio_import.json")

    return df_labeled


def step_human_review(df_labeled):
    """HITL checkpoint: flag low-confidence samples for human review."""
    logger.info("=" * 60)
    logger.info("STEP 3.5: Human-in-the-Loop Review")
    logger.info("=" * 60)

    threshold = 0.7
    low_conf = df_labeled[df_labeled["confidence"] < threshold].copy()
    high_conf = df_labeled[df_labeled["confidence"] >= threshold].copy()

    review_path = Path("review_queue.csv")
    low_conf.to_csv(review_path, index=False)
    logger.info(
        f"Flagged {len(low_conf)} samples (confidence < {threshold}) → {review_path}"
    )

    # check if human has already reviewed
    corrected_path = Path("review_queue_corrected.csv")
    if corrected_path.exists():
        logger.info(f"Found corrected file: {corrected_path}")
        corrected = pd.read_csv(corrected_path)
        # use human corrections
        if "predicted_label" in corrected.columns:
            corrected["label"] = corrected["predicted_label"]
        result = pd.concat([high_conf, corrected], ignore_index=True)
        logger.info(f"Merged: {len(high_conf)} auto + {len(corrected)} reviewed")
    else:
        logger.info(
            f"No corrected file found. To review:\n"
            f"  1. Open {review_path}\n"
            f"  2. Fix 'predicted_label' column where needed\n"
            f"  3. Save as {corrected_path}\n"
            f"  4. Re-run the pipeline\n"
            f"Proceeding with auto-labels for now."
        )
        # use predicted labels as-is
        if "predicted_label" in low_conf.columns:
            low_conf["label"] = low_conf["predicted_label"]
        result = pd.concat([high_conf, low_conf], ignore_index=True)

    # final label column: use predicted_label where label might differ
    if "predicted_label" in result.columns:
        mask = result["label"] != result["predicted_label"]
        logger.info(f"Label disagreements: {mask.sum()}")

    return result


def step_active_learning(df, test_df=None):
    """Step 4: Active learning cycle."""
    logger.info("=" * 60)
    logger.info("STEP 4: Active Learning")
    logger.info("=" * 60)

    # use predicted_label as the label for AL if available
    label_col = "predicted_label" if "predicted_label" in df.columns else "label"
    al_df = df[["text", label_col]].copy()
    al_df = al_df.rename(columns={label_col: "label"})

    if test_df is None:
        al_df, test_df = train_test_split(al_df, test_size=0.15, random_state=42, stratify=al_df["label"])

    # initial labeled set + pool
    labeled_init = al_df.sample(min(50, len(al_df)), random_state=42)
    pool = al_df.drop(labeled_init.index)

    agent = ActiveLearningAgent()

    # entropy strategy
    hist_entropy = agent.run_cycle(
        labeled_init, pool, test_df,
        strategy="entropy", n_iterations=5, batch_size=20,
    )

    # random baseline
    agent_rand = ActiveLearningAgent()
    hist_random = agent_rand.run_cycle(
        labeled_init, pool, test_df,
        strategy="random", n_iterations=5, batch_size=20,
    )

    # generate report
    agent.report([hist_entropy, hist_random], "reports/learning_curve.png")

    savings = ActiveLearningAgent.compute_savings(hist_entropy, hist_random)
    logger.info(f"AL savings: {savings}")

    # save AL report
    with open("reports/al_report.md", "w", encoding="utf-8") as f:
        f.write("# Active Learning Report\n\n")
        f.write("## Entropy Strategy\n")
        f.write(pd.DataFrame(hist_entropy).to_markdown(index=False))
        f.write("\n\n## Random Baseline\n")
        f.write(pd.DataFrame(hist_random).to_markdown(index=False))
        f.write(f"\n\n## Savings\n")
        for k, v in savings.items():
            f.write(f"- **{k}**: {v}\n")

    return hist_entropy, hist_random


def step_train(df):
    """Step 5: Train final model on the full cleaned+labeled dataset."""
    logger.info("=" * 60)
    logger.info("STEP 5: Model Training")
    logger.info("=" * 60)

    label_col = "predicted_label" if "predicted_label" in df.columns else "label"
    train_df = df[["text", label_col]].copy()
    train_df = train_df.rename(columns={label_col: "label"})
    train_df = train_df.dropna(subset=["text", "label"])

    X_train, X_test, y_train, y_test = train_test_split(
        train_df["text"], train_df["label"],
        test_size=0.2, random_state=42, stratify=train_df["label"],
    )

    vectorizer = TfidfVectorizer(max_features=15000, stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred)

    logger.info(f"Final model: accuracy={acc:.4f}, F1={f1:.4f}")
    logger.info(f"\n{report}")

    # save model
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "vectorizer": vectorizer}, "models/topic_classifier.joblib")
    logger.info("Model saved to models/topic_classifier.joblib")

    # save labeled dataset
    Path("data/labeled").mkdir(parents=True, exist_ok=True)
    train_df.to_csv("data/labeled/dataset_final.csv", index=False)

    return {"accuracy": acc, "f1_macro": f1, "report": report}


def main():
    parser = argparse.ArgumentParser(description="ML Data Pipeline")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--skip-annotation", action="store_true",
                        help="Skip zero-shot annotation (use ground truth labels)")
    args = parser.parse_args()

    logger.info("Starting pipeline...")

    # Step 1: Collect
    df_raw = step_collect(args.config)

    # Step 2: Clean
    df_clean = step_clean(df_raw)

    # Step 3: Annotate
    df_labeled = step_annotate(df_clean, skip=args.skip_annotation)

    # Step 3.5: Human review
    df_reviewed = step_human_review(df_labeled)

    # Step 4: Active Learning
    step_active_learning(df_reviewed)

    # Step 5: Train final model
    metrics = step_train(df_reviewed)

    # Summary
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Final accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Final F1 (macro): {metrics['f1_macro']:.4f}")
    logger.info("Artifacts:")
    logger.info("  data/raw/dataset.csv — raw collected data")
    logger.info("  data/raw/dataset_clean.csv — cleaned data")
    logger.info("  data/labeled/dataset_final.csv — final labeled dataset")
    logger.info("  models/topic_classifier.joblib — trained model")
    logger.info("  reports/ — quality, annotation, AL reports")
    logger.info("  review_queue.csv — HITL review queue")


if __name__ == "__main__":
    main()
