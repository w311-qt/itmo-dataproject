"""AnnotationAgent — auto-labels data, generates spec, exports to LabelStudio."""
import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

TOPIC_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


class AnnotationAgent:
    """Auto-labels text data using zero-shot classification.
    Skills: auto_label, generate_spec, check_quality, export_to_labelstudio, flag_for_review.
    """

    def __init__(self, modality="text", labels=None, confidence_threshold=0.7):
        self.modality = modality
        self.labels = labels or TOPIC_LABELS
        self.confidence_threshold = confidence_threshold
        self._classifier = None

    def _get_classifier(self):
        if self._classifier is None:
            from transformers import pipeline
            logger.info("Loading zero-shot classifier (MoritzLaurer/deberta-v3-base-zeroshot-v2.0)...")
            self._classifier = pipeline(
                "zero-shot-classification",
                model="MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
                device=-1,
            )
        return self._classifier

    def auto_label(self, df, batch_size=32):
        """Auto-label text data using zero-shot classification."""
        clf = self._get_classifier()
        texts = df["text"].tolist()
        predicted_labels, confidences = [], []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results = clf(batch, candidate_labels=self.labels, multi_label=False)
            if isinstance(results, dict):
                results = [results]
            for res in results:
                predicted_labels.append(res["labels"][0])
                confidences.append(res["scores"][0])
            logger.info(f"Progress: {min(i + batch_size, len(texts))}/{len(texts)}")

        result = df.copy()
        result["predicted_label"] = predicted_labels
        result["confidence"] = confidences
        result["auto_labeled_at"] = datetime.now(timezone.utc).isoformat()

        high_conf = (result["confidence"] >= self.confidence_threshold).sum()
        logger.info(
            f"Done: {len(result)} samples, {high_conf} high-confidence "
            f"({high_conf / len(result) * 100:.1f}%)"
        )
        return result

    def generate_spec(self, df, task="topic_classification", output_path="reports/annotation_spec.md"):
        """Generate a Markdown annotation specification."""
        label_defs = {
            "World": "International news, geopolitics, wars, diplomacy, foreign affairs.",
            "Sports": "Athletic competitions, match results, transfers, tournaments, fitness.",
            "Business": "Economy, markets, stocks, companies, finance, trade, startups.",
            "Sci/Tech": "Science discoveries, technology, software, AI, gadgets, research.",
        }

        lines = [
            f"# Annotation Specification: {task.replace('_', ' ').title()}",
            "",
            "## Task",
            "Classify each news text into exactly one topic category.",
            "",
            "## Labels",
            "",
        ]
        for label in self.labels:
            lines += [f"### {label}", f"**Definition**: {label_defs.get(label, '')}", ""]
            examples = df[df["label"] == label].head(3)
            if len(examples) > 0:
                lines.append("**Examples**:")
                for _, row in examples.iterrows():
                    lines.append(f'- "{row["text"][:150].replace(chr(10), " ")}..."')
                lines.append("")

        lines += [
            "## Boundary Cases",
            "- Tech company earnings → Business (not Sci/Tech)",
            "- Sports team acquisition → Business (not Sports)",
            "- Government tech regulation → Sci/Tech if about tech impact, World if politics",
            "- Health/Medical breakthroughs → Sci/Tech",
            "",
            "## Instructions",
            "1. Read the full text",
            "2. Choose the single most relevant category",
            "3. Flag ambiguous texts",
        ]

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text("\n".join(lines), encoding="utf-8")
        logger.info(f"Spec saved: {output_path}")
        return "\n".join(lines)

    def check_quality(self, df_labeled):
        """Evaluate auto-labeling quality vs ground truth."""
        metrics = {
            "label_dist": df_labeled["predicted_label"].value_counts().to_dict(),
            "confidence_mean": round(df_labeled["confidence"].mean(), 4),
            "confidence_median": round(df_labeled["confidence"].median(), 4),
            "low_confidence_count": int((df_labeled["confidence"] < self.confidence_threshold).sum()),
            "low_confidence_pct": round(
                (df_labeled["confidence"] < self.confidence_threshold).sum() / len(df_labeled) * 100, 2),
        }

        if "label" in df_labeled.columns:
            agreement = (df_labeled["label"] == df_labeled["predicted_label"]).mean()
            metrics["agreement"] = round(agreement, 4)

            from sklearn.metrics import cohen_kappa_score
            metrics["kappa"] = round(
                cohen_kappa_score(df_labeled["label"], df_labeled["predicted_label"]), 4)

            per_class = {}
            for label in self.labels:
                mask = df_labeled["label"] == label
                if mask.sum() > 0:
                    per_class[label] = round(
                        (df_labeled.loc[mask, "predicted_label"] == label).mean(), 4)
            metrics["per_class_agreement"] = per_class

        return metrics

    def export_to_labelstudio(self, df_labeled, output_path="reports/labelstudio_import.json"):
        """Export to LabelStudio JSON import format."""
        tasks = []
        for idx, row in df_labeled.iterrows():
            task = {
                "id": int(idx),
                "data": {"text": row["text"]},
                "predictions": [{
                    "model_version": "zero-shot-v1",
                    "result": [{
                        "from_name": "label", "to_name": "text", "type": "choices",
                        "value": {"choices": [row.get("predicted_label", row.get("label", ""))]},
                    }],
                    "score": float(row.get("confidence", 1.0)),
                }],
            }
            if "label" in row and pd.notna(row["label"]):
                task["annotations"] = [{
                    "result": [{
                        "from_name": "label", "to_name": "text", "type": "choices",
                        "value": {"choices": [row["label"]]},
                    }]
                }]
            tasks.append(task)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(
            json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Exported {len(tasks)} tasks to {output_path}")
        return tasks

    def flag_for_review(self, df_labeled, output_path="review_queue.csv"):
        """Flag low-confidence samples for human review (HITL)."""
        low_conf = df_labeled[
            df_labeled["confidence"] < self.confidence_threshold
        ].copy().sort_values("confidence")

        if len(low_conf) > 0:
            low_conf.to_csv(output_path, index=False)
            logger.info(f"Flagged {len(low_conf)} samples -> {output_path}")
        else:
            logger.info("No samples below confidence threshold")

        return low_conf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AnnotationAgent")
    parser.add_argument("--sample-size", type=int, default=200,
                        help="Number of samples to annotate")
    parser.add_argument("--threshold", type=float, default=0.7,
                        help="Confidence threshold for HITL flagging")
    args = parser.parse_args()

    df = pd.read_csv("data/raw/dataset_clean.csv")
    sample = df.sample(min(args.sample_size, len(df)), random_state=42)

    agent = AnnotationAgent(modality="text", confidence_threshold=args.threshold)

    print(f"\nAnnotating {len(sample)} samples...")
    labeled = agent.auto_label(sample)

    print("\nQUALITY METRICS")
    metrics = agent.check_quality(labeled)
    print(f"  Agreement: {metrics.get('agreement', 'N/A')}")
    print(f"  Cohen's kappa: {metrics.get('kappa', 'N/A')}")
    print(f"  Confidence mean: {metrics['confidence_mean']}")
    print(f"  Low confidence: {metrics['low_confidence_count']} ({metrics['low_confidence_pct']}%)")
    print(f"  Per-class: {metrics.get('per_class_agreement', {})}")

    print("\nGenerating spec...")
    agent.generate_spec(df, output_path="reports/annotation_spec.md")

    print("Exporting to LabelStudio...")
    agent.export_to_labelstudio(labeled, output_path="reports/labelstudio_import.json")

    print("Flagging for review...")
    review = agent.flag_for_review(labeled)
    print(f"  Flagged: {len(review)} samples -> review_queue.csv")

    if len(review) > 0:
        print("\nFLAGGED SAMPLES (sorted by confidence):")
        cols = ["label", "predicted_label", "confidence", "text"]
        cols = [c for c in cols if c in review.columns]
        print(review[cols].head(20).to_string(index=True))
