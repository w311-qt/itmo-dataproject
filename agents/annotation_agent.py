import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TOPIC_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


class AnnotationAgent:
    """Auto-labels text data, generates annotation specs, checks quality,
    and exports to LabelStudio format."""

    def __init__(self, modality="text", labels=None, confidence_threshold=0.7):
        self.modality = modality
        self.labels = labels or TOPIC_LABELS
        self.confidence_threshold = confidence_threshold
        self._classifier = None

    def _get_classifier(self):
        if self._classifier is None:
            from transformers import pipeline
            logger.info("Loading zero-shot classifier...")
            self._classifier = pipeline(
                "zero-shot-classification",
                model="MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
                device=-1,
            )
        return self._classifier

    # ── skill: auto_label ───────────────────────────────────────────

    def auto_label(self, df, batch_size=32):
        """Auto-label text data using zero-shot classification.

        Returns DataFrame with added columns: predicted_label, confidence.
        """
        if self.modality != "text":
            raise NotImplementedError(f"Modality '{self.modality}' not yet supported")

        clf = self._get_classifier()
        texts = df["text"].tolist()

        predicted_labels = []
        confidences = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results = clf(batch, candidate_labels=self.labels, multi_label=False)

            if isinstance(results, dict):
                results = [results]

            for res in results:
                predicted_labels.append(res["labels"][0])
                confidences.append(res["scores"][0])

            if (i // batch_size) % 10 == 0:
                logger.info(f"Auto-labeled {min(i + batch_size, len(texts))}/{len(texts)}")

        result = df.copy()
        result["predicted_label"] = predicted_labels
        result["confidence"] = confidences
        result["auto_labeled_at"] = datetime.now(timezone.utc).isoformat()

        high_conf = (result["confidence"] >= self.confidence_threshold).sum()
        logger.info(
            f"Auto-labeling done: {len(result)} samples, "
            f"{high_conf} high confidence ({high_conf/len(result)*100:.1f}%)"
        )
        return result

    # ── skill: generate_spec ────────────────────────────────────────

    def generate_spec(self, df, task="topic_classification", output_path="annotation_spec.md"):
        """Generate a Markdown annotation specification."""
        spec_lines = [
            f"# Annotation Specification: {task.replace('_', ' ').title()}",
            "",
            "## Task Description",
            "",
            "Classify each news text into exactly one of the following topic categories.",
            "Read the full text and assign the most appropriate label based on the primary topic.",
            "",
            "## Label Definitions",
            "",
        ]

        label_definitions = {
            "World": "International news, geopolitics, wars, diplomacy, foreign affairs, global events.",
            "Sports": "Athletic competitions, match results, player transfers, tournaments, fitness, Olympics.",
            "Business": "Economy, markets, stocks, companies, finance, trade, corporate news, startups.",
            "Sci/Tech": "Science discoveries, technology products, software, space, AI, gadgets, research.",
        }

        for label in self.labels:
            definition = label_definitions.get(label, "No definition available.")
            spec_lines.append(f"### {label}")
            spec_lines.append(f"**Definition**: {definition}")
            spec_lines.append("")

            # add examples from the data
            examples = df[df["label"] == label].head(3)
            if len(examples) > 0:
                spec_lines.append("**Examples**:")
                for _, row in examples.iterrows():
                    text_preview = row["text"][:150].replace("\n", " ")
                    spec_lines.append(f'- "{text_preview}..."')
                spec_lines.append("")

        # boundary cases
        spec_lines.extend([
            "## Boundary Cases",
            "",
            "- **Tech company earnings** → Business (financial focus), not Sci/Tech",
            "- **Sports team sold/acquired** → Business (transaction focus), not Sports",
            "- **International sports event** → Sports (competition focus), not World",
            "- **Government tech regulation** → Sci/Tech if about technology impact, World if about politics",
            "- **Health/Medical breakthroughs** → Sci/Tech",
            "- **Economic sanctions** → World (geopolitics focus)",
            "",
            "## Instructions",
            "",
            "1. Read the full text before labeling",
            "2. Choose the single most relevant category",
            "3. If uncertain, pick the category covering the primary topic of the text",
            "4. Flag texts that are ambiguous or don't fit any category",
        ])

        spec_text = "\n".join(spec_lines)
        Path(output_path).write_text(spec_text, encoding="utf-8")
        logger.info(f"Annotation spec saved to {output_path}")
        return spec_text

    # ── skill: check_quality ────────────────────────────────────────

    def check_quality(self, df_labeled):
        """Evaluate auto-labeling quality.

        Expects columns: label (ground truth), predicted_label, confidence.
        Returns dict with kappa, label_dist, confidence_mean, agreement.
        """
        metrics = {}

        # label distribution
        metrics["label_dist"] = df_labeled["predicted_label"].value_counts().to_dict()

        # confidence stats
        metrics["confidence_mean"] = round(df_labeled["confidence"].mean(), 4)
        metrics["confidence_median"] = round(df_labeled["confidence"].median(), 4)
        metrics["confidence_std"] = round(df_labeled["confidence"].std(), 4)

        # low confidence count
        low_conf = (df_labeled["confidence"] < self.confidence_threshold).sum()
        metrics["low_confidence_count"] = int(low_conf)
        metrics["low_confidence_pct"] = round(low_conf / len(df_labeled) * 100, 2)

        # agreement with ground truth (if available)
        if "label" in df_labeled.columns:
            agreement = (df_labeled["label"] == df_labeled["predicted_label"]).mean()
            metrics["agreement"] = round(agreement, 4)

            # Cohen's kappa
            from sklearn.metrics import cohen_kappa_score
            kappa = cohen_kappa_score(df_labeled["label"], df_labeled["predicted_label"])
            metrics["kappa"] = round(kappa, 4)

            # per-class agreement
            per_class = {}
            for label in self.labels:
                mask = df_labeled["label"] == label
                if mask.sum() > 0:
                    acc = (df_labeled.loc[mask, "predicted_label"] == label).mean()
                    per_class[label] = round(acc, 4)
            metrics["per_class_agreement"] = per_class

        return metrics

    # ── skill: export_to_labelstudio ────────────────────────────────

    def export_to_labelstudio(self, df_labeled, output_path="labelstudio_import.json"):
        """Export labeled data to LabelStudio JSON import format."""
        tasks = []
        for idx, row in df_labeled.iterrows():
            task = {
                "id": int(idx),
                "data": {
                    "text": row["text"],
                },
                "predictions": [
                    {
                        "model_version": "zero-shot-v1",
                        "result": [
                            {
                                "from_name": "label",
                                "to_name": "text",
                                "type": "choices",
                                "value": {
                                    "choices": [row.get("predicted_label", row.get("label", ""))],
                                },
                            }
                        ],
                        "score": float(row.get("confidence", 1.0)),
                    }
                ],
            }

            if "label" in row and pd.notna(row["label"]):
                task["annotations"] = [
                    {
                        "result": [
                            {
                                "from_name": "label",
                                "to_name": "text",
                                "type": "choices",
                                "value": {"choices": [row["label"]]},
                            }
                        ],
                    }
                ]

            tasks.append(task)

        Path(output_path).write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Exported {len(tasks)} tasks to {output_path}")
        return tasks

    # ── bonus: flag low confidence for human review ─────────────────

    def flag_for_review(self, df_labeled, output_path="review_queue.csv"):
        """Flag samples with low confidence for human review (HITL)."""
        low_conf = df_labeled[df_labeled["confidence"] < self.confidence_threshold].copy()
        low_conf = low_conf.sort_values("confidence")

        low_conf.to_csv(output_path, index=False)
        logger.info(
            f"Flagged {len(low_conf)} samples for review "
            f"(confidence < {self.confidence_threshold}), saved to {output_path}"
        )
        return low_conf


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    df = pd.read_csv("data/raw/dataset.csv")
    sample = df.sample(200, random_state=42)

    agent = AnnotationAgent(modality="text")

    print("=== Auto-labeling ===")
    labeled = agent.auto_label(sample)

    print("\n=== Quality Metrics ===")
    metrics = agent.check_quality(labeled)
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\n=== Generating Spec ===")
    agent.generate_spec(df, output_path="reports/annotation_spec.md")

    print("\n=== Exporting to LabelStudio ===")
    agent.export_to_labelstudio(labeled, output_path="reports/labelstudio_import.json")

    print("\n=== Flagging for Review ===")
    review = agent.flag_for_review(labeled)
    print(f"  {len(review)} samples flagged")
