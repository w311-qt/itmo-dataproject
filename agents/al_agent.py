import logging
from copy import deepcopy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

logger = logging.getLogger(__name__)


class ActiveLearningAgent:
    """Active learning agent for text classification.

    Implements query strategies (entropy, margin, random) to select
    the most informative samples for labeling.
    """

    def __init__(self, model="logreg", random_state=42):
        self.random_state = random_state
        self.model_type = model
        self.vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
        self._model = None

    def _create_model(self):
        return LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            solver="lbfgs",
        )

    # ── skill: fit ──────────────────────────────────────────────────

    def fit(self, labeled_df):
        """Train a model on labeled data."""
        X = self.vectorizer.fit_transform(labeled_df["text"])
        y = labeled_df["label"]

        self._model = self._create_model()
        self._model.fit(X, y)

        train_acc = accuracy_score(y, self._model.predict(X))
        logger.info(f"Trained on {len(labeled_df)} samples, train acc={train_acc:.3f}")
        return self._model

    # ── skill: query ────────────────────────────────────────────────

    def query(self, pool_df, strategy="entropy", batch_size=20):
        """Select the most informative samples from the pool.

        Strategies:
            entropy — highest prediction entropy
            margin — smallest margin between top-2 classes
            random — random selection (baseline)
        """
        if strategy == "random":
            indices = pool_df.sample(
                min(batch_size, len(pool_df)),
                random_state=self.random_state,
            ).index.tolist()
            return indices

        X_pool = self.vectorizer.transform(pool_df["text"])
        probs = self._model.predict_proba(X_pool)

        if strategy == "entropy":
            ent = -np.sum(probs * np.log(probs + 1e-10), axis=1)
            scores = ent
        elif strategy == "margin":
            sorted_probs = np.sort(probs, axis=1)
            margin = sorted_probs[:, -1] - sorted_probs[:, -2]
            scores = -margin  # smaller margin = more uncertain
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        top_indices = np.argsort(scores)[-batch_size:]
        return pool_df.index[top_indices].tolist()

    # ── skill: evaluate ─────────────────────────────────────────────

    def evaluate(self, test_df):
        """Evaluate the current model on test data."""
        X_test = self.vectorizer.transform(test_df["text"])
        y_test = test_df["label"]
        y_pred = self._model.predict(X_test)

        return {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
        }

    # ── skill: run_cycle ────────────────────────────────────────────

    def run_cycle(self, labeled_df, pool_df, test_df=None, strategy="entropy",
                  n_iterations=5, batch_size=20):
        """Run a full active learning cycle.

        Returns history: list of dicts with iteration metrics.
        """
        labeled = labeled_df.copy()
        pool = pool_df.copy()

        if test_df is None:
            test_df = pool.sample(min(500, len(pool)), random_state=self.random_state)
            pool = pool.drop(test_df.index)

        history = []

        for i in range(n_iterations + 1):
            # fit on current labeled set
            self.vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
            self.fit(labeled)

            # evaluate
            metrics = self.evaluate(test_df)
            entry = {
                "iteration": i,
                "n_labeled": len(labeled),
                "strategy": strategy,
                **metrics,
            }
            history.append(entry)
            logger.info(
                f"[{strategy}] iter={i}, n_labeled={len(labeled)}, "
                f"acc={metrics['accuracy']:.3f}, f1={metrics['f1_macro']:.3f}"
            )

            # query next batch (skip on last iteration)
            if i < n_iterations and len(pool) >= batch_size:
                query_idx = self.query(pool, strategy=strategy, batch_size=batch_size)
                new_samples = pool.loc[query_idx]
                labeled = pd.concat([labeled, new_samples], ignore_index=True)
                pool = pool.drop(query_idx)

        return history

    # ── skill: report ───────────────────────────────────────────────

    def report(self, histories, output_path="reports/learning_curve.png"):
        """Plot learning curves for one or more strategies."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        colors = {"entropy": "#e74c3c", "margin": "#3498db", "random": "#95a5a6"}

        for hist in histories:
            df = pd.DataFrame(hist)
            strat = df["strategy"].iloc[0]
            color = colors.get(strat, "gray")

            axes[0].plot(df["n_labeled"], df["accuracy"], "o-",
                         label=strat, color=color, markersize=5)
            axes[1].plot(df["n_labeled"], df["f1_macro"], "o-",
                         label=strat, color=color, markersize=5)

        axes[0].set_xlabel("Labeled samples")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_title("Learning Curve: Accuracy")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].set_xlabel("Labeled samples")
        axes[1].set_ylabel("F1 (macro)")
        axes[1].set_title("Learning Curve: F1 Score")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Learning curve saved to {output_path}")

    # ── analysis helpers ────────────────────────────────────────────

    @staticmethod
    def compute_savings(hist_active, hist_random, target_metric="accuracy"):
        """Compute how many samples active learning saves vs random at the same quality."""
        df_active = pd.DataFrame(hist_active)
        df_random = pd.DataFrame(hist_random)

        final_random_score = df_random[target_metric].iloc[-1]
        reached = df_active[df_active[target_metric] >= final_random_score]

        if len(reached) > 0:
            n_active = reached["n_labeled"].iloc[0]
            n_random = df_random["n_labeled"].iloc[-1]
            saved = n_random - n_active
            return {
                "target_score": final_random_score,
                "n_active": int(n_active),
                "n_random": int(n_random),
                "saved": int(saved),
                "saved_pct": round(saved / n_random * 100, 1),
            }
        return {"target_score": final_random_score, "saved": 0, "note": "AL didn't reach random's final score"}


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    df = pd.read_csv("data/raw/dataset.csv")

    # split: initial labeled (50), pool, test
    test_df = df.sample(500, random_state=42)
    remaining = df.drop(test_df.index)
    labeled_init = remaining.sample(50, random_state=42)
    pool = remaining.drop(labeled_init.index)

    agent = ActiveLearningAgent()

    # run entropy strategy
    print("=== Entropy Strategy ===")
    hist_entropy = agent.run_cycle(
        labeled_init, pool, test_df,
        strategy="entropy", n_iterations=5, batch_size=20,
    )

    # run random baseline (fresh agent)
    print("\n=== Random Baseline ===")
    agent_rand = ActiveLearningAgent()
    hist_random = agent_rand.run_cycle(
        labeled_init, pool, test_df,
        strategy="random", n_iterations=5, batch_size=20,
    )

    # report
    agent.report([hist_entropy, hist_random])

    # savings
    savings = ActiveLearningAgent.compute_savings(hist_entropy, hist_random)
    print(f"\n=== Savings ===")
    for k, v in savings.items():
        print(f"  {k}: {v}")
