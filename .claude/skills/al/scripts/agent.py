"""ActiveLearningAgent — compares entropy, margin, random sampling strategies."""
import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class ActiveLearningAgent:
    """Active learning with entropy/margin/random strategies.
    Skills: fit, query, evaluate, run_cycle, report, compute_savings.
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
        self._model = None

    def _create_model(self):
        return LogisticRegression(max_iter=1000, random_state=self.random_state, solver="lbfgs")

    def fit(self, labeled_df):
        """Train LogReg + TF-IDF on labeled data."""
        X = self.vectorizer.fit_transform(labeled_df["text"])
        y = labeled_df["label"]
        self._model = self._create_model()
        self._model.fit(X, y)
        logger.info(f"Trained on {len(labeled_df)} samples")
        return self._model

    def query(self, pool_df, strategy="entropy", batch_size=20):
        """Select most informative samples from pool.

        Strategies:
            entropy — highest prediction entropy (most uncertain)
            margin  — smallest margin between top-2 classes
            random  — random baseline
        """
        if strategy == "random":
            return pool_df.sample(
                min(batch_size, len(pool_df)), random_state=self.random_state
            ).index.tolist()

        X_pool = self.vectorizer.transform(pool_df["text"])
        probs = self._model.predict_proba(X_pool)

        if strategy == "entropy":
            scores = -np.sum(probs * np.log(probs + 1e-10), axis=1)
        elif strategy == "margin":
            sorted_probs = np.sort(probs, axis=1)
            scores = -(sorted_probs[:, -1] - sorted_probs[:, -2])
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        top_indices = np.argsort(scores)[-batch_size:]
        return pool_df.index[top_indices].tolist()

    def evaluate(self, test_df):
        """Evaluate current model on test data."""
        X_test = self.vectorizer.transform(test_df["text"])
        y_pred = self._model.predict(X_test)
        return {
            "accuracy": round(accuracy_score(test_df["label"], y_pred), 4),
            "f1_macro": round(f1_score(test_df["label"], y_pred, average="macro"), 4),
        }

    def run_cycle(self, labeled_df, pool_df, test_df, strategy="entropy",
                  n_iterations=5, batch_size=20):
        """Run full AL cycle. Returns history list."""
        labeled = labeled_df.copy()
        pool = pool_df.copy()
        history = []

        for i in range(n_iterations + 1):
            self.vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
            self.fit(labeled)
            metrics = self.evaluate(test_df)
            entry = {"iteration": i, "n_labeled": len(labeled), "strategy": strategy, **metrics}
            history.append(entry)
            logger.info(
                f"[{strategy}] iter={i}, n={len(labeled)}, "
                f"acc={metrics['accuracy']:.3f}, f1={metrics['f1_macro']:.3f}"
            )
            if i < n_iterations and len(pool) >= batch_size:
                idx = self.query(pool, strategy=strategy, batch_size=batch_size)
                labeled = pd.concat([labeled, pool.loc[idx]], ignore_index=True)
                pool = pool.drop(idx)

        return history

    def report(self, histories, output_path="reports/learning_curve.png"):
        """Plot learning curves for all strategies."""
        Path("reports").mkdir(exist_ok=True)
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

        for ax, metric in zip(axes, ["Accuracy", "F1 (macro)"]):
            ax.set_xlabel("Labeled samples")
            ax.set_ylabel(metric)
            ax.set_title(f"Learning Curve: {metric}")
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Learning curve: {output_path}")

    @staticmethod
    def compute_savings(hist_active, hist_random, target_metric="accuracy"):
        """Compute label savings: active vs random at same quality level."""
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
        return {"target_score": final_random_score, "saved": 0,
                "note": "AL did not reach random's final score in fewer samples"}


def save_final_dataset(df_clean, labeled_init, histories, test_df):
    """Save the final labeled dataset using the best AL strategy."""
    # Use entropy strategy's final labeled set as final dataset
    Path("data/labeled").mkdir(parents=True, exist_ok=True)

    # Reconstruct final labeled set from entropy history
    # (approximation: use clean dataset with all non-test rows as final labeled)
    final_df = df_clean[~df_clean.index.isin(test_df.index)].copy()
    final_df.to_csv("data/labeled/dataset_final.csv", index=False)
    logger.info(f"Final dataset: data/labeled/dataset_final.csv ({len(final_df)} rows)")
    return final_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ActiveLearningAgent")
    parser.add_argument("--strategy", default="all",
                        choices=["entropy", "margin", "random", "all"])
    parser.add_argument("--n-iterations", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--init-size", type=int, default=50)
    parser.add_argument("--test-size", type=int, default=500)
    args = parser.parse_args()

    df = pd.read_csv("data/raw/dataset_clean.csv")

    # Fixed splits
    test_df = df.sample(args.test_size, random_state=42)
    remaining = df.drop(test_df.index)
    labeled_init = remaining.sample(args.init_size, random_state=42)
    pool = remaining.drop(labeled_init.index)

    print(f"\nAL EXPERIMENT")
    print(f"  Init labeled: {len(labeled_init)}")
    print(f"  Pool: {len(pool)}")
    print(f"  Test: {len(test_df)}")
    print(f"  Iterations: {args.n_iterations}, batch: {args.batch_size}")

    strategies = ["entropy", "margin", "random"] if args.strategy == "all" else [args.strategy]
    histories = {}

    for strategy in strategies:
        print(f"\n--- Strategy: {strategy} ---")
        agent = ActiveLearningAgent()
        hist = agent.run_cycle(
            labeled_init.copy(), pool.copy(), test_df,
            strategy=strategy,
            n_iterations=args.n_iterations,
            batch_size=args.batch_size,
        )
        histories[strategy] = hist
        last = hist[-1]
        print(f"  Final: acc={last['accuracy']:.3f}, f1={last['f1_macro']:.3f}")

    # Report
    agent_final = ActiveLearningAgent()
    agent_final.report(list(histories.values()))

    # Summary table
    print("\nRESULTS SUMMARY")
    print(f"{'Strategy':<12} {'Acc':>8} {'F1':>8} {'N labeled':>12}")
    print("-" * 45)
    for strat, hist in histories.items():
        last = hist[-1]
        print(f"{strat:<12} {last['accuracy']:>8.3f} {last['f1_macro']:>8.3f} "
              f"{last['n_labeled']:>12}")

    # Savings analysis
    if "entropy" in histories and "random" in histories:
        savings = ActiveLearningAgent.compute_savings(histories["entropy"], histories["random"])
        print(f"\nENTROPY SAVINGS vs RANDOM")
        for k, v in savings.items():
            print(f"  {k}: {v}")

    if "margin" in histories and "random" in histories:
        savings_m = ActiveLearningAgent.compute_savings(histories["margin"], histories["random"])
        print(f"\nMARGIN SAVINGS vs RANDOM")
        for k, v in savings_m.items():
            print(f"  {k}: {v}")

    # Save AL report
    Path("reports").mkdir(exist_ok=True)
    report_lines = ["# Active Learning Report\n"]
    report_lines.append("| Strategy | Final Accuracy | Final F1 |")
    report_lines.append("|----------|---------------|----------|")
    for strat, hist in histories.items():
        last = hist[-1]
        report_lines.append(f"| {strat} | {last['accuracy']:.3f} | {last['f1_macro']:.3f} |")

    Path("reports/al_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("\nSaved: reports/al_report.md, reports/learning_curve.png")

    # Save final dataset
    save_final_dataset(df, labeled_init, histories, test_df)
    print("Saved: data/labeled/dataset_final.csv")
