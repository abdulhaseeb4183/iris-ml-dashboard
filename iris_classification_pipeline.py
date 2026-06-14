"""
iris_classification_pipeline.py
================================
Production-ready supervised learning pipeline for classifying Iris species
using K-Nearest Neighbors (KNN). Replaces legacy hand-crafted heuristic
rules with a data-driven model that automatically derives decision
boundaries from historical patterns.

Author : ML Engineering Team
Dataset: Fisher's Iris (150 samples, 3 balanced classes)
Stack  : Python 3.10+, scikit-learn ≥ 1.3
"""

from __future__ import annotations

import sys
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass — single source of truth for every hyper-parameter
# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    """Immutable configuration object for the Iris classification pipeline.

    Attributes
    ----------
    test_size : float
        Fraction of the dataset reserved for the hold-out test set (0, 1).
    random_state : int
        Seed for reproducible shuffling and splitting.
    n_neighbors : int
        The 'K' value for KNN.  A value of 5 is a widely-accepted default
        that balances bias and variance on small, balanced datasets.

        **Hyperparameter selection guidance**
        • K = 1  → overfits to noise (memorises training points).
        • K ≫ √n → underfits (decision surface becomes too smooth).
        • Rule-of-thumb starting point: K = √n ≈ √150 ≈ 12, then
          refine downward via cross-validation.  On Iris, K ∈ {3, 5, 7}
          typically yields the best trade-off.
        • The ``optimize_k`` method automates this search via 5-fold CV.
    shuffle : bool
        Whether to shuffle data before splitting (eliminates order bias).
    """

    test_size: float = 0.20
    random_state: int = 42
    n_neighbors: int = 5
    shuffle: bool = True


class IrisClassificationPipeline:
    """End-to-end supervised classification pipeline for the Iris dataset.

    Encapsulates every stage of the IPO (Input → Processing → Output)
    framework inside a clean, testable class that follows scikit-learn's
    object-oriented paradigm.

    Typical usage
    -------------
    >>> pipeline = IrisClassificationPipeline()
    >>> pipeline.run()
    """

    # ------------------------------------------------------------------ #
    #  Construction
    # ------------------------------------------------------------------ #
    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        """Initialise the pipeline with an optional configuration.

        Parameters
        ----------
        config : PipelineConfig, optional
            Custom hyper-parameter bundle.  Falls back to sensible defaults
            when omitted.
        """
        self.config = config or PipelineConfig()

        # Placeholders — populated lazily by each pipeline stage
        self.X_train: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.y_pred: Optional[np.ndarray] = None
        self.target_names: Optional[list[str]] = None
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[KNeighborsClassifier] = None

        logger.info(
            "Pipeline initialised  |  K=%d  |  test_size=%.0f%%  |  seed=%d",
            self.config.n_neighbors,
            self.config.test_size * 100,
            self.config.random_state,
        )

    # ================================================================== #
    #  LAYER 1 — DATA INPUT & PREPROCESSING
    # ================================================================== #

    def load_data(self) -> None:
        """Load the Iris benchmark dataset from scikit-learn's bundled copy.

        Populates ``self.X_raw``, ``self.y``, and ``self.target_names``.

        Raises
        ------
        RuntimeError
            If the dataset cannot be loaded (e.g., corrupted sklearn install).
        """
        try:
            iris = load_iris()
            self.X_raw: np.ndarray = iris.data       # (150, 4)
            self.y: np.ndarray = iris.target          # (150,)
            self.target_names = list(iris.target_names)
            self.feature_names = list(iris.feature_names)

            logger.info(
                "Dataset loaded  |  samples=%d  |  features=%d  |  classes=%s",
                self.X_raw.shape[0],
                self.X_raw.shape[1],
                self.target_names,
            )
        except Exception as exc:
            logger.critical("Failed to load the Iris dataset: %s", exc)
            raise RuntimeError(
                "Data loading failed. Ensure scikit-learn is installed correctly."
            ) from exc

    def split_data(self) -> None:
        """Shuffle and partition data into training and test sets.

        Uses ``train_test_split`` with explicit ``shuffle=True`` and a
        fixed ``random_state`` so that results are fully reproducible while
        eliminating any inherent ordering bias in the raw dataset.

        Raises
        ------
        RuntimeError
            If splitting fails (e.g., incompatible array shapes).
        """
        try:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X_raw,
                self.y,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                shuffle=self.config.shuffle,       # ← explicit shuffle
                stratify=self.y,                   # preserve class balance
            )
            logger.info(
                "Data split  |  train=%d  |  test=%d  |  shuffle=%s  |  stratified=yes",
                self.X_train.shape[0],
                self.X_test.shape[0],
                self.config.shuffle,
            )
        except Exception as exc:
            logger.critical("Train/test split failed: %s", exc)
            raise RuntimeError("Data partitioning error.") from exc

    def scale_features(self) -> None:
        """Apply z-score normalisation so each feature has μ=0, σ²=1.

        The scaler is **fit only on the training set** to prevent data
        leakage, then applied (transform) to both train and test sets.

        Raises
        ------
        RuntimeError
            If scaling fails (e.g., NaN / infinite values in data).
        """
        try:
            self.scaler = StandardScaler()

            # Fit on training data only, then transform both splits
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)

            # Validate post-conditions
            train_mean = np.mean(self.X_train, axis=0)
            train_var = np.var(self.X_train, axis=0)

            logger.info(
                "Features scaled  |  train_mean~%s  |  train_var~%s",
                np.round(train_mean, 6).tolist(),
                np.round(train_var, 6).tolist(),
            )
        except Exception as exc:
            logger.critical("Feature scaling failed: %s", exc)
            raise RuntimeError("StandardScaler preprocessing error.") from exc

    # ================================================================== #
    #  LAYER 2 — CORE PROCESSING (ALGORITHM & TRAINING)
    # ================================================================== #

    def optimize_k(self, k_range: range = range(1, 26)) -> int:
        """Find the optimal K via 5-fold stratified cross-validation.

        Iterates over ``k_range``, evaluates each K's mean CV accuracy,
        and returns the best value.  This automates the heuristic
        "K approx sqrt(n), then refine" advice.

        Parameters
        ----------
        k_range : range
            Candidate K values to evaluate (default 1–25).

        Returns
        -------
        int
            The K that maximises mean cross-validation accuracy.
        """
        logger.info("Optimising K over range [%d, %d] ...", k_range.start, k_range.stop - 1)

        best_k, best_score = self.config.n_neighbors, 0.0
        results: list[tuple[int, float]] = []

        for k in k_range:
            knn = KNeighborsClassifier(n_neighbors=k)
            scores = cross_val_score(
                knn, self.X_train, self.y_train, cv=5, scoring="accuracy"
            )
            mean_acc = scores.mean()
            results.append((k, mean_acc))

            if mean_acc > best_score:
                best_k, best_score = k, mean_acc

        logger.info(
            "Optimal K=%d  |  5-fold CV accuracy=%.4f",
            best_k,
            best_score,
        )

        # Update the pipeline's config to use the best K
        self.config.n_neighbors = best_k
        return best_k

    def train_model(self) -> None:
        """Instantiate and fit the KNN classifier on scaled training data.

        Follows the canonical scikit-learn workflow:
        1. **Instantiate** — create the estimator with chosen K.
        2. **Fit** — learn decision boundaries from (X_train, y_train).
        """
        self.model = KNeighborsClassifier(n_neighbors=self.config.n_neighbors)
        self.model.fit(self.X_train, self.y_train)

        logger.info(
            "Model trained  |  algorithm=KNN  |  K=%d  |  training_samples=%d",
            self.config.n_neighbors,
            self.X_train.shape[0],
        )

    def predict(self) -> np.ndarray:
        """Run inference on the scaled test features.

        Returns
        -------
        np.ndarray
            Predicted class labels for every test sample.
        """
        self.y_pred = self.model.predict(self.X_test)

        logger.info(
            "Inference complete  |  test_samples=%d  |  predicted_classes=%s",
            self.X_test.shape[0],
            np.unique(self.y_pred).tolist(),
        )
        return self.y_pred

    # ================================================================== #
    #  LAYER 3 — OUTPUT VALIDATION & PERFORMANCE EVALUATION
    # ================================================================== #

    def evaluate(self) -> dict[str, object]:
        """Generate comprehensive diagnostics and evaluation metrics.

        Prints
        ------
        * Confusion matrix (True Positives / False Positives / etc.)
        * Macro-averaged Precision, Recall, F1 Score
        * Full per-class classification report

        Returns
        -------
        dict
            Dictionary of computed metrics for programmatic consumption.
        """
        # ---- Confusion Matrix ----
        cm = confusion_matrix(self.y_test, self.y_pred)

        print("\n" + "=" * 64)
        print("              CONFUSION MATRIX")
        print("=" * 64)
        # Pretty-print with class labels
        header = "  Predicted ->  " + "  ".join(f"{n:>10s}" for n in self.target_names)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for idx, row in enumerate(cm):
            row_str = "  ".join(f"{val:>10d}" for val in row)
            print(f"  {self.target_names[idx]:<12s} | {row_str}")
        print("=" * 64)

        # ---- Macro-averaged metrics ----
        precision = precision_score(self.y_test, self.y_pred, average="macro")
        recall = recall_score(self.y_test, self.y_pred, average="macro")
        f1 = f1_score(self.y_test, self.y_pred, average="macro")
        accuracy = np.mean(self.y_pred == self.y_test)

        print("\n" + "=" * 64)
        print("         MACRO-AVERAGED EVALUATION METRICS")
        print("=" * 64)
        print(f"  Accuracy  : {accuracy:.4f}")
        print(f"  Precision : {precision:.4f}")
        print(f"  Recall    : {recall:.4f}")
        print(f"  F1 Score  : {f1:.4f}")
        print("=" * 64)

        # ---- Detailed per-class report ----
        report = classification_report(
            self.y_test,
            self.y_pred,
            target_names=self.target_names,
        )
        print("\n" + "=" * 64)
        print("         PER-CLASS CLASSIFICATION REPORT")
        print("=" * 64)
        print(report)

        return {
            "confusion_matrix": cm,
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
        }

    # ================================================================== #
    #  ORCHESTRATOR
    # ================================================================== #

    def run(self, optimize: bool = True) -> dict[str, object]:
        """Execute the full pipeline end-to-end.

        Parameters
        ----------
        optimize : bool
            If ``True``, run K-optimisation via cross-validation before
            training.  Set to ``False`` to use the default/configured K.

        Returns
        -------
        dict
            Evaluation metrics dictionary produced by ``evaluate()``.
        """
        logger.info("=" * 50)
        logger.info("  IRIS CLASSIFICATION PIPELINE — START")
        logger.info("=" * 50)

        # Layer 1 — Input & Preprocessing
        self.load_data()
        self.split_data()
        self.scale_features()

        # Layer 2 — Processing (optional K-optimisation + training)
        if optimize:
            self.optimize_k()
        self.train_model()
        self.predict()

        # Layer 3 — Output & Evaluation
        metrics = self.evaluate()

        logger.info("=" * 50)
        logger.info("  PIPELINE COMPLETE")
        logger.info("=" * 50)

        return metrics


# ====================================================================== #
#  ENTRY POINT
# ====================================================================== #

def main() -> None:
    """Application entry point.

    Instantiates the pipeline with default configuration and runs all
    stages.  Exit code 0 on success, 1 on any unrecoverable error.
    """
    try:
        config = PipelineConfig(
            test_size=0.20,
            random_state=42,
            n_neighbors=5,
            shuffle=True,
        )
        pipeline = IrisClassificationPipeline(config=config)
        pipeline.run(optimize=True)
    except RuntimeError as exc:
        logger.error("Pipeline aborted: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
