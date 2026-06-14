"""
app.py — Flask web server for the Iris Classification Dashboard.

Wraps the IrisClassificationPipeline with a REST-like JSON API and
serves a single-page dashboard UI.
"""

from flask import Flask, render_template, jsonify, request
import numpy as np

from iris_classification_pipeline import IrisClassificationPipeline, PipelineConfig

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Global pipeline state (re-created on each /api/run call)
# ---------------------------------------------------------------------------
pipeline_state: dict = {}


def _run_pipeline(n_neighbors: int = 5, test_size: float = 0.20,
                  optimize: bool = True) -> dict:
    """Execute the pipeline and return JSON-serialisable results."""
    config = PipelineConfig(
        n_neighbors=n_neighbors,
        test_size=test_size,
        random_state=42,
        shuffle=True,
    )
    pipe = IrisClassificationPipeline(config=config)

    # Run all stages
    pipe.load_data()
    pipe.split_data()
    pipe.scale_features()

    # K optimisation sweep
    k_cv_scores = {}
    if optimize:
        from sklearn.model_selection import cross_val_score
        from sklearn.neighbors import KNeighborsClassifier as KNN
        for k in range(1, 26):
            scores = cross_val_score(
                KNN(n_neighbors=k), pipe.X_train, pipe.y_train,
                cv=5, scoring="accuracy",
            )
            k_cv_scores[k] = round(float(scores.mean()), 4)
        best_k = max(k_cv_scores, key=k_cv_scores.get)
        pipe.config.n_neighbors = best_k

    pipe.train_model()
    pipe.predict()

    # Confusion matrix
    from sklearn.metrics import (
        confusion_matrix, precision_score, recall_score,
        f1_score, accuracy_score,
    )
    cm = confusion_matrix(pipe.y_test, pipe.y_pred).tolist()
    accuracy = round(float(accuracy_score(pipe.y_test, pipe.y_pred)), 4)
    precision = round(float(precision_score(pipe.y_test, pipe.y_pred, average="macro")), 4)
    recall = round(float(recall_score(pipe.y_test, pipe.y_pred, average="macro")), 4)
    f1 = round(float(f1_score(pipe.y_test, pipe.y_pred, average="macro")), 4)

    # Per-class metrics
    per_class = []
    for i, name in enumerate(pipe.target_names):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(3)) - tp
        fn = sum(cm[i]) - tp
        p = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
        r = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
        f = round(2 * p * r / (p + r), 4) if (p + r) else 0.0
        support = int(sum(cm[i]))
        per_class.append({"name": name, "precision": p, "recall": r,
                          "f1": f, "support": support})

    # Feature statistics
    feature_stats = []
    for j, fname in enumerate(pipe.feature_names):
        col = pipe.X_raw[:, j]
        feature_stats.append({
            "name": fname,
            "mean": round(float(col.mean()), 2),
            "std": round(float(col.std()), 2),
            "min": round(float(col.min()), 1),
            "max": round(float(col.max()), 1),
        })

    # Store globally for prediction endpoint
    global pipeline_state
    pipeline_state = {"pipe": pipe}

    return {
        "confusion_matrix": cm,
        "target_names": pipe.target_names,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_class": per_class,
        "k_used": pipe.config.n_neighbors,
        "k_cv_scores": k_cv_scores,
        "test_size": test_size,
        "train_size": int(pipe.X_train.shape[0]),
        "test_count": int(pipe.X_test.shape[0]),
        "feature_stats": feature_stats,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the dashboard SPA."""
    return render_template("index.html")


@app.route("/api/run", methods=["POST"])
def api_run():
    """Run the pipeline with optional hyperparameters from the request body."""
    data = request.get_json(silent=True) or {}
    k = int(data.get("n_neighbors", 5))
    test_size = float(data.get("test_size", 0.20))
    optimize = bool(data.get("optimize", True))
    try:
        result = _run_pipeline(n_neighbors=k, test_size=test_size, optimize=optimize)
        return jsonify({"status": "ok", **result})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Predict a single sample using the last trained pipeline."""
    if "pipe" not in pipeline_state:
        return jsonify({"status": "error",
                        "message": "Pipeline not trained yet. Run training first."}), 400
    pipe = pipeline_state["pipe"]
    data = request.get_json(silent=True) or {}
    try:
        features = np.array([[
            float(data["sepal_length"]),
            float(data["sepal_width"]),
            float(data["petal_length"]),
            float(data["petal_width"]),
        ]])
        scaled = pipe.scaler.transform(features)
        pred_idx = int(pipe.model.predict(scaled)[0])
        probas = pipe.model.predict_proba(scaled)[0]
        return jsonify({
            "status": "ok",
            "predicted_class": pipe.target_names[pred_idx],
            "predicted_index": pred_idx,
            "probabilities": {
                name: round(float(p), 4)
                for name, p in zip(pipe.target_names, probas)
            },
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
