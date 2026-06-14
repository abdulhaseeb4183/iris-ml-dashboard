# 🌸 Iris ML Dashboard

A production-ready **K-Nearest Neighbors (KNN)** classification pipeline for the classic Iris dataset, wrapped in a stunning interactive **Flask web dashboard**. Built to replace legacy hand-crafted heuristic rules with a data-driven model that automatically derives decision boundaries from historical patterns.

---

## ✨ Features

- **Full ML Pipeline** — Load, shuffle, split, scale, train, predict & evaluate in one click
- **Auto K-Optimization** — Sweeps K ∈ [1, 25] via 5-fold stratified cross-validation
- **Interactive Dashboard** — Dark-mode glassmorphism UI with real-time controls
- **Live Predictions** — Enter flower measurements and classify species instantly
- **Comprehensive Metrics** — Accuracy, Precision, Recall, F1 (macro-averaged + per-class)
- **Confusion Matrix Heatmap** — Color-coded grid showing TP/FP/FN/TN at a glance
- **CV Bar Chart** — Visual comparison of all K-values and their cross-validation scores

---

## 🖼️ Dashboard Preview

| Section | Description |
|---|---|
| **Pipeline Controls** | Sliders for K-value & test split %, auto-optimize toggle |
| **Metric Cards** | Accuracy, Precision, Recall, F1 with animated progress bars |
| **Confusion Matrix** | 3×3 heatmap (green = correct, red = misclassified) |
| **K-Value CV Chart** | Bar chart of 5-fold CV accuracy for K = 1–25 |
| **Per-Class Breakdown** | Table with per-species precision, recall, F1, support |
| **Live Prediction** | Form to classify a new flower sample with probability readout |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| ML Pipeline | Python 3.10+, scikit-learn |
| Web Server | Flask |
| Frontend | HTML5, Vanilla CSS, Vanilla JS |
| Design | Glassmorphism, Inter & JetBrains Mono fonts |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/abdulhaseeb4183/iris-ml-dashboard.git
cd iris-ml-dashboard

# Install dependencies
pip install scikit-learn flask numpy
```

### Run the Dashboard

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. The pipeline auto-runs on page load.

### Run the Pipeline (CLI only)

```bash
python iris_classification_pipeline.py
```

---

## 📁 Project Structure

```
iris-ml-dashboard/
├── iris_classification_pipeline.py   # Core ML pipeline (OOP, fully standalone)
├── app.py                            # Flask web server & REST API
├── templates/
│   └── index.html                    # Dashboard single-page application
├── static/
│   └── style.css                     # Dark-mode glassmorphism design system
├── .gitignore
└── README.md
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the dashboard UI |
| `POST` | `/api/run` | Runs the pipeline with custom hyperparameters |
| `POST` | `/api/predict` | Classifies a single flower sample |

### Example — Run Pipeline

```json
POST /api/run
{
  "n_neighbors": 5,
  "test_size": 0.20,
  "optimize": true
}
```

### Example — Predict

```json
POST /api/predict
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

---

## 🧠 Pipeline Architecture (IPO Framework)

```
┌─────────────────────────────────────────────────────┐
│  LAYER 1 — INPUT & PREPROCESSING                    │
│  load_data() → split_data() → scale_features()      │
│  • Iris dataset (150 samples, 3 classes)             │
│  • Stratified shuffle-split (80/20)                  │
│  • StandardScaler (μ=0, σ²=1), fit on train only     │
├─────────────────────────────────────────────────────┤
│  LAYER 2 — CORE PROCESSING                          │
│  optimize_k() → train_model() → predict()           │
│  • KNN classifier (scikit-learn)                     │
│  • 5-fold CV sweep for optimal K                     │
│  • Inference on scaled test set                      │
├─────────────────────────────────────────────────────┤
│  LAYER 3 — OUTPUT & EVALUATION                      │
│  evaluate()                                          │
│  • Confusion matrix                                  │
│  • Macro-averaged Precision, Recall, F1              │
│  • Per-class classification report                   │
└─────────────────────────────────────────────────────┘
```

---

## 📊 Sample Results

| Metric | Score |
|---|---|
| Accuracy | 93.3% |
| Precision (macro) | 94.4% |
| Recall (macro) | 93.3% |
| F1 Score (macro) | 93.3% |
| Optimal K | 5 (CV accuracy: 96.7%) |

---

## Screenshots
<img width="1919" height="953" alt="image" src="https://github.com/user-attachments/assets/0813b673-b011-4592-949d-b3b16ae7bf55" />
<img width="1919" height="900" alt="image" src="https://github.com/user-attachments/assets/dca5b5e7-4f80-4e11-a32e-424b26fc7892" />
 <img width="1916" height="593" alt="image" src="https://github.com/user-attachments/assets/0f887ff0-ee2c-41c5-a8d4-ff7976dc1863" />



---

## 👤 Author

**Abdul Haseeb** — [@abdulhaseeb4183](https://github.com/abdulhaseeb4183)
