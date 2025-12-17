# 🎯 Click-Through Rate (CTR) Prediction at Scale

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![FastAPI](https://img.shields.io/badge/Serving-FastAPI-green)
![Docker](https://img.shields.io/badge/Deployment-Docker-blue)

An end-to-end Machine Learning pipeline designed to predict ad clicks in a high-concurrency Real-Time Bidding (RTB) environment.

This project demonstrates **Enterprise MLOps patterns** including handling high-cardinality categorical features (millions of unique values), automated hyperparameter tuning via Optuna, and secure, low-latency model serving.

---

## 🏗 Architecture & Design Decisions



### 1. High-Cardinality Feature Handling
Standard One-Hot Encoding fails when features (like `User_ID` or `Site_ID`) have millions of categories.
* **Solution:** We use a custom `SafeLabelEncoder` pipeline that maps high-frequency categories to integers and buckets long-tail categories into an "Unknown" bin. This keeps the memory footprint small while preserving signal for Tree-based models (XGBoost).

### 2. Bias-Variance Management
* **Algorithm:** We selected **XGBoost** over Random Forests because it offers lower bias (via sequential learning) and faster inference speeds (shallow trees) which is critical for the <50ms latency requirement in AdTech.
* **Tuning:** Integrated **Optuna** (Bayesian Optimization) to automatically find the "sweet spot" for `max_depth` and `learning_rate` to prevent overfitting.

### 3. Production-Grade Serving
* **FastAPI:** Used for its asynchronous capabilities, handling higher concurrent loads than Flask.
* **Docker Security:** The container runs as a **non-root user** (`appuser`) to meet strict compliance standards in regulated industries.

---

## 📂 Project Structure

```text
ctr_prediction_project/
├── data/
│   ├── raw/                  # (GitIgnore) Raw CSV datasets
│   └── processed/            # (GitIgnore) Parquet/Pickle files
├── src/
│   ├── __init__.py
│   ├── config.py             # Central configuration (Feature lists, Hyperparams)
│   ├── features.py           # Custom Transformers (SafeLabelEncoder)
│   ├── pipeline.py           # Factory pattern for model pipelines
│   ├── train.py              # Dual-mode trainer (Standard + Optuna Tuning)
│   ├── predict.py            # Inference engine wrapper
│   └── app.py                # FastAPI entry point
├── models/                   # Serialized artifacts (.pkl)
├── notebooks/                # EDA & Bias-Variance Analysis
├── Dockerfile                # Multi-stage, secure container build
├── docker-compose.yml        # Local production simulation
└── requirements.txt
```
🚀 Getting Started1. InstallationCloning the repo and setting up the environment:Bashgit clone [https://github.com/yourusername/ctr-prediction.git](https://github.com/yourusername/ctr-prediction.git)
cd ctr-prediction
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
2. Training the ModelYou can run a standard training job or enable AutoML (Optuna) to hunt for better hyperparameters.Standard Run (Fast):Bashpython -m src.train
AutoML Run (Optimized):Runs 20+ trials to minimize LogLoss.Bashpython -m src.train --tune
3. Running the APIStart the local FastAPI server:Bashuvicorn src.app:app --reload
Test with curl:Bashcurl -X 'POST' \
  'http://localhost:8000/predict_ctr' \
  -H 'Content-Type: application/json' \
  -d '{
  "I1": 5, "I2": 20, "C1": "Mobile_App", "C2": "Banner_Slot_1"
}'
🐳 Docker DeploymentThe project includes a production-ready Dockerfile optimized for security (non-root) and size (slim).Build & Run:Bash# Build the image
docker-compose build

# Run the service (Background mode)
docker-compose up -d
Health Check:Navigate to http://localhost:8000/docs to see the Swagger UI and verify the service is running.📊 Results (Simulated)Model ArchitectureLogLoss (Lower is Better)AUCInference LatencyRandom Forest (Baseline)0.51200.71~45msXGBoost (Tuned)0.48500.76~12msNote: Results based on synthetic high-cardinality data.🔮 Future RoadmapModel Serving: Convert .pkl model to ONNX format to further reduce latency from 12ms to <5ms.Monitoring: Integrate Prometheus to track "Model Drift" (if the click distribution changes over time).Explainability: Add a /explain endpoint using SHAP to tell admins why a specific user was shown an ad.