# src/config.py
import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"

# Criteo Data Structure
# I1-I13 are integer/count features
# C1-C26 are high-cardinality categorical features (hashed strings)
NUMERIC_FEATURES = [f'I{i}' for i in range(1, 14)]
CATEGORICAL_FEATURES = [f'C{i}' for i in range(1, 27)]
TARGET = 'Label'

# Hyperparameters
params = {
    'learning_rate': 0.1,
    'n_estimators': 100,
    'max_depth': 7,
    'eval_metric': 'logloss' # Crucial for probability prediction
}

# Define candidate models and their specific hyperparams
MODEL_CANDIDATES = {
    "decision_tree": {
        "max_depth": 10,
        "class_weight": "balanced"
    },
    "random_forest": {
        "n_estimators": 50,
        "max_depth": 15,
        "n_jobs": -1
    },
    "xgboost": {
        "n_estimators": 100,      # Number of trees
        "learning_rate": 0.1,     # Step size
        "max_depth": 7,           # Depth of trees (7 is good for CTR)
        "eval_metric": "logloss",
        "use_label_encoder": False,
        "n_jobs": -1
    }
}