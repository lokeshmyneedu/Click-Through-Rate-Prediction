import argparse
import joblib
import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, roc_auc_score
from . import config, pipeline

# --- 1. Data Loading ---
def get_data():
    data_path = config.DATA_DIR / "train.txt" # Or train.csv depending on source
    
    # Define Criteo Schema (It has no headers!)
    # Label = 0/1 (Target)
    # I1-I13 = Integer features
    # C1-C26 = Categorical features
    cols = ['Label'] + [f'I{i}' for i in range(1, 14)] + [f'C{i}' for i in range(1, 27)]
    
    print(f"   Loading subset of data from {data_path}...")
    
    # TRICK: Read only first 100k rows to test your pipeline fast
    df = pd.read_csv(data_path, sep='\t', names=cols, nrows=100000)
    
    # Fill Missing Values (Simple strategy)
    df = df.fillna(0)
    
    return df

# --- 2. Optuna Objective ---
def objective(trial, X, y):
    # Split for validation within the trial
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Define Search Space
    param_grid = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        # Fixed params for XGBoost
        'eval_metric': 'logloss',
        'use_label_encoder': False,
        'n_jobs': -1
    }

    # Get pipeline from factory, passing dynamic params
    # NOTE: You need to update pipeline.py to accept **kwargs (see step below)
    model = pipeline.get_pipeline(model_type='xgboost', **param_grid)
    
    model.fit(X_tr, y_tr)
    preds = model.predict_proba(X_val)[:, 1]
    
    return log_loss(y_val, preds)

# --- 3. Main Orchestrator ---
def run(tune=False):
    df = get_data()
    X = df.drop(config.TARGET, axis=1)
    y = df[config.TARGET]

    final_params = config.MODEL_CANDIDATES['xgboost'] # Default start

    if tune:
        print("\n--- 🔎 Starting Hyperparameter Tuning (Optuna) ---")
        study = optuna.create_study(direction='minimize')
        study.optimize(lambda trial: objective(trial, X, y), n_trials=10) # 10 trials for speed
        
        print(f"   🏆 Best Params: {study.best_params}")
        final_params.update(study.best_params)
    else:
        print("\n--- 🚀 Starting Standard Training (Default Params) ---")

    # Final Training with Best (or Default) Params
    print("\n--- 🏋️ Training Final Model ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Ensure fixed params are present if Optuna didn't set them
    final_params['eval_metric'] = 'logloss'
    final_params['use_label_encoder'] = False
    
    # Create and Fit
    final_pipe = pipeline.get_pipeline('xgboost', **final_params)
    final_pipe.fit(X_train, y_train)
    
    # Evaluate
    probs = final_pipe.predict_proba(X_test)[:, 1]
    score = log_loss(y_test, probs)
    print(f"   Final LogLoss: {score:.4f}")

    # Save
    joblib.dump(final_pipe, config.MODEL_DIR / "production_model.pkl")
    print(f"   💾 Model saved to {config.MODEL_DIR}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Run Optuna tuning before training")
    args = parser.parse_args()
    
    run(tune=args.tune)