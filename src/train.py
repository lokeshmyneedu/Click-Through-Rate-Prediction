import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, roc_auc_score
from . import config, pipeline

def get_data():
    """
    Loads data from CSV or generates dummy data if file is missing.
    """
    data_path = config.DATA_DIR / "train.txt" # Adjust extension if needed (train.csv)
    
    # Check if real data exists
    if not data_path.exists():
        print("⚠️ Real data not found. Generating dummy data for demo...")
        return _generate_dummy_data()

    print(f"   Loading real data subset from {data_path}...")
    
    # Define Criteo Schema (Label + 13 Integers + 26 Categories)
    cols = ['Label'] + [f'I{i}' for i in range(1, 14)] + [f'C{i}' for i in range(1, 27)]
    
    # Read subset (100k rows) to prevent memory crash on laptop
    df = pd.read_csv(data_path, sep='\t', names=cols, nrows=10000000)
    
    # Basic fill for missing values
    df = df.fillna(0)
    return df

def _generate_dummy_data():
    return pd.DataFrame({
        **{f'I{i}': np.random.randint(0, 100, 5000) for i in range(1, 14)},
        **{f'C{i}': np.random.choice(['A', 'B', 'C', 'D'], 5000) for i in range(1, 27)},
        'Label': np.random.randint(0, 2, 5000)
    })

def run_training():
    print("1. Data Ingestion...")
    df = get_data()
    
    X = df.drop(config.TARGET, axis=1)
    y = df[config.TARGET]

    # Split: 80% Train, 20% Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("2. Initializing Pipeline (XGBoost)...")
    # We use the defaults defined in src/config.py
    # You can manually change hyperparams there!
    model_pipeline = pipeline.get_pipeline(model_type='xgboost')

    print("3. Training...")
    model_pipeline.fit(X_train, y_train)

    print("4. Evaluation...")
    # Get probability of click (Class 1)
    y_pred_prob = model_pipeline.predict_proba(X_test)[:, 1]
    
    loss = log_loss(y_test, y_pred_prob)
    auc = roc_auc_score(y_test, y_pred_prob)
    
    print("-" * 30)
    print(f"   LogLoss: {loss:.4f} (Lower is better)")
    print(f"   AUC:     {auc:.4f} (Higher is better)")
    print("-" * 30)

    print("5. Serializing Model...")
    joblib.dump(model_pipeline, config.MODEL_DIR / "production_model.pkl")
    print(f"   ✅ Saved to {config.MODEL_DIR}")

if __name__ == "__main__":
    run_training()