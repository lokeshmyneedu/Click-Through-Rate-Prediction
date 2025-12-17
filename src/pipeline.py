from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

from . import config, features

def get_pipeline(model_type="xgboost", **model_params):
    """
    Factory function to create a pipeline with a specific classifier.
    
    Args:
        model_type (str): 'xgboost', 'random_forest', or 'decision_tree'
        **model_params: Hyperparameters to override defaults (e.g., from Optuna)
    """
    
    # 1. Define Preprocessing Steps
    # Numeric: Handle missing values -> Scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')), 
        ('scaler', StandardScaler())
    ])

    # Categorical: Custom Safe Label Encoding (Handles high cardinality)
    # Ensure SafeLabelEncoder is defined in src/features.py
    categorical_transformer = features.SafeLabelEncoder(config.CATEGORICAL_FEATURES)

    # Combine into a single preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, config.NUMERIC_FEATURES),
            ('cat', categorical_transformer, config.CATEGORICAL_FEATURES)
        ],
        remainder='drop' # Drop any columns not explicitly defined in config
    )

    # 2. Merge Hyperparameters
    # Start with defaults from config, then override with any incoming params
    final_params = config.MODEL_CANDIDATES.get(model_type, {}).copy()
    final_params.update(model_params)

    # 3. Instantiate the Model
    if model_type == "decision_tree":
        clf = DecisionTreeClassifier(**final_params)
    
    elif model_type == "random_forest":
        clf = RandomForestClassifier(**final_params)
        
    elif model_type == "xgboost":
        # XGBoost requires specific params to prevent warnings
        clf = xgb.XGBClassifier(**final_params)
        
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # 4. Construct and Return the Full Pipeline
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])