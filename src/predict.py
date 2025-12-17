import joblib
import pandas as pd
from . import config

class CTRPredictor:
    def __init__(self):
        self.model_path = config.MODEL_DIR / "production_model.pkl"
        self.model = self._load_model()

    def _load_model(self):
        try:
            return joblib.load(self.model_path)
        except FileNotFoundError:
            raise Exception(f"Model not found at {self.model_path}. Run train.py first.")

    def predict(self, input_data: dict):
        """
        Accepts dictionary, converts to DataFrame, returns probability.
        """
        df = pd.DataFrame([input_data])
        
        # Returns probability of Click (Class 1)
        prob = self.model.predict_proba(df)[:, 1][0]
        return prob