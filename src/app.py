from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .predict import CTRPredictor

app = FastAPI(title="CTR Prediction Service")

# Initialize model on startup (Global state)
predictor = CTRPredictor()

# Define Input Schema (Complete Criteo features)
class AdRequest(BaseModel):
    # 13 Integer/Numeric features
    I1: int = 0
    I2: int = 0
    I3: int = 0
    I4: int = 0
    I5: int = 0
    I6: int = 0
    I7: int = 0
    I8: int = 0
    I9: int = 0
    I10: int = 0
    I11: int = 0
    I12: int = 0
    I13: int = 0
    
    # 26 Categorical features
    C1: str = ""
    C2: str = ""
    C3: str = ""
    C4: str = ""
    C5: str = ""
    C6: str = ""
    C7: str = ""
    C8: str = ""
    C9: str = ""
    C10: str = ""
    C11: str = ""
    C12: str = ""
    C13: str = ""
    C14: str = ""
    C15: str = ""
    C16: str = ""
    C17: str = ""
    C18: str = ""
    C19: str = ""
    C20: str = ""
    C21: str = ""
    C22: str = ""
    C23: str = ""
    C24: str = ""
    C25: str = ""
    C26: str = ""

@app.post("/predict_ctr")
def predict_click(request: AdRequest):
    try:
        data = request.dict()
        probability = predictor.predict(data)
        
        return {
            "click_probability": float(probability),
            "serve_ad": bool(probability > 0.5) # Convert numpy bool to Python bool
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))