from fastapi import FastAPI
from schemas import UserInput
from preprocessing import preprocess_input
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "model" 

pipeline = joblib.load(next(MODEL_PATH.glob("*.joblib")))

app = FastAPI()

@app.get("/")
def welcome():
    return {"message": "Welcome to churn prediction."}


@app.post("/prediction")
def predict(user_input:UserInput):

    X = preprocess_input(user_input)

    model = pipeline["model"]
    threshold = pipeline["threshold"]

    y_proba = model.predict_proba(X)[:, 1]

    y_pred = (y_proba >= threshold).astype(int)

    return {
    "prediction": "Yes" if y_pred[0] == 1 else "No",
    "churn_probability": float(y_proba[0]),
    "threshold": float(threshold)
    }