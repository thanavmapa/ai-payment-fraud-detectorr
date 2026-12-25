from pathlib import Path

import joblib
import pandas as pd

MODEL_FILE = Path(__file__).parent / "fraud_model.pkl"
if not MODEL_FILE.exists():
    raise SystemExit("fraud_model.pkl not found. Run this first: python train_model.py")

model = joblib.load(MODEL_FILE)

sample = pd.DataFrame([{
    "amount": 60000,
    "time": 2,
    "location": "US",
    "merchant": "Unknown",
    "device": "Desktop",
}])

if model.predict(sample)[0] == 1:
    print("Fraudulent Transaction")
else:
    print("Legit Transaction")
