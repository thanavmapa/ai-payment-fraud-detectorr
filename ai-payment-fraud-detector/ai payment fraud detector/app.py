import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

MODEL_FILE = Path(__file__).parent / "fraud_model.pkl"
if not MODEL_FILE.exists():
    raise SystemExit("fraud_model.pkl not found. Run this first: python train_model.py")

NUMBER_FIELDS = ["amount", "time"]
TEXT_FIELDS = ["location", "merchant", "device"]

app = Flask(__name__)
model = joblib.load(MODEL_FILE)


def find_problem(data):
    """Return a message saying what is wrong with the request, or None."""
    if not isinstance(data, dict):
        return "Send a JSON object"
    missing = [name for name in NUMBER_FIELDS + TEXT_FIELDS if name not in data]
    if missing:
        return "Missing: " + ", ".join(missing)
    for name in NUMBER_FIELDS:
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return f"{name} must be a number"
    if data["amount"] < 0:
        return "amount cannot be negative"
    if not 0 <= data["time"] < 24:
        return "time must be an hour from 0 to 23"
    for name in TEXT_FIELDS:
        if not isinstance(data[name], str):
            return f"{name} must be text"
    return None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    problem = find_problem(data)
    if problem:
        return jsonify({"error": problem}), 400

    row = pd.DataFrame([{name: data[name] for name in NUMBER_FIELDS + TEXT_FIELDS}])
    chance = float(model.predict_proba(row)[0][1])
    return jsonify({"fraud": chance >= 0.5, "chance": round(chance, 2)})


if __name__ == "__main__":
    app.run()
