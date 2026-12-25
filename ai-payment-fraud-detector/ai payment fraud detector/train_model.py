from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FOLDER = Path(__file__).parent
TEXT_COLUMNS = ["location", "merchant", "device"]
NUMBER_COLUMNS = ["amount", "time"]

# Load dataset
data = pd.read_csv(FOLDER / "data" / "transactions.csv")

X = data[NUMBER_COLUMNS + TEXT_COLUMNS]
y = data["fraud"]

# Train-test split (stratify keeps both fraud and legit rows in each part)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# The model needs numbers, so words like "IN" or "Mobile" are encoded first.
# Words it has never seen are ignored instead of causing an error.
model = Pipeline([
    ("encode", ColumnTransformer(
        [("text", OneHotEncoder(handle_unknown="ignore"), TEXT_COLUMNS)],
        remainder="passthrough",
    )),
    ("forest", RandomForestClassifier(n_estimators=100, random_state=42)),
])
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
print(classification_report(y_test, preds, zero_division=0))

# Save model
joblib.dump(model, FOLDER / "fraud_model.pkl")

print("Model trained and saved as fraud_model.pkl")
