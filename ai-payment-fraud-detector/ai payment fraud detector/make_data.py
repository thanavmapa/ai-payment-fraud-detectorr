"""Makes data/transactions.csv: made-up transactions, not real ones."""
import random
from pathlib import Path

import pandas as pd

ROWS = 2000
FRAUD_SHARE = 0.15
random.seed(42)


def make_transaction():
    fraud = random.random() < FRAUD_SHARE
    # Fraud is more often large, at night, abroad and with an unknown merchant, but not always.
    odd = 0.75 if fraud else 0.08
    return {
        "amount": round(random.lognormvariate(10.3 if random.random() < odd else 6.8, 0.9)),
        "location": random.choice(["US", "UK", "AE"]) if random.random() < odd else "IN",
        "time": random.randint(0, 5) if random.random() < odd else random.randint(6, 23),
        "merchant": "Unknown" if random.random() < odd else random.choice(["Amazon", "Flipkart", "Swiggy", "Myntra", "Zomato"]),
        "device": "Desktop" if random.random() < (0.5 if fraud else 0.2) else "Mobile",
        "fraud": int(fraud),
    }


file = Path(__file__).parent / "data" / "transactions.csv"
pd.DataFrame([make_transaction() for _ in range(ROWS)]).to_csv(file, index=False)
print(f"Saved {ROWS} made-up transactions in {file.name}")
