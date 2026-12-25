# AI Payment Fraud Detector 💳⚠

A machine learning project that detects fraudulent payment transactions using a Random Forest model.

## Features
- Train ML model
- Fraud prediction API
- Flask backend
- Web page to try it
- REST endpoints
- Ready for fintech demos

## Tech Stack
- Python
- Scikit-learn
- Flask
- Pandas

## How to Run

Install dependencies:

```
pip install -r requirements.txt
```

Train model:

```
python train_model.py
```

Run server:

```
python app.py
```

Then open `http://localhost:5000` and check a payment on the page.

Check one sample transaction from the terminal:

```
python predict.py
```

Or POST to:

`http://localhost:5000/predict`

Body:

```json
{
  "amount": 60000,
  "time": 2,
  "location": "US",
  "merchant": "Unknown",
  "device": "Desktop"
}
```

`time` is the hour of the day, from 0 to 23.

Answer:

```json
{ "fraud": true, "chance": 1.0 }
```

## Good to know

The 2,000 transactions in `data/transactions.csv` are made up by `make_data.py`, so the score only shows that the code works. To use real data, put it in that file with the same columns and train again.
