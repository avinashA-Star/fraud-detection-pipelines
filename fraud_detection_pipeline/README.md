# Fraud Detection Pipeline

Basic pipeline: load data, split, preprocess, train (Random Forest), evaluate, save, predict.

## Run
    pip install -r requirements.txt
    python fraud_detection.py

The model is saved as fraud_model.joblib.

## Note
The data is synthetic, so the scores do not reflect real-world performance.
To use your own data, replace load_data() and update the column names.
