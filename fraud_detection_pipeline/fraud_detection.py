"""Fraud Detection Pipeline (basic version)
Steps: load data -> split -> preprocess -> train -> evaluate -> save -> predict
Install: pip install pandas numpy scikit-learn joblib
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["amount", "hour", "distance_km", "txns_last_24h"]
CATEGORICAL = ["merchant_type", "is_international"]
TARGET = "is_fraud"


def load_data(n=20000, seed=42):
    """Create sample transactions. Replace with pd.read_csv('your_file.csv')."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "amount": rng.exponential(80, n).round(2),
        "hour": rng.integers(0, 24, n),
        "distance_km": rng.exponential(15, n).round(1),
        "txns_last_24h": rng.poisson(3, n),
        "merchant_type": rng.choice(["grocery", "electronics", "travel", "online"], n),
        "is_international": rng.choice([0, 1], n, p=[0.92, 0.08]),
    })
    # Risky behaviour raises the chance of fraud
    score = (-6 + 1.8 * (df.amount > 200) + 1.5 * (df.hour < 5)
             + 1.6 * (df.distance_km > 40) + 1.2 * (df.txns_last_24h > 5)
             + 1.5 * df.is_international + 0.8 * (df.merchant_type == "online"))
    df[TARGET] = rng.binomial(1, 1 / (1 + np.exp(-score)))
    return df


def build_pipeline():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore"))])
    preprocess = ColumnTransformer([("num", numeric, NUMERIC),
                                    ("cat", categorical, CATEGORICAL)])
    model = RandomForestClassifier(n_estimators=200, max_depth=8,
                                   class_weight="balanced",  # fraud is rare
                                   random_state=42, n_jobs=-1)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(pipeline, X_test, y_test, threshold=0.5):
    prob = pipeline.predict_proba(X_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, digits=3, zero_division=0))
    print(f"ROC-AUC: {roc_auc_score(y_test, prob):.3f}")
    print(f"PR-AUC : {average_precision_score(y_test, prob):.3f}")


def predict_transaction(pipeline, transaction, threshold=0.5):
    prob = pipeline.predict_proba(pd.DataFrame([transaction]))[0, 1]
    return ("FRAUD" if prob >= threshold else "LEGIT"), round(float(prob), 3)


def main():
    df = load_data()
    print(f"Rows: {len(df)}, fraud rate: {df[TARGET].mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        df[NUMERIC + CATEGORICAL], df[TARGET],
        test_size=0.2, stratify=df[TARGET], random_state=42)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    evaluate(pipeline, X_test, y_test)

    joblib.dump(pipeline, "fraud_model.joblib")

    sample = {"amount": 950.0, "hour": 2, "distance_km": 120.0,
              "txns_last_24h": 8, "merchant_type": "online", "is_international": 1}
    print("Sample prediction:", predict_transaction(pipeline, sample))


if __name__ == "__main__":
    main()
