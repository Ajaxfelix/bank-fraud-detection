import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent

print("Loading a smaller dataset...")

data = pd.read_csv(
    BASE_DIR / "PS_20174392719_1491204439457_log.csv",
    nrows=100000
)

features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

X = data[features].copy()
y = data["isFraud"]

X = pd.get_dummies(X, columns=["type"])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training model...")

model = RandomForestClassifier(
    n_estimators=30,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

joblib.dump(model, BASE_DIR / "fraud_model.pkl")
joblib.dump(X.columns.tolist(), BASE_DIR / "model_columns.pkl")

print("\nModel trained and saved successfully!")