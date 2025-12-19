import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "integration_logs.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")

os.makedirs(MODEL_DIR, exist_ok=True)
df = pd.read_csv(DATA_PATH)
df.fillna(method="ffill", inplace=True)

df["is_error"] = df["severity"].apply(lambda x: 1 if x == "ERROR" else 0)
df["high_duration"] = df["duration_ms"].apply(lambda x: 1 if x > 5000 else 0)

df = pd.get_dummies(
    df,
    columns=[
        "connector_type",
        "source_system",
        "destination_system",
        "severity"
    ]
)

X = df.drop("incident_label", axis=1)
y = df["incident_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, os.path.join(MODEL_DIR, "integration_model.pkl"))
joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "feature_columns.pkl"))

print("✅ Model training completed and saved successfully.")
print("Feature count:", len(X.columns))
print("Features:", list(X.columns))
