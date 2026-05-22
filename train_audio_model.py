import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


DATASET = "ml_training_data.csv"
MODEL_OUT = "audio_model.joblib"

FEATURES = [
    "rms",
    "delta_rms",
    "crest",
    "flatness",
    "pan",
    "peak_freq",
    "bandwidth",
    "zero_cross_rate"
]


df = pd.read_csv(DATASET)

df = df[df["manual_label"] != "unknown"]
df = df.dropna(subset=FEATURES + ["manual_label"])

if len(df) < 20:
    raise RuntimeError(
        f"Not enough labeled data yet. You only have {len(df)} labeled rows."
    )

X = df[FEATURES]
y = df["manual_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, pred))

joblib.dump(model, MODEL_OUT)

print(f"\nSaved model to {MODEL_OUT}")