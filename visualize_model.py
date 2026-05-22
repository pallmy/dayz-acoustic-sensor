import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

DATASET = "ml_training_data.csv"
MODEL = "audio_model.joblib"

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

X = df[FEATURES]
y = df["manual_label"]

model = joblib.load(MODEL)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

pred = model.predict(X_test)

labels = sorted(y.unique())

cm = confusion_matrix(y_test, pred, labels=labels)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(xticks_rotation=45)
plt.title("Audio Classifier Confusion Matrix")
plt.tight_layout()
plt.show()

df["manual_label"].value_counts().plot(kind="bar")
plt.title("Training Samples per Label")
plt.ylabel("Rows")
plt.tight_layout()
plt.show()