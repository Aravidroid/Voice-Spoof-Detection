import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# Dataset folders
real_path = "AUDIO_REAL_SHORT"
fake_path = "AUDIO_FAKE_SHORT"

features = []
labels = []

# -----------------------------
# Feature Extraction Function
# -----------------------------
def extract_features(file):
    try:
        # Load first 30 seconds only (faster)
        audio, sr = librosa.load(file, duration=30, res_type="kaiser_fast")

        # MFCC feature extraction
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

        # Mean MFCC
        mfcc_scaled = np.mean(mfcc.T, axis=0)

        return mfcc_scaled

    except Exception as e:
        print("Error processing:", file)
        return None


# -----------------------------
# Load REAL voices
# -----------------------------
print("Loading REAL voices...")

for file in os.listdir(real_path):

    if file.lower().endswith((".wav", ".flac", ".mp3")):

        path = os.path.join(real_path, file)

        data = extract_features(path)

        if data is not None:
            features.append(data)
            labels.append(0)  # Real


# -----------------------------
# Load FAKE voices
# -----------------------------
print("Loading FAKE voices...")

for file in os.listdir(fake_path):

    if file.lower().endswith((".wav", ".flac", ".mp3")):

        path = os.path.join(fake_path, file)

        data = extract_features(path)

        if data is not None:
            features.append(data)
            labels.append(1)  # Fake


# -----------------------------
# Convert to numpy
# -----------------------------
X = np.array(features)
y = np.array(labels)

print("\nDataset Summary")
print("Total samples:", len(X))
print("Real samples:", list(y).count(0))
print("Fake samples:", list(y).count(1))


# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


# -----------------------------
# Feature Normalization
# -----------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# -----------------------------
# Neural Network Model
# -----------------------------
model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation="relu",
    solver="adam",
    max_iter=700,
    random_state=42
)

print("\nTraining model...")
model.fit(X_train, y_train)

joblib.dump(model, "voice_spoof_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel saved successfully!")
accuracy = model.score(X_test, y_test)
print("\nModel Accuracy:", accuracy)


# Predictions
y_pred = model.predict(X_test)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Real", "Fake"],
        zero_division=0
    )
)


# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Real", "Fake"],
    yticklabels=["Real", "Fake"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Voice Spoofing Detection Confusion Matrix")
plt.show()