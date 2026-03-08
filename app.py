from flask import Flask, render_template, request
import librosa
import numpy as np
import joblib
import os

app = Flask(__name__)

model = joblib.load("voice_spoof_model.pkl")
scaler = joblib.load("scaler.pkl")
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def extract_features(file):
    audio, sr = librosa.load(file, res_type='kaiser_fast')
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["audio"]
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    features = extract_features(path).reshape(1, -1)
    features = scaler.transform(features)
    prediction = model.predict(features)

    result = "Fake Voice" if prediction[0] == 1 else "Real Voice"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)