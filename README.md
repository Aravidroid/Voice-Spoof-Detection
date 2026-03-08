# 🎙️ Voice Spoofing Detection using Machine Learning

A web-based system that detects whether an uploaded voice recording is **real or AI-generated (spoofed)** using **audio signal processing and machine learning**.

This project extracts **MFCC (Mel-Frequency Cepstral Coefficients)** from audio signals and uses a **Neural Network (MLPClassifier)** to classify voices as **Real or Fake**.

The system also includes a **Flask web application** that allows users to upload audio files and receive instant predictions.

---

# 🚀 Features

* Detects **AI-generated (Deepfake) voices**
* Extracts **MFCC audio features**
* Uses **Neural Network classification**
* Web interface for **easy audio upload**
* Dataset preprocessing for **efficient training**
* Confusion matrix and classification report for evaluation

---

# 📊 Dataset

This project uses the **Deep Voice / Deepfake Voice Recognition Dataset** from Kaggle.

Dataset link:

https://www.kaggle.com/datasets/birdy654/deep-voice-deepfake-voice-recognition

The dataset contains:

* Real human voice recordings
* AI-generated spoofed voice samples

To make training possible on a laptop, the audio files were **trimmed into smaller segments**.

---

# 🧠 Machine Learning Pipeline

```
Audio Dataset
      │
      ▼
Audio Preprocessing
(trim.py)
      │
      ▼
MFCC Feature Extraction
(librosa)
      │
      ▼
Feature Normalization
(StandardScaler)
      │
      ▼
Neural Network Model
(MLPClassifier)
      │
      ▼
Prediction
Real Voice / Fake Voice
```

---

# 📁 Project Structure

```
Voice-Spoof-Detection
│
├── train.py
├── app.py
├── trim.py
│
├── voice_spoof_model.pkl
├── scaler.pkl
│
├── AUDIO_REAL_SHORT
├── AUDIO_FAKE_SHORT
│
├── uploads
│
├── templates
│      └── index.html
│
├── static
│      └── style.css
│
└── README.md
```

---

# ⚙️ Installation

Clone the repository:

```
git clone https://github.com/yourusername/voice-spoof-detection.git
cd voice-spoof-detection
```

Install dependencies:

```
pip install -r requirements.txt
```

Required libraries include:

```
flask
librosa
numpy
scikit-learn
matplotlib
seaborn
joblib
soundfile
```

---

# 🛠️ Dataset Preparation

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/birdy654/deep-voice-deepfake-voice-recognition

Organize the dataset folders like this:

```
dataset
│
├── AUDIO_REAL
└── AUDIO_FAKE
```

Because long audio files slow down training, the dataset was **split into smaller audio segments**.

Run:

```
python trim.py
```

This will generate trimmed audio clips for faster model training.

---

# 🧪 Training the Model

Run:

```
python train.py
```

This will:

* Extract MFCC features
* Train the neural network
* Evaluate performance
* Save the trained model

Output files:

```
voice_spoof_model.pkl
scaler.pkl
```

---

# 🌐 Running the Web Application

Start the Flask server:

```
python app.py
```

Open in browser:

```
http://127.0.0.1:5000
```

Upload an audio file to check whether the voice is **Real or Fake**.

---

# 📈 Model Evaluation

The model outputs:

* Accuracy score
* Classification report
* Confusion matrix visualization

Example output:

```
Accuracy: ~90% (depending on dataset size)
```

---

# 🔬 Technologies Used

* Python
* Flask
* Librosa
* Scikit-learn
* NumPy
* Seaborn
* Matplotlib

---

# 🛡️ Applications

Voice spoof detection systems are important for:

* Voice authentication systems
* Deepfake detection
* Fraud prevention
* Biometric security
* AI voice verification

---

# 📌 Future Improvements

Possible upgrades for this project:

* CNN-based spectrogram deep learning model
* Real-time microphone detection
* Transformer-based audio classification
* Larger deepfake datasets
* REST API deployment

---

# 👨‍💻 Author

**Aravind Annamalai A**

Cybersecurity & AI Enthusiast
Interested in **AI Security, Deepfake Detection, and Machine Learning Research**.
