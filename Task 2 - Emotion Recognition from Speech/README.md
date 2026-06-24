# VibeSense — Speech Emotion Recognition System

VibeSense is an end-to-end Speech Emotion Recognition (SER) system that classifies human emotions from speech audio recordings. Built with Python using Speech Signal Processing and a 1D Convolutional Neural Network (CNN) in TensorFlow/Keras, this project provides a production-ready FastAPI backend and a premium Streamlit frontend interface.

## 🎙️ Project Overview

Emotion recognition from speech plays an important role in modern applications such as call center analytics, mental health assessment, virtual assistants, and human-computer interaction (HCI). VibeSense analyzes voice prosody (inflection, pitch, tone, energy) by extracting **Mel-Frequency Cepstral Coefficients (MFCCs)**, which are mapped to emotional states using a deep convolutional network.

## ✨ Features

- **Deep Learning Model**: 1D CNN built with TensorFlow/Keras incorporating Batch Normalization, MaxPooling, and Dropout regularization.
- **Audio Preprocessing**: Automatic standardization (22050 Hz sampling rate, 3.0s duration limits, mono conversion) and 40-coefficient MFCC extraction using `librosa`.
- **FastAPI Backend**: A lightweight, high-performance web API providing `/predict` (accepting audio uploads) and `/health` endpoints.
- **Streamlit Frontend**: Clean, dark-mode, glassmorphic UI displaying:
  - Interactive audio playback player.
  - Custom Matplotlib charts plotting the raw wave amplitude.
  - Spectrogram visualizing the MFCC features across time frames.
  - Colored emotion badges and confidence score progress bars.
- **Mock Dataset Fallback**: The training pipeline automatically generates synthetic audio files if the RAVDESS dataset is not downloaded yet, allowing the backend and frontend to be executed immediately.

## 📊 Dataset Information

This project is trained using the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset:
- Includes 24 professional actors (12 male, 12 female) vocalizing emotional statements in neutral, calm, happy, sad, angry, fearful, surprise, and disgust expressions.
- Files are named in a 7-part hyphen-separated code (e.g., `03-01-05-01-02-01-02.wav`), where the third value encodes the emotional class:
  - `01` = Neutral
  - `02` = Calm
  - `03` = Happy
  - `04` = Sad
  - `05` = Angry
  - `06` = Fear
  - `07` = Disgust
  - `08` = Surprise

## 🛠️ Project Structure

```
Emotion-Recognition/
│
├── backend/
│   ├── main.py                # FastAPI entrypoint & router
│   ├── predict.py             # Inference management
│   ├── feature_extractor.py   # Librosa MFCC audio preprocessor
│   ├── model_loader.py        # Model/label configuration loader
│   └── requirements.txt       # Backend specific dependencies
│
├── frontend/
│   └── app.py                 # Streamlit client application & plots
│
├── training/
│   ├── train_model.py         # 1D CNN architecture, training & evaluation
│   └── dataset_loader.py      # Recursive RAVDESS parsing & mock generation
│
├── models/
│   ├── emotion_model.h5       # Saved trained model weights
│   ├── emotion_labels.json    # Encoded emotion labels mapping
│   └── training_history.png   # Learning curve plot (Acc/Loss)
│
├── data/
│   └── ravdess/               # RAVDESS actor directories
│
├── README.md                  # Project documentation
├── requirements.txt           # Project-wide dependencies
└── .gitignore                 # Version control exclusions
```

---

## 🚀 Installation & Setup

### Prerequisite
Ensure you have **Python 3.8 to 3.11** installed.

### 1. Clone & Set Up Virtual Environment
```bash
# Clone the repository
git clone https://github.com/your-username/Emotion-Recognition.git
cd Emotion-Recognition

# Create and activate virtual environment
python -m venv venv
# On Windows (PowerShell):
venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Project Dependencies
```bash
pip install -r requirements.txt
```

---

## 🏋️ Training the Model

If you have downloaded the original RAVDESS dataset, extract the contents (actor directories) directly into `data/ravdess/` so that the path looks like `data/ravdess/Actor_01/03-01-...wav`.

If the `data/ravdess/` folder is empty or absent, **the script will automatically generate 160 synthetic WAV files** (10 mock actors, 8 emotions, 2 repetitions) to let the pipeline execute end-to-end.

To start training, execute:
```bash
python training/train_model.py
```
This script will:
1. Scan audio files in `data/ravdess/` (or generate mock WAVs if none exist).
2. Extract MFCC features.
3. Encode labels and save class indices to `models/emotion_labels.json`.
4. Perform an 80/20 train-validation split.
5. Compile and train the 1D CNN for up to 40 epochs (early stopping enabled).
6. Save the best weights to `models/emotion_model.h5`.
7. Generate loss/accuracy graphs as `models/training_history.png`.

---

## 🖥️ Running the Application

To run the complete system, you must launch both the backend API and the frontend dashboard in separate terminal windows.

### 1. Run the FastAPI Backend
Start the backend web server on `http://localhost:8000`:
```bash
python -m uvicorn backend.main:app --reload
```

### 2. Run the Streamlit Frontend
In a new terminal window (with the virtual environment active), start the user dashboard:
```bash
streamlit run frontend/app.py
```
Your browser will automatically launch the Streamlit frontend at `http://localhost:8501`.

---

## 🖼️ Application UI Walkthrough

1. **Upload Section**: Drop any `.wav` speech recording into the file uploader.
2. **Signal Visualizations**: Observe the dynamic plots showing the waveform shape and MFCC spectrogram indicating spectral energy across time frames.
3. **Prediction Dashboard**: The backend processes features, runs inference, and displays a prominent colored badge showing the predicted emotion alongside the neural network's confidence percentage.

---

## 🔮 Future Enhancements

- **Ensemble Features**: Incorporate Chroma, Spectral Contrast, Zero Crossing Rate (ZCR), and Mel-Spectrogram features to improve classification performance.
- **Real-Time Recording**: Add Streamlit microphone component allowing users to record their voice live in the browser.
- **Transformer Networks**: Migrate the 1D CNN backbone to a pre-trained Speech Transformer (e.g., wav2vec 2.0) for state-of-the-art accuracy.
