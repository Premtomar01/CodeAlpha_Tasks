import os
import sys
import glob
import numpy as np
import scipy.io.wavfile as wav

# Add project root to sys.path so we can import the feature extractor
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.feature_extractor import extract_mfcc

# RAVDESS Emotion mapping
EMOTION_MAPPING = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fear",
    "07": "Disgust",
    "08": "Surprise"
}

def generate_mock_ravdess_dataset(dataset_path):
    """
    Generates a small mock RAVDESS dataset with synthetic WAV files
    to allow the training pipeline to run out-of-the-box.
    """
    print("RAVDESS dataset directory is empty or missing.")
    print("Generating synthetic mock RAVDESS dataset for training...")
    
    os.makedirs(dataset_path, exist_ok=True)
    
    # Generate synthetic samples for 10 actors (5 male, 5 female)
    # Each actor will speak each of the 8 emotions twice
    for actor_id in range(1, 11):
        actor_dir = os.path.join(dataset_path, f"Actor_{actor_id:02d}")
        os.makedirs(actor_dir, exist_ok=True)
        
        for emotion_code in EMOTION_MAPPING.keys():
            for repetition in range(1, 3):
                # Format: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor
                # e.g., 03-01-03-01-01-01-01.wav
                filename = f"03-01-{emotion_code}-01-01-{repetition:02d}-{actor_id:02d}.wav"
                file_path = os.path.join(actor_dir, filename)
                
                # Generate synthetic audio wave (frequency based on emotion to make classes distinct)
                sr = 22050
                duration = 2.0
                t = np.linspace(0, duration, int(sr * duration), endpoint=False)
                
                # Dynamic wave with class-specific frequency
                base_freq = 150 + int(emotion_code) * 40
                y = 0.5 * np.sin(2 * np.pi * base_freq * t)
                
                # Add envelope decay
                y = y * np.exp(-1.5 * t)
                
                # Add some Gaussian noise
                noise = np.random.normal(0, 0.05, len(t))
                y = y + noise
                
                # Clip to safe amplitude bounds
                y = np.clip(y, -1.0, 1.0)
                
                # Convert to 16-bit PCM and write to disk
                y_int16 = (y * 32767).astype(np.int16)
                wav.write(file_path, sr, y_int16)
                
    print(f"Generated 160 synthetic WAV files in '{dataset_path}' successfully.")

def load_ravdess_dataset(dataset_path="data/ravdess"):
    """
    Scans dataset_path for WAV files, parses RAVDESS labels,
    and extracts MFCC features. Generates mock dataset if none found.
    """
    # Check if dataset exists and contains WAV files
    wav_pattern = os.path.join(dataset_path, "**", "*.wav")
    wav_files = glob.glob(wav_pattern, recursive=True)
    
    if len(wav_files) == 0:
        generate_mock_ravdess_dataset(dataset_path)
        wav_files = glob.glob(wav_pattern, recursive=True)
        
    print(f"Found {len(wav_files)} audio files in '{dataset_path}'.")
    print("Extracting features (MFCC)... This might take a few moments.")
    
    features = []
    labels = []
    
    count = 0
    for file_path in wav_files:
        filename = os.path.basename(file_path)
        parts = filename.split('-')
        
        # RAVDESS files must have at least 7 parts separated by '-'
        if len(parts) >= 7:
            emotion_code = parts[2]
            if emotion_code in EMOTION_MAPPING:
                emotion = EMOTION_MAPPING[emotion_code]
                
                # Extract features
                feat = extract_mfcc(file_path)
                if feat is not None:
                    features.append(feat)
                    labels.append(emotion)
                    
        count += 1
        if count % 50 == 0:
            print(f"Processed {count}/{len(wav_files)} files...")
            
    features = np.array(features)
    labels = np.array(labels)
    
    print(f"Dataset extraction completed. Features shape: {features.shape}, Labels shape: {labels.shape}")
    return features, labels
