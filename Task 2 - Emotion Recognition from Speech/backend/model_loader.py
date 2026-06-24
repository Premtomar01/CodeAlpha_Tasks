import os
import json

# Check for TensorFlow availability
HAS_TENSORFLOW = False
try:
    import tensorflow as tf
    HAS_TENSORFLOW = True
except ImportError:
    pass

import joblib

def get_project_root():
    """
    Returns the absolute path to the project root.
    """
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def load_emotion_model():
    """
    Loads and returns the model along with a string indicating the engine type:
    ('tensorflow' or 'scikit-learn').
    """
    root = get_project_root()
    h5_path = os.path.join(root, "models", "emotion_model.h5")
    pkl_path = os.path.join(root, "models", "emotion_model.pkl")
    
    # 1. Attempt loading TensorFlow Keras model
    if HAS_TENSORFLOW and os.path.exists(h5_path):
        try:
            print("Loading TensorFlow Keras model...")
            model = tf.keras.models.load_model(h5_path)
            return model, "tensorflow"
        except Exception as e:
            print(f"TensorFlow load failed: {e}. Checking for pickle fallback.")
            
    # 2. Attempt loading Scikit-Learn model
    if os.path.exists(pkl_path):
        try:
            print("Loading Scikit-Learn PKL model...")
            model = joblib.load(pkl_path)
            return model, "scikit-learn"
        except Exception as e:
            raise RuntimeError(f"Error loading Scikit-Learn model from {pkl_path}: {e}")
            
    # 3. Model not found error
    raise FileNotFoundError(
        f"No trained model weights found in 'models/'. "
        f"Please run the training script first: python training/train_model.py"
    )

def load_emotion_labels():
    """
    Loads and returns the label list to map model class index output to emotion name.
    """
    root = get_project_root()
    labels_path = os.path.join(root, "models", "emotion_labels.json")
    
    if not os.path.exists(labels_path):
        print(f"Warning: Label config not found at '{labels_path}'. Using default classes.")
        return ["Angry", "Calm", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
        
    try:
        with open(labels_path, "r") as f:
            labels = json.load(f)
        return labels
    except Exception as e:
        print(f"Error reading labels file: {e}. Using default classes.")
        return ["Angry", "Calm", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
