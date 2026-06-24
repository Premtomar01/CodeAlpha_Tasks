import numpy as np
from backend.feature_extractor import extract_mfcc
from backend.model_loader import load_emotion_model, load_emotion_labels

# Load model and labels globally to avoid reloading on every request
try:
    model, model_type = load_emotion_model()
    labels = load_emotion_labels()
    model_loaded = True
    print(f"Loaded prediction model successfully (Engine: {model_type}).")
except Exception as e:
    model = None
    model_type = None
    labels = None
    model_loaded = False
    print(f"Warning: Model could not be pre-loaded: {e}")
    print("Will attempt lazy loading on the first request.")

def predict_emotion(file_input):
    """
    Extracts features from an audio input stream or path, runs model inference
    (using either TensorFlow CNN or Scikit-Learn MLP), and returns the
    predicted emotion and confidence percentage.
    
    Args:
        file_input: File path, file-like object, or bytes.
        
    Returns:
        tuple: (emotion_name, confidence_percentage) or (None, error_message)
    """
    global model, model_type, labels, model_loaded
    
    # Attempt lazy loading if the model is not loaded yet
    if not model_loaded:
        try:
            model, model_type = load_emotion_model()
            labels = load_emotion_labels()
            model_loaded = True
            print(f"Lazy loaded model successfully (Engine: {model_type}).")
        except Exception as e:
            return None, f"Inference model is unavailable. Ensure training is complete. Error: {e}"
            
    # 1. Extract MFCC features (shape: (128, 40))
    features = extract_mfcc(file_input)
    if features is None:
        return None, "Feature extraction failed. Please upload a valid WAV file."
        
    try:
        # 2. Run prediction depending on model engine type
        if model_type == "tensorflow":
            # Add batch dimension: (128, 40) -> (1, 128, 40)
            input_data = np.expand_dims(features, axis=0)
            predictions = model.predict(input_data, verbose=0)[0]
        else:
            # Flatten feature matrix: (128, 40) -> (5120,) and add batch dimension -> (1, 5120)
            input_data = features.flatten().reshape(1, -1)
            predictions = model.predict_proba(input_data)[0]
            
        # 3. Parse highest probability class
        class_idx = np.argmax(predictions)
        confidence = float(predictions[class_idx] * 100)
        emotion = labels[class_idx]
        
        return emotion, confidence
    except Exception as e:
        return None, f"Error during model prediction: {e}"
