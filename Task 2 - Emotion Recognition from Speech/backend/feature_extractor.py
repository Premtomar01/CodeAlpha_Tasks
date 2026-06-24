import os
import librosa
import soundfile as sf
import numpy as np

def extract_mfcc(file_input, max_len=128, n_mfcc=40):
    """
    Extracts MFCC features from an audio file path, file-like object, or bytes.
    Standardizes sample rate to 22050 Hz and pads/truncates features to (max_len, n_mfcc).
    
    Args:
        file_input: Path to file, file-like object, or bytes.
        max_len (int): Number of time frames to pad or truncate.
        n_mfcc (int): Number of Mel-Frequency Cepstral Coefficients to extract.
        
    Returns:
        np.ndarray: MFCC features of shape (max_len, n_mfcc) or None if error.
    """
    try:
        # Check if the input is a path or a stream
        if isinstance(file_input, (str, bytes, os.PathLike)) and os.path.exists(file_input):
            # Load audio using librosa
            y, sr = librosa.load(file_input, sr=22050, duration=3.0)
        else:
            # It's a file-like object or bytes stream
            # Ensure seek is at 0 if possible
            if hasattr(file_input, "seek"):
                file_input.seek(0)
            data, sr = sf.read(file_input)
            
            # If multi-channel, convert to mono
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)
                
            # Resample to 22050 Hz if necessary
            if sr != 22050:
                y = librosa.resample(data, orig_sr=sr, target_sr=22050)
                sr = 22050
            else:
                y = data
                
            # Limit to 3 seconds of audio
            max_samples = int(3.0 * sr)
            if len(y) > max_samples:
                y = y[:max_samples]
        
        # If signal is empty or invalid, return None
        if len(y) == 0:
            return None
            
        # Extract MFCCs (shape: n_mfcc, time_frames)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        
        # Pad or truncate along the time axis (axis 1)
        if mfcc.shape[1] < max_len:
            pad_width = max_len - mfcc.shape[1]
            mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :max_len]
            
        # Transpose so shape is (time_frames, n_mfcc), e.g., (128, 40)
        return mfcc.T
    except Exception as e:
        print(f"Error extracting MFCC features: {e}")
        return None
