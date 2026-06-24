import io
import os
import requests
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf
import streamlit as st

# Configure Streamlit page layout
st.set_page_config(
    page_title="VibeSense - Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend API configuration
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8001")

# Emotion styling details (colors, emojis, and explanations)
EMOTION_STYLING = {
    "Neutral": {
        "color": "#9E9E9E",
        "emoji": "😐",
        "desc": "A state of balance and calm, showing no distinct emotional bias or arousal."
    },
    "Calm": {
        "color": "#00897B",
        "emoji": "😌",
        "desc": "A serene, peaceful state indicating comfort, security, and low-arousal control."
    },
    "Happy": {
        "color": "#FDD835",
        "emoji": "😊",
        "desc": "Expressing joy, lighthearted excitement, positive energy, and content."
    },
    "Sad": {
        "color": "#1E88E5",
        "emoji": "😢",
        "desc": "Indicating distress, vulnerability, quiet reflection, or a low-energy state."
    },
    "Angry": {
        "color": "#E53935",
        "emoji": "😠",
        "desc": "A high-arousal state showing frustration, defensive response, or strong disapproval."
    },
    "Fear": {
        "color": "#8E24AA",
        "emoji": "😨",
        "desc": "Expressing apprehension, high alertness, stress, or anxiety."
    },
    "Disgust": {
        "color": "#43A047",
        "emoji": "🤢",
        "desc": "Strong disapproval, physical or emotional aversion, or rejection of a stimulus."
    },
    "Surprise": {
        "color": "#D81B60",
        "emoji": "😲",
        "desc": "A sudden high-arousal response to an unexpected event or statement."
    }
}

# Inject custom CSS for premium layout, typography, and glassmorphism styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161b22 100%);
    }
    
    .main-header {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 30px;
        margin-bottom: 25px;
        backdrop-filter: blur(12px);
    }
    
    .card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        backdrop-filter: blur(8px);
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 255, 255, 0.1);
    }
    
    .badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
        letter-spacing: 0.5px;
        margin-bottom: 12px;
    }
    
    .status-online {
        color: #4CAF50;
        font-weight: bold;
    }
    
    .status-offline {
        color: #F44336;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check backend API health
def check_backend_health():
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=2)
        if response.status_code == 200:
            data = response.json()
            if data.get("model_loaded", False):
                return "online_healthy"
            return "online_no_model"
    except Exception:
        pass
    return "offline"

# Generate Waveform and MFCC plots
def generate_audio_plots(audio_bytes):
    try:
        audio_stream = io.BytesIO(audio_bytes)
        data, sr = sf.read(audio_stream)
        
        # Convert stereo to mono if necessary
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)
            
        # Waveform Plot
        fig_wave, ax_wave = plt.subplots(figsize=(10, 2.8), facecolor='#0e1117')
        ax_wave.set_facecolor('#0e1117')
        librosa.display.waveshow(data, sr=sr, ax=ax_wave, color='#1E88E5', alpha=0.85)
        ax_wave.set_title("Audio Signal Waveform", color='white', fontsize=12, fontweight='bold', pad=10)
        ax_wave.tick_params(colors='white', labelsize=9)
        ax_wave.set_xlabel("Time (s)", color='white', fontsize=10)
        ax_wave.set_ylabel("Amplitude", color='white', fontsize=10)
        for spine in ax_wave.spines.values():
            spine.set_color('#2e3440')
        ax_wave.grid(True, color='#21252b', linestyle='--', alpha=0.5)
        plt.tight_layout()
        
        # Standardize samplerate for MFCC extract
        if sr != 22050:
            y = librosa.resample(data, orig_sr=sr, target_sr=22050)
            sr = 22050
        else:
            y = data
            
        # MFCC Spectrogram Plot
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        fig_mfcc, ax_mfcc = plt.subplots(figsize=(10, 3.2), facecolor='#0e1117')
        ax_mfcc.set_facecolor('#0e1117')
        img = librosa.display.specshow(mfcc, x_axis='time', sr=sr, ax=ax_mfcc, cmap='viridis')
        ax_mfcc.set_title("Mel-Frequency Cepstral Coefficients (MFCC) Spectrogram", color='white', fontsize=12, fontweight='bold', pad=10)
        ax_mfcc.tick_params(colors='white', labelsize=9)
        ax_mfcc.set_xlabel("Time (s)", color='white', fontsize=10)
        ax_mfcc.set_ylabel("MFCC Coefficients", color='white', fontsize=10)
        for spine in ax_mfcc.spines.values():
            spine.set_color('#2e3440')
        
        # Colored bar
        cbar = fig_mfcc.colorbar(img, ax=ax_mfcc, pad=0.02)
        cbar.ax.yaxis.set_tick_params(color='white')
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
        plt.tight_layout()
        
        return fig_wave, fig_mfcc
    except Exception as e:
        st.error(f"Failed to generate signal plots: {e}")
        return None, None

# Sidebar interface
with st.sidebar:
    st.image("https://img.icons8.com/nolan/128/voice-recognition.png", width=70)
    st.markdown("## VibeSense Panel")
    st.markdown("VibeSense analyses speech vocal attributes (prosody) using deep convolutional neural networks to predict human emotional states.")
    st.markdown("---")
    
    # Show Backend health status
    st.markdown("### API Connection Status")
    status = check_backend_health()
    if status == "online_healthy":
        st.markdown('<span class="status-online">🟢 API Backend: ONLINE</span>', unsafe_allow_html=True)
        st.caption(f"Connected to {BACKEND_URL}")
    elif status == "online_no_model":
        st.markdown('<span class="status-online">🟡 API Backend: ONLINE (No Model loaded)</span>', unsafe_allow_html=True)
        st.caption("Please run `python training/train_model.py` to create the neural network weights.")
    else:
        st.markdown('<span class="status-offline">🔴 API Backend: OFFLINE</span>', unsafe_allow_html=True)
        st.caption(f"Cannot resolve service at {BACKEND_URL}. Check if the FastAPI service is running.")
        
    st.markdown("---")
    st.markdown("### Supported Emotion Classes")
    cols = st.columns(2)
    emotions_list = list(EMOTION_STYLING.keys())
    for index, emotion in enumerate(emotions_list):
        col = cols[index % 2]
        style = EMOTION_STYLING[emotion]
        col.markdown(f"{style['emoji']} **{emotion}**")

# Top Header banner
st.markdown("""
<div class="main-header">
    <h1 style='margin:0; font-weight:700; color:white; font-size:2.4rem;'>🎙️ VibeSense — Speech Emotion Recognition</h1>
    <p style='margin:10px 0 0 0; color:#8b949e; font-size:1.1rem;'>Analyze and classify emotional prosody in speech recordings using Speech Signal Processing and 1D Convolutional Neural Networks.</p>
</div>
""", unsafe_allow_html=True)

col_left, col_right = st.columns([6, 5], gap="large")

with col_left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top:0; color:white;'>1. Upload Audio Stream</h3>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload a speech WAV recording", type=["wav"], label_visibility="collapsed")
    
    if uploaded_file is not None:
        # Read file bytes
        audio_bytes = uploaded_file.read()
        
        st.markdown("<p style='color:#8b949e; margin-bottom:5px;'>Playback Controller:</p>", unsafe_allow_html=True)
        st.audio(audio_bytes, format="audio/wav")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Display Audio Processing Plots
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("<h3 style='margin-top:0; color:white;'>2. Speech Signal Analysis</h3>", unsafe_allow_html=True)
        
        with st.spinner("Analyzing signal frequency and waveform..."):
            fig_wave, fig_mfcc = generate_audio_plots(audio_bytes)
            if fig_wave and fig_mfcc:
                st.pyplot(fig_wave)
                st.pyplot(fig_mfcc)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Please upload a .wav audio file to start analysis.")
        st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="card" style="height: 100%;">', unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top:0; color:white;'>3. Emotion Recognition Output</h3>", unsafe_allow_html=True)
    
    if uploaded_file is not None:
        if status == "offline":
            st.error("Cannot query predictions: Backend server is offline. Please launch FastAPI backend.")
        elif status == "online_no_model":
            st.warning("Backend API is running, but no trained model weights were found. Please execute the training script: `python training/train_model.py` first.")
        else:
            with st.spinner("Transmitting features and querying neural network..."):
                try:
                    # Prepare file for upload
                    files = {"file": (uploaded_file.name, audio_bytes, "audio/wav")}
                    response = requests.post(f"{BACKEND_URL}/predict", files=files, timeout=10)
                    
                    if response.status_code == 200:
                        res_data = response.json()
                        predicted_emotion = res_data.get("emotion")
                        confidence = res_data.get("confidence", 0.0)
                        
                        if predicted_emotion in EMOTION_STYLING:
                            style = EMOTION_STYLING[predicted_emotion]
                            
                            # Render prediction result card
                            st.markdown(f"""
                            <div style="text-align: center; padding: 25px 0;">
                                <div style="font-size: 5rem; margin-bottom: 10px;">{style['emoji']}</div>
                                <div class="badge" style="background-color: {style['color']}; color: #0e1117;">
                                    {predicted_emotion.upper()}
                                </div>
                                <p style="color: #c9d1d9; font-size: 1.1rem; max-width: 85%; margin: 10px auto;">
                                    "{style['desc']}"
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Display Confidence
                            st.markdown(f"#### Inference Confidence: **{confidence:.1f}%**")
                            # Render standard Streamlit progress bar styled matching the theme or simple colored progress
                            st.progress(int(confidence))
                            
                            # Custom styling message
                            if confidence >= 85:
                                st.success("Confidence is strong! The signature patterns match this emotional profile distinctively.")
                            elif confidence >= 60:
                                st.info("Moderate confidence. Speech signals have attributes matching this emotional class, but may contain blended feelings.")
                            else:
                                st.warning("Low confidence. Vocal tone appears ambiguous or subtle.")
                        else:
                            st.error(f"Unknown emotion returned by server: {predicted_emotion}")
                    else:
                        st.error(f"Inference request failed with code {response.status_code}: {response.text}")
                except Exception as e:
                    st.error(f"API Connection error: {e}")
    else:
        # Empty state when no file uploaded
        st.markdown("""
        <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; height: 300px; color: #8b949e; text-align: center;">
            <img src="https://img.icons8.com/ios/100/8b949e/microphone.png" style="opacity: 0.5; margin-bottom: 20px;" width="60"/>
            <h5>Waiting for audio signal...</h5>
            <p style="font-size: 0.9rem; max-width: 250px;">Upload a .wav file on the left panel to execute emotion recognition models.</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("</div>", unsafe_allow_html=True)
