import io
import sys
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Ensure the root of the project is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from backend.predict import predict_emotion

app = FastAPI(
    title="Speech Emotion Recognition API",
    description="A Deep Learning production API for classifying speech audio files into human emotions.",
    version="1.0.0"
)

# Configure CORS for flexibility and integration with potential client frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def index():
    """
    Root endpoint serving basic service metadata.
    """
    return {
        "status": "online",
        "service": "Speech Emotion Recognition Backend",
        "endpoints": {
            "predict": "POST /predict"
        }
    }

@app.get("/health")
def health_check():
    """
    Health check endpoint for checking the status of the prediction service.
    """
    from backend.predict import model_loaded
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    POST endpoint accepting a .wav audio file and returning the predicted emotion.
    """
    # 1. Validate file extension
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a valid .wav file."
        )
        
    try:
        # 2. Read raw binary content of the file
        content = await file.read()
        audio_stream = io.BytesIO(content)
        
        # 3. Perform prediction
        emotion, confidence_or_err = predict_emotion(audio_stream)
        
        # 4. Handle prediction errors
        if emotion is None:
            raise HTTPException(status_code=500, detail=confidence_or_err)
            
        # 5. Return JSON payload
        return {
            "emotion": emotion,
            "confidence": round(confidence_or_err, 2)
        }
        
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred during audio processing: {str(e)}"
        )
