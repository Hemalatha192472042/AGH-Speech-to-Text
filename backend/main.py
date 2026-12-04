
import os
import tempfile
import base64

from fastapi import (
    FastAPI, WebSocket, WebSocketDisconnect,
    UploadFile, File, HTTPException
)
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from groq import Groq
from dotenv import load_dotenv
import edge_tts

# Load environment variables
load_dotenv()

# Create FastAPI application
app = FastAPI(
    title="AGH Real-Time AI Speech Assistant",
    description="AI-powered speech assistant",
    version="1.1.0"
)

# Allow frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5173",
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Speech recognition model
model = None


def get_model():
    global model

    if model is None:
        model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8"
        )

    return model


# Home endpoint
@app.get("/")
async def home():
    return {
        "message": "Welcome to AGH Speech Assistant!",
        "status": "Backend is running successfully"
    }


# Health endpoint
@app.get("/health")
async def health():
    return {"status": "healthy"}


# WebSocket connection
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            message = await websocket.receive_text()
            await websocket.send_text(
                f"Backend received: {message}"
            )

    except WebSocketDisconnect:
        print("Client disconnected")


# Speech-to-text endpoint
@app.post("/transcribe")
def transcribe_audio(file: UploadFile = File(...)):
    audio_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".webm"
        ) as temp:
            temp.write(file.file.read())
            audio_path = temp.name

        speech_model = get_model()

        segments, info = speech_model.transcribe(
            audio_path,
            beam_size=5
        )

        transcription = " ".join(
            segment.text.strip() for segment in segments
        )

        return {
            "transcription": transcription,
            "language": info.language
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Transcription error: {str(e)}"
        )

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


# AI response endpoint using Groq
@app.post("/chat")
async def chat(data: dict):

    question = data.get("question", "")

    if not question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Groq API key is missing. Check your .env file."
        )

    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful AI assistant. "
                        "Understand technical questions and "
                        "give clear, accurate and simple answers."
                    )
                },
                {
                    "role": "user",
                    "content": question
                }
            ]
        )

        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"AI response error: {str(e)}"
        )


# Text-to-speech endpoint with word timings
@app.post("/speak")
async def speak(data: dict):

    text = data.get("text", "").strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Speech text cannot be empty"
        )

    if len(text) > 3000:
        raise HTTPException(
            status_code=400,
            detail="Speech text is too long."
        )

    try:
        communicate = edge_tts.Communicate(
            text,
            voice="en-US-AriaNeural",
            rate="-5%",
            boundary="WordBoundary"
        )

        audio_data = bytearray()
        words = []
        word_times = []
        word_durations = []

        async for chunk in communicate.stream():

            if chunk["type"] == "audio":
                audio_data.extend(chunk["data"])

            elif chunk["type"] == "WordBoundary":
                words.append(chunk["text"])
                word_times.append(chunk["offset"] / 10000)
                word_durations.append(chunk["duration"] / 10000)

        if not audio_data:
            raise Exception("No audio was generated.")

        return {
            "audio": base64.b64encode(audio_data).decode("utf-8"),
            "words": words,
            "wtimes": word_times,
            "wdurations": word_durations
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Speech generation error: {str(e)}"
        )
