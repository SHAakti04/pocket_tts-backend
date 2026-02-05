
# from fastapi import FastAPI, HTTPException
# from fastapi.responses import StreamingResponse
# from pydantic import BaseModel, Field
# from app.tts_model import PocketTTS
# import logging
# from dotenv import load_dotenv
# from fastapi.middleware.cors import CORSMiddleware
# load_dotenv()
# logging.basicConfig(level=logging.INFO)

# app = FastAPI(title="Pocket TTS API")

# tts_engine = PocketTTS()

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
# class TTSRequest(BaseModel):
#     text: str = Field(..., min_length=1, max_length=5000)
#     volume: float = Field(1.0, ge=0.2, le=3.0)
#     speed: float = Field(1.0, ge=0.5, le=2.0)
#     speaker_id: int = Field(0, ge=0, le=4)


# @app.post("/tts")
# def text_to_speech(request: TTSRequest):
#     if not request.text.strip():
#         raise HTTPException(status_code=400, detail="Text cannot be empty")

#     try:
#         audio_buffer = tts_engine.synthesize(
#             text=request.text,
#             volume=request.volume,
#             speed=request.speed,
#             speaker_id=request.speaker_id,
#         )

#         return StreamingResponse(
#             audio_buffer,
#             media_type="audio/wav",
#             headers={
#                 "Content-Disposition": "attachment; filename=output.wav"
#             },
#         )

#     except Exception as e:
#         logging.exception("TTS generation failed")
#         raise HTTPException(status_code=500, detail="TTS generation failed")
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from app.tts_model import PocketTTS
import logging
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
import time
from collections import defaultdict, deque
from threading import Lock
from starlette.middleware.base import BaseHTTPMiddleware
import time
load_dotenv()
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Pocket TTS API")

tts_engine = PocketTTS()

# ----------------------------
# 🌐 CORS
# ----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# ⏱ Simple Rate Limiter
# ----------------------------
RATE_LIMIT = 10        # requests
RATE_WINDOW = 60       # seconds

request_log = defaultdict(deque)
rate_lock = Lock()

def rate_limiter(request: Request):
    client_ip = request.client.host
    now = time.time()

    with rate_lock:
        timestamps = request_log[client_ip]

        # Remove old timestamps
        while timestamps and now - timestamps[0] > RATE_WINDOW:
            timestamps.popleft()

        if len(timestamps) >= RATE_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please try again later."
            )

        timestamps.append(now)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        start_time = time.time()
        response = await call_next(request)
        duration = round((time.time() - start_time) * 1000, 2)

        logging.info(
            f"{request.client.host} | "
            f"{request.method} {request.url.path} | "
            f"Status {response.status_code} | "
            f"{duration}ms"
        )
        return response

app.add_middleware(RequestLoggingMiddleware)
# ----------------------------
# 📦 Request Schema
# ----------------------------
class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    volume: float = Field(1.0, ge=0.2, le=3.0)
    speed: float = Field(1.0, ge=0.5, le=2.0)
    speaker_id: int = Field(0, ge=0, le=4)

# ----------------------------
# 🎙 TTS Endpoint
# ----------------------------
@app.post("/tts")
def text_to_speech(request: Request, payload: TTSRequest):
    # ⏱ Apply rate limit
    rate_limiter(request)

    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    try:
        audio_buffer = tts_engine.synthesize(
            text=payload.text,
            volume=payload.volume,
            speed=payload.speed,
            speaker_id=payload.speaker_id,
        )

        return StreamingResponse(
            audio_buffer,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=output.wav"
            },
        )

    except Exception:
        logging.exception("TTS generation failed")
        raise HTTPException(
            status_code=500,
            detail="TTS generation failed"
        )
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "Pocket TTS API",
        "model_loaded": True
    }
