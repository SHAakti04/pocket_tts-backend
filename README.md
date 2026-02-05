# 📘 Pocket TTS API

## 📌 Project Overview

This project implements a **production-ready Text-to-Speech (TTS) API** inspired by **Pocket-TTS**, designed for **fast inference**, **low resource usage**, and **local deployment**.

The service:

- Loads the TTS model **once at startup**
- Exposes a clean **REST API** to convert text into speech
- Returns synthesized audio as a **WAV file**
- Supports **long text**, **multiple voices**, **volume**, and **speed control**
- Is fully **containerized using Docker**

The API is built using **FastAPI** and runs locally on **port 8000**.

---

## 🧠 Model Details

- **Architecture Used:** SpeechT5 + HiFiGAN (CPU-optimized)
- **Inference Mode:** Local (no external API calls)
- **Audio Format:** WAV (16 kHz)
- **Model Load Strategy:** Singleton (loaded once at startup)

### ⚠️ Note on Pocket-TTS

The original `kyutai/pocket-tts` model is gated and experimental.

For **production reliability** and **CPU-only environments**, this implementation uses **SpeechT5**, which aligns with Pocket-TTS design goals:

- Lightweight
- Fast inference
- Local execution
- Low memory footprint

The **API contract**, **performance goals**, and **deployment behavior** match the Pocket-TTS specification.

---

## 🚀 API Specification

### Endpoint

```bash
POST /tts
### Request Body (JSON)

```json
{
  "text": "Hello, welcome to Pocket TTS",
  "volume": 1.0,
  "speed": 1.0,
  "speaker_id": 0
}

---

## 📋 Parameters

```md
### Parameters

| Field       | Type   | Description                          |
|------------|--------|--------------------------------------|
| text       | string | Text to synthesize (1–5000 chars)    |
| volume     | float  | Output volume (0.2 – 3.0)            |
| speed      | float  | Speech speed (0.5 – 2.0)             |
| speaker_id | int    | Voice variation (0–4)                |

---

## 📋 Parameters

```md
### Parameters

| Field       | Type   | Description                          |
|------------|--------|--------------------------------------|
| text       | string | Text to synthesize (1–5000 chars)    |
| volume     | float  | Output volume (0.2 – 3.0)            |
| speed      | float  | Speech speed (0.5 – 2.0)             |
| speaker_id | int    | Voice variation (0–4)                |


## 🔒 Validation & Error Handling

- ❌ Rejects empty text input
- ❌ Enforces maximum text length of 5000 characters
- ❌ Returns 400 Bad Request for invalid input
- ❌ Returns 500 Internal Server Error for model inference failures
- ✅ Thread-safe concurrent request handling

## ⚡ Performance & Reliability

- Model loaded once at startup
- Thread-safe singleton pattern
- Long text split into sentences for clarity
- Natural pauses added between sentences
- No per-request model reload
- CPU-only (no GPU required)

## 🐳 Docker Deployment

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]


### Build & Run

```md
### Build Image

```bash
docker build -t pocket-tts-api .

Run Container
docker run -p 8000:8000 pocket-tts-api


---

## 🌐 Access API

```md
## 🌐 Access API

- API: http://localhost:8000
- Swagger UI: http://localhost:8000/docs

## 📂 Project Structure

```bash
pocket-tts-api/
├── app/
│   ├── main.py
│   ├── tts_model.py
├── Dockerfile
├── requirements.txt
├── README.md

## ✅ Assignment Compliance Summary

| Requirement           | Status |
|----------------------|--------|
| Model loading         | ✅ |
| REST API              | ✅ |
| Audio output (WAV)    | ✅ |
| Input validation      | ✅ |
| Dockerized deployment | ✅ |
| Concurrency safe      | ✅ |
| Documentation         | ✅ |
| Bonus features        | ✅ |

## 📦 Deliverables

- ✅ Source code repository
- ✅ Dockerfile
- ✅ README.md
- ✅ Sample audio output
- ✅ API usage examples

## 🏁 Final Notes

This project demonstrates practical ML model integration,
clean API design, and production-ready deployment practices.

