"""Dedicated GPU Faster-Whisper STT microservice (default port 8001).

Run once and leave running while developing backend/frontend on port 8000:
    .\.venv\Scripts\python.exe -m uvicorn Backend.stt_server:app --host 127.0.0.1 --port 8001 --reload
"""

import asyncio
from contextlib import asynccontextmanager
from time import perf_counter

import numpy as np
from fastapi import FastAPI, HTTPException, Request

from Backend.stt import (
    COMPUTE_TYPE,
    DEVICE,
    MODEL_NAME,
    SAMPLE_RATE,
    decode_audio_bytes,
    load_whisper_model,
    prompt_model_selection,
    transcribe_mixed_speech,
)

stt_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    selected_model = prompt_model_selection(MODEL_NAME)
    app.state.stt_model_name = selected_model
    print(f"[STT Server] Loading Faster-Whisper ({selected_model}) on {DEVICE} ({COMPUTE_TYPE})...", flush=True)
    start = perf_counter()
    app.state.stt_model = await asyncio.to_thread(load_whisper_model, model_name=selected_model)
    print(f"[STT Server] Ready in {perf_counter() - start:.1f}s on port 8001 (model: {selected_model}).", flush=True)
    yield


app = FastAPI(title="Faster-Whisper GPU STT Service", lifespan=lifespan)


@app.get("/health")
async def health(request: Request):
    return {
        "status": "ok",
        "stt_loaded": getattr(request.app.state, "stt_model", None) is not None,
        "stt_model": getattr(request.app.state, "stt_model_name", MODEL_NAME),
        "device": DEVICE,
    }


@app.post("/transcribe")
async def transcribe_audio(request: Request):
    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio payload.")

    content_type = request.headers.get("content-type", "")
    try:
        if "application/x-pcm-f32" in content_type:
            audio = np.frombuffer(audio_bytes, dtype=np.float32).copy()
        else:
            audio = await asyncio.to_thread(decode_audio_bytes, audio_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc

    if len(audio) < int(SAMPLE_RATE * 0.3):
        return {"transcript": "", "languages": [], "duration_seconds": 0.0, "elapsed_seconds": 0.0}

    model = request.app.state.stt_model
    async with stt_lock:
        start = perf_counter()
        transcript, languages = await asyncio.to_thread(transcribe_mixed_speech, model, audio)
        elapsed = perf_counter() - start

    return {
        "transcript": transcript,
        "languages": languages,
        "duration_seconds": round(len(audio) / SAMPLE_RATE, 2),
        "elapsed_seconds": round(elapsed, 2),
    }
