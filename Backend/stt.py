"""Shared Faster-Whisper GPU speech-to-text module with Hindi/English handling."""

import io
import os
import site
import sys
import threading
from pathlib import Path

import av
import numpy as np


def configure_cuda_dlls():
    """Make CUDA DLLs installed in the venv visible to CTranslate2 on Windows."""
    handles = []
    for site_dir in site.getsitepackages():
        nvidia_dir = Path(site_dir) / "nvidia"
        if not nvidia_dir.exists():
            continue
        for dll_dir in nvidia_dir.glob("*/bin"):
            handles.append(os.add_dll_directory(str(dll_dir)))
            os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
    return handles


_cuda_dll_handles = configure_cuda_dlls()

from faster_whisper import WhisperModel
from faster_whisper.utils import _MODELS as WHISPER_MODEL_REPOS
from faster_whisper.vad import get_speech_timestamps


SAMPLE_RATE = 16000
MODEL_NAME = "large-v3-turbo"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"
VAD_MIN_SILENCE_MS = 350
MIN_CHUNK_SECONDS = 0.2
MIN_DETECT_SECONDS = 0.8
MIN_LANGUAGE_CONFIDENCE = 0.55

# All 17 unique Faster-Whisper models (aliases "large" -> "large-v3" and "turbo" -> "large-v3-turbo" omitted).
# Ordered with the best general/Hindi-English options on page 1.
# vram_gb values are approximate GPU memory footprints in float16.
WHISPER_MODEL_CATALOG = [
    {
        "name": "large-v3-turbo",
        "tier": "Large-Turbo",
        "accuracy": "High",
        "how": "Multilingual pruned 4-layer decoder (fast, strong Hindi/English)",
        "vram_gb": 1.7,
    },
    {
        "name": "base",
        "tier": "Base (74M)",
        "accuracy": "Basic-Fair",
        "how": "Multilingual lightweight encoder-decoder (very fast, low accuracy on accents)",
        "vram_gb": 0.3,
    },
    {
        "name": "small",
        "tier": "Small (244M)",
        "accuracy": "Good",
        "how": "Multilingual balanced encoder-decoder (solid everyday Hindi/English)",
        "vram_gb": 0.6,
    },
    {
        "name": "medium",
        "tier": "Medium (769M)",
        "accuracy": "Very Good",
        "how": "Multilingual mid-size model (strong Hindi/English, slower than turbo)",
        "vram_gb": 1.6,
    },
    {
        "name": "large-v3",
        "tier": "Large (1.55B)",
        "accuracy": "Best",
        "how": "Multilingual full 32-layer decoder (highest accuracy, slowest)",
        "vram_gb": 3.2,
    },
    {
        "name": "distil-large-v3",
        "tier": "Distil-Large",
        "accuracy": "Very Good (En)",
        "how": "Distilled fast decoder tuned for English transcription",
        "vram_gb": 1.6,
    },
    {
        "name": "distil-large-v3.5",
        "tier": "Distil-Large v3.5",
        "accuracy": "Best Distil (En)",
        "how": "Newer distilled English decoder (faster than full large-v3)",
        "vram_gb": 1.6,
    },
    {
        "name": "tiny",
        "tier": "Tiny (39M)",
        "accuracy": "Basic",
        "how": "Multilingual ultra-small model (instant drafts, lowest accuracy)",
        "vram_gb": 0.2,
    },
    {
        "name": "small.en",
        "tier": "Small En (244M)",
        "accuracy": "Good (En)",
        "how": "English-only encoder-decoder (no Hindi support)",
        "vram_gb": 0.6,
    },
    {
        "name": "medium.en",
        "tier": "Medium En (769M)",
        "accuracy": "Very Good (En)",
        "how": "English-only mid-size model (no Hindi support)",
        "vram_gb": 1.6,
    },
    {
        "name": "base.en",
        "tier": "Base En (74M)",
        "accuracy": "Fair (En)",
        "how": "English-only lightweight model (no Hindi support)",
        "vram_gb": 0.3,
    },
    {
        "name": "tiny.en",
        "tier": "Tiny En (39M)",
        "accuracy": "Basic (En)",
        "how": "English-only ultra-small model (no Hindi support)",
        "vram_gb": 0.2,
    },
    {
        "name": "distil-large-v2",
        "tier": "Distil-Large v2",
        "accuracy": "Good-High (En)",
        "how": "Earlier distilled English large model (fast)",
        "vram_gb": 1.6,
    },
    {
        "name": "distil-medium.en",
        "tier": "Distil-Med (394M)",
        "accuracy": "Good (En)",
        "how": "Distilled English medium model (faster than medium.en)",
        "vram_gb": 0.9,
    },
    {
        "name": "distil-small.en",
        "tier": "Distil-Small (166M)",
        "accuracy": "Fair-Good (En)",
        "how": "Distilled English small model (very low memory)",
        "vram_gb": 0.4,
    },
    {
        "name": "large-v2",
        "tier": "Large v2 (1.55B)",
        "accuracy": "Very High",
        "how": "Multilingual full decoder (previous generation before v3)",
        "vram_gb": 3.2,
    },
    {
        "name": "large-v1",
        "tier": "Large v1 (1.55B)",
        "accuracy": "High",
        "how": "Multilingual full decoder (original large generation)",
        "vram_gb": 3.2,
    },
]

_MODEL_VRAM_BY_NAME = {entry["name"]: entry["vram_gb"] for entry in WHISPER_MODEL_CATALOG}


def _get_hf_cache_dir() -> Path:
    """Resolve the local Hugging Face hub cache directory."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _is_model_cached(model_name: str) -> bool:
    """Return True if the model repository already exists in the local HF cache."""
    repo = WHISPER_MODEL_REPOS.get(model_name)
    if not repo:
        return False
    cache_folder = _get_hf_cache_dir() / f"models--{repo.replace('/', '--')}"
    return cache_folder.exists()


def _format_memory_delta(vram_gb: float, baseline_vram_gb: float, baseline_name: str) -> str:
    """Describe approximate VRAM saved (or extra used) relative to the baseline model."""
    diff = baseline_vram_gb - vram_gb
    if abs(diff) < 0.05:
        return f"Baseline ({baseline_name})"
    if diff > 0:
        return f"Saves ~{diff:.1f} GB vs {baseline_name}"
    return f"Uses ~{abs(diff):.1f} GB more vs {baseline_name}"


def prompt_model_selection(default_model: str = MODEL_NAME, page_size: int = 5) -> str:
    """Interactive paginated terminal selector showing 5 Whisper models at a time (option 6 = More)."""
    if not sys.stdin or not sys.stdin.isatty():
        print(
            f"[STT Server] Non-interactive terminal detected; using default model '{default_model}'.",
            flush=True,
        )
        return default_model

    baseline_vram = _MODEL_VRAM_BY_NAME.get(default_model, 1.7)
    total = len(WHISPER_MODEL_CATALOG)
    total_pages = (total + page_size - 1) // page_size
    page = 0

    try:
        while True:
            start = page * page_size
            chunk = WHISPER_MODEL_CATALOG[start : start + page_size]
            next_page = (page + 1) % total_pages

            print(
                f"\n=== Select Faster-Whisper Model (Page {page + 1}/{total_pages}, "
                f"{total} total) | Default: {default_model} (~{baseline_vram:.1f} GB VRAM fp16) ===",
                flush=True,
            )
            for idx, entry in enumerate(chunk, start=1):
                name = entry["name"]
                status = " [CACHED]" if _is_model_cached(name) else " [download]"
                delta = _format_memory_delta(entry["vram_gb"], baseline_vram, default_model)
                print(
                    f"  [{idx}] {name}{status} | {entry['tier']} | "
                    f"Accuracy: {entry['accuracy']} | VRAM: ~{entry['vram_gb']:.1f} GB | {delta}",
                    flush=True,
                )
                print(f"      How it works: {entry['how']}", flush=True)

            more_label = (
                f"More models (page {next_page + 1}/{total_pages})"
                if next_page > page
                else "More models (back to page 1)"
            )
            print(f"  [6] {more_label}", flush=True)
            print(f"  (Press Enter to load default: {default_model})", flush=True)

            raw = input("Enter choice [1-6]: ").strip()
            if not raw:
                print(f"[STT Server] Selected default model: {default_model}", flush=True)
                return default_model

            if raw == "6":
                page = next_page
                continue

            if raw.isdigit():
                choice = int(raw)
                if 1 <= choice <= len(chunk):
                    selected = chunk[choice - 1]["name"]
                    print(f"[STT Server] Selected model: {selected}", flush=True)
                    return selected

            print(
                f"[STT Server] Invalid choice '{raw}'. Enter 1-{len(chunk)}, 6 for More, or press Enter for default.",
                flush=True,
            )
    except (EOFError, KeyboardInterrupt):
        print(
            f"\n[STT Server] Input cancelled; using default model '{default_model}'.",
            flush=True,
        )
        return default_model


_model_lock = threading.Lock()
_cached_model = None
_cached_model_config = None


def load_whisper_model(
    model_name: str = MODEL_NAME,
    device: str = DEVICE,
    compute_type: str = COMPUTE_TYPE,
) -> WhisperModel:
    """Load and return a cached Faster-Whisper model, reloading only if the requested config changes."""
    global _cached_model, _cached_model_config
    requested = (model_name, device, compute_type)
    with _model_lock:
        if _cached_model is None or _cached_model_config != requested:
            _cached_model = WhisperModel(model_name, device=device, compute_type=compute_type)
            _cached_model_config = requested
        return _cached_model


def decode_audio_bytes(audio_bytes: bytes) -> np.ndarray:
    """Decode encoded audio bytes (webm/ogg/wav/mp4) into 16 kHz mono float32 PCM."""
    resampler = av.audio.resampler.AudioResampler(
        format="flt",
        layout="mono",
        rate=SAMPLE_RATE,
    )
    chunks = []
    with av.open(io.BytesIO(audio_bytes)) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1))

    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def resolve_chunk_language(model: WhisperModel, chunk_audio: np.ndarray, previous_language=None):
    """Detect chunk language, aggregating Hindi/Urdu mass and stabilizing short/low-confidence chunks."""
    if len(chunk_audio) < int(SAMPLE_RATE * MIN_DETECT_SECONDS) and previous_language is not None:
        return previous_language, f"{previous_language} (short chunk fallback)"

    detected_language, _, all_language_probs = model.detect_language(chunk_audio)
    probs = dict(all_language_probs)

    # Whisper often splits spoken Hindi probability mass between "hi" and "ur".
    hindi_prob = probs.get("hi", 0.0) + probs.get("ur", 0.0)
    adjusted_probs = {lang: prob for lang, prob in probs.items() if lang not in ("hi", "ur")}
    adjusted_probs["hi"] = hindi_prob

    best_language, best_confidence = max(adjusted_probs.items(), key=lambda item: item[1])

    if best_confidence < MIN_LANGUAGE_CONFIDENCE and previous_language is not None:
        return (
            previous_language,
            f"{previous_language} (low-conf fallback from {best_language} {best_confidence:.0%})",
        )

    if best_language == "hi" and (
        detected_language == "ur" or probs.get("ur", 0.0) > probs.get("hi", 0.0)
    ):
        label = f"Hindi (Urdu guess corrected, {best_confidence:.0%})"
    else:
        label = f"{best_language} ({best_confidence:.0%})"

    return best_language, label


def transcribe_mixed_speech(model: WhisperModel, audio: np.ndarray):
    """Transcribe speech separated by natural pauses, detecting language per chunk."""
    speech_chunks = get_speech_timestamps(
        audio,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=VAD_MIN_SILENCE_MS,
        speech_pad_ms=150,
        max_speech_duration_s=25,
    )
    if not speech_chunks:
        return "", []

    texts = []
    languages = []
    previous_language = None
    for chunk in speech_chunks:
        start, end = chunk["start"], chunk["end"]
        chunk_audio = audio[start:end]
        if len(chunk_audio) < int(SAMPLE_RATE * MIN_CHUNK_SECONDS):
            continue

        decode_language, language_label = resolve_chunk_language(
            model, chunk_audio, previous_language=previous_language
        )

        segments, _ = model.transcribe(
            chunk_audio,
            language=decode_language,
            task="transcribe",
            beam_size=5,
            condition_on_previous_text=False,
        )
        chunk_text = " ".join(segment.text.strip() for segment in segments).strip()
        if chunk_text:
            texts.append(chunk_text)
            languages.append(language_label)
            previous_language = decode_language

    return " ".join(texts), languages


def run_debug_mode(hotkey: str = "alt"):
    """Local push-to-talk debug runner: hold the hotkey to record, release to transcribe."""
    import time

    import keyboard
    import sounddevice as sd

    print(f"[STT Debug] Loading Faster-Whisper ({MODEL_NAME}) on {DEVICE} ({COMPUTE_TYPE})...")
    load_start = time.perf_counter()
    model = load_whisper_model()
    print(f"[STT Debug] Model ready in {time.perf_counter() - load_start:.1f}s.")
    print(f"[STT Debug] Hold [{hotkey.upper()}] to record, release to transcribe. Press Ctrl+C to exit.\n")

    try:
        while True:
            if not keyboard.is_pressed(hotkey):
                time.sleep(0.02)
                continue

            frames = []

            def audio_callback(indata, frame_count, time_info, status):
                if status:
                    print(f"[STT Debug] Audio status: {status}")
                frames.append(indata.copy())

            print(f"[STT Debug] Recording... (release [{hotkey.upper()}] to stop)")
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=audio_callback,
            ):
                while keyboard.is_pressed(hotkey):
                    time.sleep(0.02)

            if not frames:
                print("[STT Debug] No audio captured.\n")
                continue

            audio = np.concatenate(frames, axis=0).reshape(-1)
            duration = len(audio) / SAMPLE_RATE
            if duration < 0.3:
                print(f"[STT Debug] Too short ({duration:.2f}s), skipped.\n")
                continue

            print(f"[STT Debug] Transcribing {duration:.2f}s of audio...")
            start = time.perf_counter()
            transcript, languages = transcribe_mixed_speech(model, audio)
            elapsed = time.perf_counter() - start

            if transcript:
                print(f"[STT Debug] Transcript ({elapsed:.2f}s): {transcript}")
                print(f"[STT Debug] Languages: {', '.join(languages)}\n")
            else:
                print(f"[STT Debug] No speech detected ({elapsed:.2f}s).\n")

            # Wait briefly so the same key release doesn't immediately retrigger
            while keyboard.is_pressed(hotkey):
                time.sleep(0.02)
    except KeyboardInterrupt:
        print("\n[STT Debug] Stopped.")


if __name__ == "__main__":
    run_debug_mode()

