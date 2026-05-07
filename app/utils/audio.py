import os
import uuid
import numpy as np
import soundfile as sf
from scipy import signal
from pathlib import Path
from app.config import settings


def ensure_temp_dir():
    Path(settings.TEMP_DIR).mkdir(parents=True, exist_ok=True)


def save_temp_audio(audio_bytes: bytes, suffix: str = ".wav") -> str:
    ensure_temp_dir()
    filename = f"{uuid.uuid4()}{suffix}"
    path = os.path.join(settings.TEMP_DIR, filename)
    with open(path, "wb") as f:
        f.write(audio_bytes)
    return path


def load_and_preprocess(file_path: str) -> tuple[np.ndarray, int]:
    """Load audio, resample to 16kHz mono, normalize."""
    audio, sr = sf.read(file_path, always_2d=True)

    # Convert to mono
    if audio.shape[1] > 1:
        audio = np.mean(audio, axis=1)
    else:
        audio = audio[:, 0]

    # Resample if needed
    target_sr = settings.SAMPLE_RATE
    if sr != target_sr:
        num_samples = int(len(audio) * target_sr / sr)
        audio = signal.resample(audio, num_samples)

    # Normalize
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    return audio.astype(np.float32), target_sr


def save_processed_audio(audio: np.ndarray, sr: int) -> str:
    ensure_temp_dir()
    # Use only the filename, joined cleanly with the temp dir
    filename = f"{uuid.uuid4()}_processed.wav"
    path = os.path.join(settings.TEMP_DIR, filename)
    # Ensure path is absolute and clean with no duplication
    path = os.path.normpath(os.path.abspath(path))
    sf.write(path, audio, sr)
    return path


def get_audio_duration(file_path: str) -> float:
    info = sf.info(file_path)
    return info.duration


def cleanup_file(path: str):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def chunk_audio(audio: np.ndarray, sr: int, chunk_seconds: int = 30) -> list[np.ndarray]:
    chunk_size = sr * chunk_seconds
    return [audio[i:i + chunk_size] for i in range(0, len(audio), chunk_size)]