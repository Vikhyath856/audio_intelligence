from pydantic_settings import BaseSettings
from typing import Literal
import os
import tempfile

class Settings(BaseSettings):
    APP_NAME: str = "Audio Intelligence API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    WHISPER_MODEL: Literal["tiny", "base", "small", "medium", "large"] = "base"
    SEPARATION_MODEL: str = "speechbrain/sepformer-wham"
    SENTIMENT_MODEL: str = "j-hartmann/emotion-english-distilroberta-base"

    SAMPLE_RATE: int = 16000
    MAX_AUDIO_DURATION_SECONDS: int = 300

    # Hardcoded Windows-safe temp directory
    TEMP_DIR: str = r"C:\Users\bmvik\AppData\Local\Temp\audio_intel"

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

# Create it immediately on import
os.makedirs(settings.TEMP_DIR, exist_ok=True)