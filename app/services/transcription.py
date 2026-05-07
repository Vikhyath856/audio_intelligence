import whisper
import torch
import numpy as np
from app.config import settings
import logging

logger = logging.getLogger(__name__)


class TranscriptionService:
    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self):
        if self.model is not None:
            return
        logger.info(f"Loading Whisper ({settings.WHISPER_MODEL}) on {self.device}...")
        self.model = whisper.load_model(settings.WHISPER_MODEL, device=self.device)
        logger.info("Whisper loaded.")

    def transcribe(self, audio_path: str) -> dict:
        """
        Transcribes audio file.
        Returns dict with: text, language, segments (with timestamps).
        """
        self.load()
        logger.info(f"Transcribing: {audio_path}")

        result = self.model.transcribe(
            audio_path,
            word_timestamps=True,
            verbose=False
        )

        # Clean up segments to only keep what we need
        segments = [
            {
                "start": round(seg["start"], 2),
                "end": round(seg["end"], 2),
                "text": seg["text"].strip(),
            }
            for seg in result.get("segments", [])
        ]

        output = {
            "text": result["text"].strip(),
            "language": result.get("language", "unknown"),
            "segments": segments,
        }

        logger.info(f"Transcription done. Language: {output['language']}")
        return output


# Singleton
transcription_service = TranscriptionService()