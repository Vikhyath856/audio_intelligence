from pydantic import BaseModel
from typing import Optional


class SegmentEmotion(BaseModel):
    dominant_emotion: str
    confidence: float
    scores: dict[str, float]
    sentiment: str


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str
    emotion: Optional[SegmentEmotion] = None


class AudioAnalysisResponse(BaseModel):
    # Transcription
    transcript: str
    language: str

    # Overall sentiment
    dominant_emotion: str
    confidence: float
    sentiment: str
    emotion_scores: dict[str, float]

    # Timeline
    segments: list[TranscriptSegment]

    # Meta
    duration_seconds: Optional[float] = None
    separation_applied: bool = True


class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: dict[str, bool]


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None