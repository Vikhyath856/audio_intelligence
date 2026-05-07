import torch
from transformers import pipeline
from app.config import settings
import logging

logger = logging.getLogger(__name__)


class SentimentService:
    def __init__(self):
        self.emotion_pipeline = None
        self.device = 0 if torch.cuda.is_available() else -1

    def load(self):
        if self.emotion_pipeline is not None:
            return
        logger.info("Loading emotion/sentiment model...")
        self.emotion_pipeline = pipeline(
            "text-classification",
            model=settings.SENTIMENT_MODEL,
            top_k=None,
            device=self.device,
            truncation=True,
            max_length=512,
            model_kwargs={"use_safetensors": False}  # fall back to pytorch_model.bin
        )
        logger.info("Sentiment model loaded.")

    def analyze(self, text: str) -> dict:
        self.load()

        if not text or not text.strip():
            return {
                "dominant_emotion": "neutral",
                "confidence": 0.0,
                "scores": {},
                "sentiment": "neutral"
            }

        logger.info("Analyzing sentiment...")
        results = self.emotion_pipeline(text)[0]

        scores = {r["label"]: round(r["score"], 4) for r in results}
        dominant = max(results, key=lambda x: x["score"])

        positive_emotions = {"joy", "surprise", "love"}
        negative_emotions = {"anger", "disgust", "fear", "sadness"}
        label = dominant["label"].lower()

        if label in positive_emotions:
            sentiment = "positive"
        elif label in negative_emotions:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        return {
            "dominant_emotion": dominant["label"],
            "confidence": round(dominant["score"], 4),
            "scores": scores,
            "sentiment": sentiment
        }

    def analyze_segments(self, segments: list[dict]) -> list[dict]:
        results = []
        for seg in segments:
            emotion = self.analyze(seg["text"])
            results.append({
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "emotion": emotion
            })
        return results


# Singleton
sentiment_service = SentimentService()