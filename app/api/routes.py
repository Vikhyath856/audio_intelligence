import asyncio
import json
import os
import logging
import traceback

from fastapi import APIRouter, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect, Query
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse
from app.services.denoiser import denoiser_service
from app.services.speaker_separator import speaker_separator_service
from app.config import settings
from app.models.schemas import AudioAnalysisResponse, ErrorResponse, HealthResponse
from app.services import separation_service, sentiment_service, transcription_service
from app.utils.audio import (
    cleanup_file,
    get_audio_duration,
    load_and_preprocess,
    save_processed_audio,
    save_temp_audio,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ─── Health ──────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    return HealthResponse(
        status="ok",
        version=settings.APP_VERSION,
        models_loaded={
            "separation": separation_service.model is not None,
            "whisper":     transcription_service.model is not None,
            "sentiment":   sentiment_service.emotion_pipeline is not None,
        }
    )


# ─── Warm-up ─────────────────────────────────────────────────────────────────

@router.post("/warmup", tags=["System"])
async def warmup():
    """Pre-load all models into memory so first request isn't slow."""
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, separation_service.load)
    await loop.run_in_executor(None, transcription_service.load)
    await loop.run_in_executor(None, sentiment_service.load)
    return {"status": "all models loaded"}


# ─── Main pipeline ────────────────────────────────────────────────────────────

@router.post(
    "/process",
    response_model=AudioAnalysisResponse,
    tags=["Audio"],
    summary="Full pipeline: separate → transcribe → sentiment"
)
async def process_audio(
    file: UploadFile = File(...),
    skip_separation: bool = Query(False, description="Skip noise separation step")
):
    temp_path = None
    separated_path = None

    try:
        # ── 1. Validate ──────────────────────────────────────────────────────
        allowed = {"audio/wav", "audio/mpeg", "audio/mp3", "audio/ogg",
                   "audio/flac", "audio/x-wav", "audio/mp4", "video/mp4"}
        if file.content_type and file.content_type not in allowed:
            raise HTTPException(status_code=415, detail=f"Unsupported media type: {file.content_type}")

        audio_bytes = await file.read()
        if len(audio_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file received")

        # ── 2. Save & check duration ─────────────────────────────────────────
        temp_path = save_temp_audio(audio_bytes)
        duration  = get_audio_duration(temp_path)

        if duration > settings.MAX_AUDIO_DURATION_SECONDS:
            raise HTTPException(
                status_code=413,
                detail=f"Audio too long: {duration:.1f}s (max {settings.MAX_AUDIO_DURATION_SECONDS}s)"
            )

        loop = asyncio.get_event_loop()

        # ── 3. Preprocess (resample + normalize) ────────────────────────────
        audio, sr = await loop.run_in_executor(None, load_and_preprocess, temp_path)
        clean_path = await loop.run_in_executor(None, save_processed_audio, audio, sr)

        # ── 4. Speech separation ─────────────────────────────────────────────
        if skip_separation:
            input_for_whisper = clean_path
            separation_applied = False
        else:
            separated_path     = await loop.run_in_executor(None, separation_service.separate, clean_path)
            input_for_whisper  = separated_path
            separation_applied = True

        # ── 5. Transcription ─────────────────────────────────────────────────
        transcription = await loop.run_in_executor(
            None, transcription_service.transcribe, input_for_whisper
        )

        # ── 6. Sentiment (full text + per-segment) ───────────────────────────
        overall_emotion = await loop.run_in_executor(
            None, sentiment_service.analyze, transcription["text"]
        )
        segment_emotions = await loop.run_in_executor(
            None, sentiment_service.analyze_segments, transcription["segments"]
        )

        # ── 7. Build response ────────────────────────────────────────────────
        return AudioAnalysisResponse(
            transcript         = transcription["text"],
            language           = transcription["language"],
            dominant_emotion   = overall_emotion["dominant_emotion"],
            confidence         = overall_emotion["confidence"],
            sentiment          = overall_emotion["sentiment"],
            emotion_scores     = overall_emotion["scores"],
            segments           = segment_emotions,
            duration_seconds   = round(duration, 2),
            separation_applied = separation_applied,
        )

    except HTTPException:
        raise
    except Exception as e:
        full_tb = traceback.format_exc()
        logger.error(f"FULL ERROR:\n{full_tb}")
        raise HTTPException(status_code=500, detail=full_tb)

    finally:
        for path in [temp_path, separated_path]:
            if path:
                cleanup_file(path)


# ─── Transcribe only ─────────────────────────────────────────────────────────

@router.post("/transcribe", tags=["Audio"], summary="Transcription only (no sentiment)")
async def transcribe_only(file: UploadFile = File(...)):
    temp_path = None
    try:
        audio_bytes = await file.read()
        temp_path   = save_temp_audio(audio_bytes)
        loop        = asyncio.get_event_loop()
        result      = await loop.run_in_executor(
            None, transcription_service.transcribe, temp_path
        )
        return result
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path:
            cleanup_file(temp_path)


# ─── Sentiment only ───────────────────────────────────────────────────────────

@router.post("/sentiment", tags=["Audio"], summary="Run sentiment on raw text")
async def sentiment_only(payload: dict):
    text = payload.get("text", "")
    if not text.strip():
        raise HTTPException(status_code=400, detail="No text provided")
    loop   = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, sentiment_service.analyze, text)
    return result

# ─── Denoise only ─────────────────────────────────────────────────────────────

@router.post("/denoise", tags=["Audio"], summary="Denoise audio and download clean file")
async def denoise_audio(file: UploadFile = File(...)):
    temp_path = None
    denoised_path = None
    try:
        audio_bytes  = await file.read()
        temp_path    = save_temp_audio(audio_bytes)
        loop         = asyncio.get_event_loop()
        denoised_path = await loop.run_in_executor(
            None, denoiser_service.denoise, temp_path
        )
        original_name = os.path.splitext(file.filename or "audio")[0]
        return FileResponse(
            path=denoised_path,
            media_type="audio/wav",
            filename=f"{original_name}_denoised.wav",
            background=None
        )
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path:
            cleanup_file(temp_path)
        # Note: don't delete denoised_path here — FileResponse streams it


# ─── Speaker separation ───────────────────────────────────────────────────────

@router.post("/separate-speakers", tags=["Audio"],
             summary="Separate 2 speakers into individual audio files")
async def separate_speakers(file: UploadFile = File(...)):
    temp_path = None
    try:
        audio_bytes = await file.read()
        temp_path   = save_temp_audio(audio_bytes)
        loop        = asyncio.get_event_loop()

        # Separate speakers
        speaker_paths = await loop.run_in_executor(
            None, speaker_separator_service.separate_speakers, temp_path
        )

        # Transcribe + sentiment for each speaker
        results = []
        for i, sp_path in enumerate(speaker_paths):
            transcription = await loop.run_in_executor(
                None, transcription_service.transcribe, sp_path
            )
            emotion = await loop.run_in_executor(
                None, sentiment_service.analyze, transcription["text"]
            )
            results.append({
                "speaker": i + 1,
                "transcript": transcription["text"],
                "language":   transcription["language"],
                "emotion":    emotion,
                "download_url": f"/api/v1/download-speaker/{os.path.basename(sp_path)}"
            })

        return {
            "num_speakers": len(results),
            "speakers": results
        }

    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path:
            cleanup_file(temp_path)


# ─── Download individual speaker file ────────────────────────────────────────

@router.get("/download-speaker/{filename}", tags=["Audio"],
            summary="Download a separated speaker WAV file")
async def download_speaker(filename: str):
    file_path = os.path.join(settings.TEMP_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found or expired")
    return FileResponse(
        path=file_path,
        media_type="audio/wav",
        filename=filename
    )


# ─── WebSocket streaming ──────────────────────────────────────────────────────

@router.websocket("/ws/process")
async def websocket_process(websocket: WebSocket):
    """
    Streaming pipeline over WebSocket.

    Client sends raw audio bytes in one message.
    Server streams back JSON status updates as each stage completes.
    """
    await websocket.accept()
    temp_path      = None
    separated_path = None

    async def send(stage: str, data: dict):
        await websocket.send_text(json.dumps({"stage": stage, **data}))

    try:
        await send("connected", {"message": "Send audio bytes to begin"})

        audio_bytes = await websocket.receive_bytes()
        temp_path   = save_temp_audio(audio_bytes)
        duration    = get_audio_duration(temp_path)

        await send("received", {"duration_seconds": round(duration, 2)})

        loop = asyncio.get_event_loop()

        # Preprocess
        await send("preprocessing", {"message": "Resampling and normalizing..."})
        audio, sr  = await loop.run_in_executor(None, load_and_preprocess, temp_path)
        clean_path = await loop.run_in_executor(None, save_processed_audio, audio, sr)

        # Separation
        await send("separating", {"message": "Removing noise..."})
        separated_path = await loop.run_in_executor(
            None, separation_service.separate, clean_path
        )

        # Transcription
        await send("transcribing", {"message": "Running Whisper..."})
        transcription = await loop.run_in_executor(
            None, transcription_service.transcribe, separated_path
        )
        await send("transcribed", {
            "text":     transcription["text"],
            "language": transcription["language"]
        })

        # Sentiment
        await send("analyzing", {"message": "Detecting emotion..."})
        overall_emotion  = await loop.run_in_executor(
            None, sentiment_service.analyze, transcription["text"]
        )
        segment_emotions = await loop.run_in_executor(
            None, sentiment_service.analyze_segments, transcription["segments"]
        )

        # Final result
        await send("complete", {
            "transcript":       transcription["text"],
            "language":         transcription["language"],
            "dominant_emotion": overall_emotion["dominant_emotion"],
            "confidence":       overall_emotion["confidence"],
            "sentiment":        overall_emotion["sentiment"],
            "emotion_scores":   overall_emotion["scores"],
            "segments":         segment_emotions,
        })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(traceback.format_exc())
        await websocket.send_text(json.dumps({"stage": "error", "detail": str(e)}))
    finally:
        for path in [temp_path, separated_path]:
            if path:
                cleanup_file(path)
        try:
            await websocket.close()
        except Exception:
            pass