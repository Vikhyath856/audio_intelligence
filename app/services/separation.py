import torch
import numpy as np
import soundfile as sf
from app.config import settings
from app.utils.audio import save_processed_audio
import logging

logger = logging.getLogger(__name__)


class SpeechSeparationService:
    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self):
        if self.model is not None:
            return
        logger.info(f"Loading separation model on {self.device}...")
        from speechbrain.inference.separation import SepformerSeparation
        self.model = SepformerSeparation.from_hparams(
            source=settings.SEPARATION_MODEL,
            savedir="pretrained_models/sepformer",
            run_opts={"device": self.device},
        )
        logger.info("Separation model loaded.")

    def separate(self, audio_path: str) -> str:
        self.load()
        logger.info(f"Separating speech from: {audio_path}")

        # Load audio manually to avoid SpeechBrain path doubling bug on Windows
        audio, sr = sf.read(audio_path, always_2d=True)

        # Convert to mono float32
        if audio.shape[1] > 1:
            audio = np.mean(audio, axis=1)
        else:
            audio = audio[:, 0]

        audio = audio.astype(np.float32)

        # Resample to 8kHz — SepFormer WHAM model expects 8kHz
        from scipy import signal as scipy_signal
        target_sr = 8000
        if sr != target_sr:
            num_samples = int(len(audio) * target_sr / sr)
            audio = scipy_signal.resample(audio, num_samples).astype(np.float32)

        # Convert to tensor [1, time] and run separation
        mix = torch.tensor(audio).unsqueeze(0).to(self.device)
        with torch.no_grad():
            est_sources = self.model.separate_batch(mix)

        # est_sources shape: [batch, time, sources] — take first source
        speech = est_sources[0, :, 0].detach().cpu().numpy()

        # Normalize
        max_val = np.max(np.abs(speech))
        if max_val > 0:
            speech = speech / max_val

        # Save at 16kHz for Whisper
        from scipy import signal as scipy_signal
        num_samples_16k = int(len(speech) * 16000 / target_sr)
        speech_16k = scipy_signal.resample(speech, num_samples_16k).astype(np.float32)

        out_path = save_processed_audio(speech_16k, settings.SAMPLE_RATE)
        logger.info(f"Separation complete → {out_path}")
        return out_path


# Singleton
separation_service = SpeechSeparationService()