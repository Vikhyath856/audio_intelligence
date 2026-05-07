import torch
import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal
from app.config import settings
import logging, os, uuid

logger = logging.getLogger(__name__)


class DenoiserService:
    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self):
        if self.model is not None:
            return
        logger.info("Loading denoiser model...")
        from speechbrain.inference.enhancement import SpectralMaskEnhancement
        self.model = SpectralMaskEnhancement.from_hparams(
            source="speechbrain/metricgan-plus-voicebank",
            savedir="pretrained_models/denoiser",
            run_opts={"device": self.device},
        )
        logger.info("Denoiser loaded.")

    def denoise(self, audio_path: str) -> str:
        """Returns path to denoised WAV file."""
        self.load()
        logger.info(f"Denoising: {audio_path}")

        audio, sr = sf.read(audio_path, always_2d=True)
        if audio.shape[1] > 1:
            audio = np.mean(audio, axis=1)
        else:
            audio = audio[:, 0]
        audio = audio.astype(np.float32)

        # MetricGAN+ expects 16kHz
        if sr != 16000:
            n = int(len(audio) * 16000 / sr)
            audio = scipy_signal.resample(audio, n).astype(np.float32)

        mix = torch.tensor(audio).unsqueeze(0).to(self.device)
        lengths = torch.tensor([1.0])
        with torch.no_grad():
            enhanced = self.model.enhance_batch(mix, lengths)

        clean = enhanced[0].detach().cpu().numpy()
        max_val = np.max(np.abs(clean))
        if max_val > 0:
            clean = clean / max_val

        out_path = os.path.join(settings.TEMP_DIR, f"{uuid.uuid4()}_denoised.wav")
        sf.write(out_path, clean.astype(np.float32), 16000)
        logger.info(f"Denoising done → {out_path}")
        return out_path


denoiser_service = DenoiserService()