import torch
import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal
from app.config import settings
import logging, os, uuid

logger = logging.getLogger(__name__)


class SpeakerSeparatorService:
    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self):
        if self.model is not None:
            return
        logger.info("Loading speaker separation model...")
        from speechbrain.inference.separation import SepformerSeparation
        self.model = SepformerSeparation.from_hparams(
            source="speechbrain/sepformer-wsj02mix",
            savedir="pretrained_models/sepformer-2spk",
            run_opts={"device": self.device},
        )
        logger.info("Speaker separator loaded.")

    def separate_speakers(self, audio_path: str) -> list[str]:
        """
        Separates 2 speakers.
        Returns list of 2 paths — one WAV per speaker.
        """
        self.load()
        logger.info(f"Separating speakers from: {audio_path}")

        audio, sr = sf.read(audio_path, always_2d=True)
        if audio.shape[1] > 1:
            audio = np.mean(audio, axis=1)
        else:
            audio = audio[:, 0]
        audio = audio.astype(np.float32)

        # SepFormer WSJ02mix expects 8kHz
        target_sr = 8000
        if sr != target_sr:
            n = int(len(audio) * target_sr / sr)
            audio = scipy_signal.resample(audio, n).astype(np.float32)

        mix = torch.tensor(audio).unsqueeze(0).to(self.device)
        with torch.no_grad():
            est_sources = self.model.separate_batch(mix)

        # est_sources: [batch, time, num_sources]
        out_paths = []
        for i in range(est_sources.shape[2]):
            spk = est_sources[0, :, i].detach().cpu().numpy()
            max_val = np.max(np.abs(spk))
            if max_val > 0:
                spk = spk / max_val

            # Upsample back to 16kHz for Whisper
            n16 = int(len(spk) * 16000 / target_sr)
            spk_16k = scipy_signal.resample(spk, n16).astype(np.float32)

            path = os.path.join(
                settings.TEMP_DIR,
                f"{uuid.uuid4()}_speaker{i+1}.wav"
            )
            sf.write(path, spk_16k, 16000)
            out_paths.append(path)
            logger.info(f"Speaker {i+1} saved → {path}")

        return out_paths


speaker_separator_service = SpeakerSeparatorService()