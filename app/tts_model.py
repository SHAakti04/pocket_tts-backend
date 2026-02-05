import torch
import soundfile as sf
import numpy as np
from transformers import (
    SpeechT5Processor,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan,
)
from threading import Lock
from io import BytesIO
import re


class PocketTTS:
    _instance = None
    _lock = Lock()

    SAMPLE_RATE = 16000
    PAUSE_SECONDS = 0.45  # reduced for clarity

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        self.device = "cpu"

        self.processor = SpeechT5Processor.from_pretrained(
            "microsoft/speecht5_tts"
        )
        self.model = SpeechT5ForTextToSpeech.from_pretrained(
            "microsoft/speecht5_tts"
        )
        self.vocoder = SpeechT5HifiGan.from_pretrained(
            "microsoft/speecht5_hifigan"
        )

        self.model.to(self.device)
        self.vocoder.to(self.device)

        # Stable normalized speakers
        torch.manual_seed(0)
        self.speakers = [
            torch.nn.functional.normalize(torch.randn(1, 512), dim=-1)
            for _ in range(5)
        ]

    def _split_text(self, text: str):
        text = re.sub(r"\s+", " ", text.strip())
        return re.split(r"(?<=[.!?])\s+", text)

    def synthesize(self, text: str, volume: float, speed: float, speaker_id: int):
        sentences = self._split_text(text)

        audio_chunks = []

        for sentence in sentences:
            if not sentence:
                continue

            inputs = self.processor(
                text=sentence,
                return_tensors="pt"
            )

            with torch.no_grad():
                speech = self.model.generate_speech(
                    inputs["input_ids"],
                    speaker_embeddings=self.speakers[speaker_id],
                    vocoder=self.vocoder,
                )

            audio = speech.cpu().numpy()

            # Safe volume only (NO resampling)
            audio = np.clip(audio * volume, -1.0, 1.0)

            audio_chunks.append(audio)

            # Natural pause
            silence = np.zeros(int(self.PAUSE_SECONDS * self.SAMPLE_RATE))
            audio_chunks.append(silence)

        final_audio = np.concatenate(audio_chunks)

        buffer = BytesIO()
        sf.write(buffer, final_audio, self.SAMPLE_RATE, format="WAV")
        buffer.seek(0)

        return buffer
