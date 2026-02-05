
# import torch
# import soundfile as sf
# import numpy as np
# from transformers import (
#     SpeechT5Processor,
#     SpeechT5ForTextToSpeech,
#     SpeechT5HifiGan,
# )
# from threading import Lock
# from io import BytesIO


# class PocketTTS:
#     _instance = None
#     _lock = Lock()

#     def __new__(cls):
#         if cls._instance is None:
#             with cls._lock:
#                 if cls._instance is None:
#                     cls._instance = super().__new__(cls)
#                     cls._instance._load_model()
#         return cls._instance

#     def _load_model(self):
#         self.device = "cpu"

#         self.processor = SpeechT5Processor.from_pretrained(
#             "microsoft/speecht5_tts"
#         )
#         self.model = SpeechT5ForTextToSpeech.from_pretrained(
#             "microsoft/speecht5_tts"
#         )
#         self.vocoder = SpeechT5HifiGan.from_pretrained(
#             "microsoft/speecht5_hifigan"
#         )

#         self.model.to(self.device)
#         self.vocoder.to(self.device)

#         # 👥 Multiple fake speakers (stable vectors)
#         torch.manual_seed(42)
#         self.speakers = [
#             torch.randn(1, 512) for _ in range(5)
#         ]

#     def synthesize(self, text: str, volume: float, speed: float, speaker_id: int):
#         inputs = self.processor(text=text, return_tensors="pt")

#         with torch.no_grad():
#             speech = self.model.generate_speech(
#                 inputs["input_ids"],
#                 speaker_embeddings=self.speakers[speaker_id],
#                 vocoder=self.vocoder,
#             )

#         audio = speech.cpu().numpy()

#         # 🔊 Volume control
#         audio = audio * volume

#         # 🎚 Speed control (resample)
#         if speed != 1.0:
#             indices = np.round(
#                 np.arange(0, len(audio), speed)
#             ).astype(int)
#             indices = indices[indices < len(audio)]
#             audio = audio[indices]

#         buffer = BytesIO()
#         sf.write(buffer, audio, samplerate=16000, format="WAV")
#         buffer.seek(0)
#         return buffer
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
    PAUSE_SECONDS = 0.65  # ceremonial pause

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

        # 🎭 Stable pseudo-speakers (male/female variation effect)
        torch.manual_seed(0)
        self.speakers = [
            torch.nn.functional.normalize(torch.randn(1, 512), dim=-1)
            for _ in range(5)
        ]

    # ------------------------------
    # 🧠 TEXT PREPROCESSING
    # ------------------------------
    def _split_text(self, text: str):
        """
        Split text into short, readable sentences.
        """
        text = text.replace("\n", ". ")
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    # ------------------------------
    # 🔊 MAIN TTS
    # ------------------------------
    def synthesize(self, text: str, volume: float, speed: float, speaker_id: int):
        if not text.strip():
            raise ValueError("Text is empty")

        sentences = self._split_text(text)

        all_audio = []

        for sentence in sentences:
            # add clarity hint
            sentence = sentence.strip()
            if not sentence.endswith((".", "!", "?")):
                sentence += "."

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

            # 🔊 Volume (safe)
            audio = np.clip(audio * volume, -1.0, 1.0)

            all_audio.append(audio)

            # ⏸ Natural pause
            silence = np.zeros(int(self.PAUSE_SECONDS * self.SAMPLE_RATE))
            all_audio.append(silence)

        final_audio = np.concatenate(all_audio)

        # ❌ DO NOT resample (keeps voice clear)
        buffer = BytesIO()
        sf.write(
            buffer,
            final_audio,
            samplerate=self.SAMPLE_RATE,
            format="WAV"
        )
        buffer.seek(0)
        return buffer
