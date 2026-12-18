import subprocess
import time
from dataclasses import dataclass

import numpy as np

from app.config import Config


@dataclass
class Word:
    start: float   # detik, relatif terhadap awal audio yang ditranskripsi
    end: float
    text: str
    prob: float


@dataclass
class Hypothesis:
    words: list
    infer_seconds: float   # waktu komputasi inference (tidak termasuk waktu menunggu audio)
    audio_seconds: float   # durasi audio yang diproses

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def rtf(self) -> float:
        return self.infer_seconds / self.audio_seconds if self.audio_seconds else 0.0


def gpu_memory_used_mb():
    """Memori GPU yang terpakai (seluruh GPU, bukan hanya proses ini). None jika nvidia-smi gagal."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def segments_to_words(segments) -> list:
    words = []
    for seg in segments:
        for w in (seg.words or []):
            text = w.word.strip()
            if text:
                words.append(Word(float(w.start), float(w.end), text, float(w.probability)))
    return words


class ASREngine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = None
        self.load_seconds = None
        self.warmup_seconds = []

    def load(self):
        from faster_whisper import WhisperModel
        t0 = time.perf_counter()
        self.model = WhisperModel(self.cfg.model_name, device=self.cfg.device,
                                  compute_type=self.cfg.compute_type)
        self.load_seconds = time.perf_counter() - t0

    def transcribe(self, audio: np.ndarray, prompt: str | None = None,
                   use_vad: bool | None = None) -> Hypothesis:
        """Transkripsi satu potongan audio float32 mono 16 kHz."""
        if use_vad is None:
            use_vad = self.cfg.use_vad
        t0 = time.perf_counter()
        vad_params = dict(min_silence_duration_ms=self.cfg.vad_min_silence_ms)
        if self.cfg.vad_threshold is not None:
            vad_params["threshold"] = self.cfg.vad_threshold
        extra = {}
        if self.cfg.hallucination_silence_s is not None:
            extra["hallucination_silence_threshold"] = self.cfg.hallucination_silence_s
        segments, _ = self.model.transcribe(
            audio,
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            word_timestamps=True,
            initial_prompt=prompt,
            condition_on_previous_text=False,
            temperature=0.0,   # satu suhu = tanpa decoding ulang (fallback), latency lebih stabil
            vad_filter=use_vad,
            vad_parameters=vad_params,
            **extra,
        )
        words = segments_to_words(segments)   # generator: proses nyata terjadi di sini
        dt = time.perf_counter() - t0
        return Hypothesis(words, dt, len(audio) / self.cfg.sample_rate)

    def warmup(self, rounds: int = 3, seconds: float = 5.0):
        """Jalankan beberapa transkripsi dummy agar inisialisasi GPU selesai SEBELUM user bicara.

        VAD dimatikan di sini: audio dummy bukan suara, dan VAD akan membuangnya
        sehingga model tidak pernah dijalankan (warm-up jadi sia-sia).
        """
        rng = np.random.default_rng(0)
        audio = (rng.standard_normal(int(self.cfg.sample_rate * seconds)) * 0.01).astype(np.float32)
        self.warmup_seconds = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            self.transcribe(audio, use_vad=False)
            self.warmup_seconds.append(time.perf_counter() - t0)
