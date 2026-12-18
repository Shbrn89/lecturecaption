import sys
import tempfile
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.asr_engine import Hypothesis, Word  # noqa: E402
from app.audio_source import FileSource  # noqa: E402
from app.config import Config  # noqa: E402
from app.server import create_app  # noqa: E402
from app.streaming import StreamingTranscriber  # noqa: E402

SCRIPT = [
    "Good morning everyone, today we will discuss speech recognition.",
    "The acoustic model maps audio features to phonemes, and the language model chooses the most likely words.",
    "Word error rate measures how many words the system gets wrong.",
    "Background noise and fast speech make the task much harder.",
    "Let us look at an example of a streaming system.",
]


def make_truth():
    truth, t = [], 1.0
    for sent in SCRIPT:
        for w in sent.split():
            d = 0.13 + 0.045 * len(w)
            truth.append((t, t + d, w))
            t += d + 0.07
        t += 0.8
    return truth


class DevASR:
    def __init__(self, truth, sr):
        self.truth, self.sr, self.calls, self.tr = truth, sr, 0, None

    def __call__(self, audio, prompt=None):
        self.calls += 1
        t0 = self.tr.buffer_start
        t1 = t0 + len(audio) / self.sr
        out = []
        for s, e, txt in self.truth:
            if s >= t0 - 0.05 and e <= t1 - 0.3:
                text = txt[:-1] if (e > t1 - 1.0 and self.calls % 2 == 1 and len(txt) > 3) else txt
                out.append(Word(s - t0, e - t0, text, 0.9))
        time.sleep(0.15)
        return Hypothesis(out, 0.15, len(audio) / self.sr)


def build_dev_app(log_dir):
    cfg = Config()
    cfg.model_name = "SIMULASI (tanpa model)"
    cfg.device = "cpu"
    wav = Path(tempfile.mkdtemp()) / "silence.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(cfg.sample_rate)
        wf.writeframes(np.zeros(cfg.sample_rate * 120, dtype=np.int16).tobytes())
    engine = SimpleNamespace(transcribe=None, load_seconds=0.0, warmup_seconds=[])
    truth = make_truth()

    def transcriber_factory():
        asr = DevASR(truth, cfg.sample_rate)
        tr = StreamingTranscriber(cfg, asr)
        asr.tr = tr
        return tr

    return create_app(cfg, engine,
                      source_factory=lambda device: FileSource(wav, cfg.sample_rate, cfg.chunk_ms, realtime=True),
                      transcriber_factory=transcriber_factory, log_dir=log_dir), cfg


if __name__ == "__main__":
    import uvicorn
    app, _ = build_dev_app("results/dev_sessions")
    print("SIMULASI (bukan ASR sungguhan): http://127.0.0.1:8765")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
