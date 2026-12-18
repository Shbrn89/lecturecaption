import bisect
import re
import time
from dataclasses import dataclass, field, replace

import numpy as np

from app.asr_engine import Word
from app.config import Config


def norm(text: str) -> str:
    """Normalisasi untuk membandingkan kata: huruf kecil, tanpa tanda baca."""
    return re.sub(r"[^\w']", "", text.lower())


@dataclass
class Update:
    audio_end: float          # posisi audio (detik) saat inference ini dijalankan
    committed: list           # kata BARU yang dikonfirmasi pada update ini
    partial: list             # kata sementara (belum pasti)
    infer_seconds: float      # waktu komputasi inference
    rtf: float
    buffer_seconds: float     # panjang audio yang diproses pada update ini
    t_start: float            # perf_counter sebelum inference
    t_commit: float           # perf_counter setelah inference selesai
    final: bool = False
    raw_text: str = ""          # hipotesis mentah dari model (sebelum disaring)
    dropped_text: str = ""      # kata yang dibuang filter overlap/waktu
    prompt: str = ""            # initial_prompt yang dipakai pada inference ini
    commit_end: float = 0.0     # batas waktu committed SEBELUM inference ini (dipakai filter)


class StreamingTranscriber:
    def __init__(self, cfg: Config, asr_fn):
        self.cfg = cfg
        self.asr_fn = asr_fn
        self._buf = np.zeros(0, dtype=np.float32)
        self.buffer_start = 0.0      # posisi absolut sampel pertama di buffer
        self.audio_end = 0.0         # posisi absolut akhir audio yang sudah diterima
        self._last_infer_end = 0.0
        self.committed = []          # semua kata committed sepanjang sesi
        self.commit_end = 0.0        # akhir kata committed terakhir
        self._tentative = []         # hipotesis sementara dari update sebelumnya
        self._arr_end = []           # untuk arrival_time(): akhir tiap chunk (posisi audio)
        self._arr_t = []             # ... dan waktu kedatangannya (perf_counter)
        self.updates = 0

    # ---------- input ----------
    def feed(self, chunk):
        self._buf = np.concatenate([self._buf, chunk.samples])
        self.audio_end = chunk.audio_pos + len(chunk.samples) / self.cfg.sample_rate
        self._arr_end.append(self.audio_end)
        self._arr_t.append(chunk.t_arrival)

    def arrival_time(self, audio_pos: float) -> float:
        """Kapan (perf_counter) audio pada posisi tertentu pertama kali tersedia di sistem."""
        i = bisect.bisect_left(self._arr_end, audio_pos - 1e-9)
        i = min(i, len(self._arr_t) - 1)
        return self._arr_t[i]

    # ---------- teks ----------
    @property
    def committed_text(self) -> str:
        return " ".join(w.text for w in self.committed)

    @property
    def partial_text(self) -> str:
        return " ".join(w.text for w in self._tentative)

    def _prompt(self):
        """Konteks untuk Whisper = teks committed yang SUDAH KELUAR dari buffer (berakhir sebelum buffer_start).

        Kata committed yang masih ada di dalam audio buffer TIDAK boleh ikut masuk prompt: audio yang sama
        akan terdengar dua kali (sekali sebagai teks, sekali sebagai suara) dan itu membingungkan Whisper.
        """
        i = len(self.committed)
        while i > 0 and self.committed[i - 1].end > self.buffer_start + 0.05:
            i -= 1
        text = " ".join(w.text for w in self.committed[max(0, i - 60):i])
        return text[-self.cfg.prompt_chars:] if text else None

    # ---------- proses ----------
    def due(self) -> bool:
        return self.audio_end - self._last_infer_end >= self.cfg.hop_s

    def _infer(self):
        prompt = self._prompt()
        t_start = time.perf_counter()
        hyp = self.asr_fn(self._buf, prompt)
        t_end = time.perf_counter()
        allw = [replace(w, start=w.start + self.buffer_start, end=w.end + self.buffer_start)
                for w in hyp.words]
        kept = self._drop_overlap(list(allw))
        kept_ids = {id(w) for w in kept}
        info = {"raw_text": " ".join(w.text for w in allw),
                "dropped_text": " ".join(f"{w.text}@{w.start:.2f}" for w in allw if id(w) not in kept_ids),
                "prompt": prompt or "", "commit_end": round(self.commit_end, 2)}
        return hyp, kept, t_start, t_end, info

    def _drop_overlap(self, words):
        """Buang kata yang sudah committed, tanpa membuang kata baru.

        Timestamp kata antar-inference bergeser (buffer lain, panjang lain). Filter waktu yang terlalu ketat
        (0,1 s) pernah membuang kata baru yang belum committed ("converts" pada tes mic_panjang).
        Karena itu:
          1. Filter waktu hanya membuang kata yang JELAS sebelum batas committed (lebih dari overlap_tol_s).
          2. Kata di sekitar batas yang teksnya sama dengan ekor teks committed dibuang lewat pencocokan teks.
        """
        tol = self.cfg.overlap_tol_s
        words = [w for w in words if w.start >= self.commit_end - tol]
        if words and self.committed and abs(words[0].start - self.commit_end) < 1.5:
            for n in range(min(5, len(words), len(self.committed)), 0, -1):
                tail = [norm(w.text) for w in self.committed[-n:]]
                head = [norm(w.text) for w in words[:n]]
                if tail == head:
                    del words[:n]
                    break
        return words

    def step(self, force: bool = False):
        if not force and not self.due():
            return None
        self._last_infer_end = self.audio_end
        hyp, new, t_start, t_end, info = self._infer()

        # LocalAgreement-2: awalan yang sama antara hasil sebelumnya dan sekarang
        n = 0
        for a, b in zip(self._tentative, new):
            if norm(a.text) == norm(b.text):
                n += 1
            else:
                break
        newly = new[:n]
        self._tentative = new[n:]
        if newly:
            self.committed.extend(newly)
            self.commit_end = newly[-1].end

        buffer_seconds = len(self._buf) / self.cfg.sample_rate
        if not new and not self._tentative:
            self._trim_silence()
        else:
            self._maybe_trim()
        self.updates += 1
        return Update(self.audio_end, newly, list(self._tentative), hyp.infer_seconds, hyp.rtf,
                      buffer_seconds, t_start, t_end, **info)

    def finish(self):
        """Akhir audio: transkripsi terakhir, lalu COMMIT semua kata yang tersisa."""
        hyp, new, t_start, t_end, info = self._infer()
        self._last_infer_end = self.audio_end
        if new:
            self.committed.extend(new)
            self.commit_end = new[-1].end
        self._tentative = []
        return Update(self.audio_end, list(new), [], hyp.infer_seconds, hyp.rtf,
                      len(self._buf) / self.cfg.sample_rate, t_start, t_end, final=True, **info)

    # ---------- pemotongan buffer ----------
    def _cut(self, t: float):
        t = min(t, self.audio_end)
        drop = int(round((t - self.buffer_start) * self.cfg.sample_rate))
        if drop <= 0:
            return
        self._buf = self._buf[drop:]
        self.buffer_start += drop / self.cfg.sample_rate

    def _trim_silence(self):
        """Tidak ada kata sama sekali: buang audio lama, sisakan ekor pendek (jaga awal ucapan)."""
        self._cut(max(self.buffer_start, self.audio_end - self.cfg.silence_keep_s))

    def _maybe_trim(self):
        dur = self.audio_end - self.buffer_start
        if dur < self.cfg.trim_after_s:
            return
        cut = None
        for w in reversed(self.committed):          # akhir kalimat committed terakhir di dalam buffer
            if w.end <= self.buffer_start:
                break
            if w.text.endswith((".", "?", "!")):
                cut = w.end
                break
        if cut is None and dur >= self.cfg.max_buffer_s:
            cut = self.commit_end                   # terpaksa: potong di akhir kata committed terakhir
        if cut is not None and cut > self.buffer_start:
            self._cut(cut)
