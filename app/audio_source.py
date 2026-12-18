import queue
import time
import wave
from dataclasses import dataclass

import numpy as np


@dataclass
class Chunk:
    audio_pos: float        # posisi awal chunk dalam audio (detik sejak mulai)
    t_arrival: float        # time.perf_counter() saat chunk diterima sistem
    samples: np.ndarray     # float32, mono, rentang [-1, 1]


def read_wav(path, sample_rate=16000):
    """Baca WAV 16-bit mono -> array float32 [-1, 1]. Tanpa PyAV."""
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2 or wf.getnchannels() != 1 or wf.getframerate() != sample_rate:
            raise ValueError("WAV harus 16-bit, mono, %d Hz" % sample_rate)
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


class MicSource:
    """Menangkap microphone secara terus-menerus ke dalam antrean."""

    def __init__(self, sample_rate=16000, chunk_ms=100, device=None, max_queue=300):
        self.sample_rate = sample_rate
        self.chunk_samples = int(sample_rate * chunk_ms / 1000)
        self.device = device
        self._q = queue.Queue(maxsize=max_queue)
        self._stream = None
        self._n_samples = 0
        self.dropped = 0        # chunk yang dibuang karena antrean penuh (konsumen terlalu lambat)
        self.overflows = 0      # peringatan overflow dari PortAudio
        self.finished = False

    def _callback(self, indata, frames, time_info, status):
        # Dipanggil thread audio. HARUS cepat: hanya salin data lalu masukkan ke antrean.
        if status:
            self.overflows += 1
        chunk = Chunk(audio_pos=self._n_samples / self.sample_rate,
                      t_arrival=time.perf_counter(),
                      samples=indata[:, 0].copy())
        self._n_samples += frames
        try:
            self._q.put_nowait(chunk)
        except queue.Full:
            self.dropped += 1

    def start(self):
        import sounddevice as sd  # diimpor di sini agar FileSource tidak butuh PortAudio
        self._stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32",
                                      blocksize=self.chunk_samples, device=self.device,
                                      callback=self._callback)
        self._stream.start()

    def read(self, timeout=1.0):
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.finished = True


class FileSource:
    """Menyuapkan file WAV (16-bit, mono, 16 kHz) potongan demi potongan.

    realtime=True : menunggu sesuai durasi audio (seolah-olah dari mic). Untuk eksperimen.
    realtime=False: secepat mungkin. Hanya untuk debugging.
    """

    def __init__(self, path, sample_rate=16000, chunk_ms=100, realtime=True):
        self.audio = read_wav(path, sample_rate)
        self.sample_rate = sample_rate
        self.chunk_samples = int(sample_rate * chunk_ms / 1000)
        self.realtime = realtime
        self.duration = len(self.audio) / sample_rate
        self.dropped = 0
        self.overflows = 0
        self.finished = False
        self._i = 0
        self._t0 = None

    def start(self):
        self._t0 = time.perf_counter()

    def read(self, timeout=1.0):
        if self.finished:
            return None
        start = self._i
        end = min(start + self.chunk_samples, len(self.audio))
        if self.realtime:
            # chunk ini baru "tersedia" setelah seluruh isinya selesai diucapkan
            due = self._t0 + end / self.sample_rate
            delay = due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        chunk = Chunk(audio_pos=start / self.sample_rate, t_arrival=time.perf_counter(),
                      samples=self.audio[start:end])
        self._i = end
        if end >= len(self.audio):
            self.finished = True
        return chunk

    def stop(self):
        self.finished = True
