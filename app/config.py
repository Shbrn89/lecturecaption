from dataclasses import dataclass


@dataclass
class Config:
    # --- Audio ---
    sample_rate: int = 16000        # Whisper memakai 16 kHz
    chunk_ms: int = 100             # ukuran blok dari mic
    input_device: int | None = None # None = mic default Windows

    # --- Streaming ---
    hop_s: float = 1.0              # jeda antar inference
    max_buffer_s: float = 15.0      # batas keras panjang buffer
    trim_after_s: float = 10.0      # mulai cari akhir kalimat untuk memotong buffer
    silence_keep_s: float = 1.5     # saat hening: sisakan segini detik terakhir saja
    prompt_chars: int = 200         # konteks (teks committed terakhir) untuk initial_prompt
    overlap_tol_s: float = 0.5      # toleransi selisih timestamp antar-inference saat membuang kata yang sudah committed

    # --- Model ---
    model_name: str = "large-v3-turbo"
    device: str = "cuda"
    compute_type: str = "float16"
    language: str = "en"
    beam_size: int = 1
    use_vad: bool = True            # Silero VAD bawaan faster-whisper: buang bagian hening
    vad_min_silence_ms: int = 500
    # Opsi eksperimen (default None = perilaku TIDAK berubah dari uji sebelumnya).
    vad_threshold: float | None = None            # makin tinggi = VAD makin ketat terhadap non-suara
    hallucination_silence_s: float | None = None  # buang kata "halusinasi" di sekitar hening > N detik

    @property
    def chunk_samples(self) -> int:
        return int(self.sample_rate * self.chunk_ms / 1000)
