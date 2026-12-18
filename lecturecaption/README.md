# LectureCaption

Caption langsung untuk kuliah berbahasa Inggris. Pengenalan suara berjalan lokal (faster-whisper,
model large-v3-turbo) tanpa API eksternal. Final Project COMP6822001 Speech Recognition.

## Menjalankan (Windows PowerShell, Python 3.10 sampai 3.12)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128   # atau perintah dari pytorch.org/get-started/locally
pip install -r requirements.txt
python run_server.py          # lalu buka http://127.0.0.1:8000
```
Pertama kali, model diunduh dari internet. Setelahnya aplikasi bisa berjalan offline.

## Struktur
| Berkas | Fungsi |
|---|---|
| `run_server.py` | Titik masuk: muat model, warm-up, jalankan server lokal |
| `app/config.py` | Semua parameter (hop, buffer, model) |
| `app/audio_source.py` | MicSource (mikrofon) dan FileSource (file WAV disuapkan real-time) |
| `app/asr_engine.py` | Pembungkus faster-whisper + warm-up |
| `app/streaming.py` | Rolling buffer + LocalAgreement-2 (partial dan committed) |
| `app/pipeline.py` | Loop: sumber audio ke transcriber |
| `app/metrics.py` | Pengukuran latency, penyimpanan log CSV/JSON |
| `app/server.py` | FastAPI + WebSocket (hanya melayani UI di localhost) |
| `app/static/` | Antarmuka web dan font lokal (Literata, Atkinson Hyperlegible, lisensi OFL) |
| `scripts/` | Tes dan alat bantu (lihat di bawah) |

## Tes
```powershell
python scripts/test_streaming_logic.py   # logika streaming, tanpa GPU
python scripts/test_metrics.py           # perhitungan latency, tanpa GPU
python scripts/test_server_protocol.py   # protokol server (perlu: pip install httpx)
python scripts/stream_cli.py --file samples/test_sample.wav --tag cek   # model asli di terminal
python scripts/dev_fake_server.py        # UI SIMULASI tanpa model (bukan ASR sungguhan)
```
Log setiap sesi tersimpan otomatis di `results/sessions/`.
