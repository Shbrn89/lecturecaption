"""Jalankan aplikasi LectureCaption (server lokal + antarmuka web).

  python run_server.py
  python run_server.py --port 8010 --hop 0.5 --no-browser

Buka http://127.0.0.1:8000 di browser. Server hanya menerima koneksi dari komputer ini.
"""
import argparse
import threading
import webbrowser

import uvicorn

from app.asr_engine import ASREngine
from app.config import Config
from app.server import create_app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=None)
    ap.add_argument("--hop", type=float, default=None)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    if args.model:
        cfg.model_name = args.model
    if args.hop:
        cfg.hop_s = args.hop

    print(f"Memuat model {cfg.model_name} ({cfg.device}, {cfg.compute_type})...")
    engine = ASREngine(cfg)
    engine.load()
    print(f"Model termuat dalam {engine.load_seconds:.1f} s. Warm-up...")
    engine.warmup()
    print("Warm-up selesai: " + ", ".join(f"{x:.2f}s" for x in engine.warmup_seconds))

    url = f"http://{args.host}:{args.port}"
    print(f"\nSiap. Buka {url}  (Ctrl+C untuk menghentikan server)\n")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(cfg, engine), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
