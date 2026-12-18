import argparse
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.asr_engine import ASREngine  # noqa: E402  (urutan impor penting: app/__init__ memuat torch dulu)
from app.audio_source import FileSource, MicSource  # noqa: E402
from app.config import Config  # noqa: E402
from app.metrics import MetricsLogger, timestamp_tag  # noqa: E402
from app.pipeline import run_pipeline  # noqa: E402
from app.streaming import StreamingTranscriber  # noqa: E402


def format_update(u) -> str:
    new = " ".join(w.text for w in u.committed)
    part = " ".join(w.text for w in u.partial)
    tag = "FINAL" if u.final else f"t={u.audio_end:5.1f}s"
    return f"{tag} | infer {u.infer_seconds:4.2f}s | buf {u.buffer_seconds:4.1f}s | +[{new}] ...[{part}]"


def summarize(updates, transcriber, source) -> str:
    inf = np.array([u.infer_seconds for u in updates])
    buf = np.array([u.buffer_seconds for u in updates])
    return (f"Update: {len(updates)} | infer rata-rata {inf.mean():.2f}s, p95 {np.percentile(inf, 95):.2f}s, "
            f"maks {inf.max():.2f}s | buffer maks {buf.max():.1f}s | chunk terbuang: {source.dropped}, "
            f"overflow: {source.overflows}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=None)
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--hop", type=float, default=None)
    ap.add_argument("--vad-threshold", type=float, default=None, help="eksperimen: ambang VAD (default bawaan 0.5)")
    ap.add_argument("--halluc-silence", type=float, default=None, help="eksperimen: hallucination_silence_threshold (detik)")
    ap.add_argument("--tag", default=None, help="nama berkas log di results/ (default: stamp waktu)")
    args = ap.parse_args()

    cfg = Config()
    cfg.vad_threshold = args.vad_threshold
    cfg.hallucination_silence_s = args.halluc_silence
    if args.model:
        cfg.model_name = args.model
    if args.hop:
        cfg.hop_s = args.hop

    print(f"Memuat model {cfg.model_name}...")
    eng = ASREngine(cfg)
    eng.load()
    print("Warm-up...")
    eng.warmup()
    print(f"Siap (load {eng.load_seconds:.1f}s, warm-up {', '.join(f'{x:.2f}' for x in eng.warmup_seconds)}s).")

    if args.file:
        src = FileSource(args.file, cfg.sample_rate, cfg.chunk_ms, realtime=True)
        print(f"Menyuapkan {args.file} secara real-time ({src.duration:.1f}s)...\n")
    else:
        src = MicSource(cfg.sample_rate, cfg.chunk_ms, device=args.device)
        print("Mendengarkan mic. Bicaralah. Tekan Ctrl+C untuk berhenti.\n")

    tr = StreamingTranscriber(cfg, eng.transcribe)
    updates = []
    metrics = MetricsLogger(cfg)

    def on_update(u):
        updates.append(u)
        metrics.record(u, tr)
        print(format_update(u), flush=True)

    stop = threading.Event()
    try:
        run_pipeline(src, tr, on_update, stop)
    except KeyboardInterrupt:
        stop.set()
        print("\nBerhenti, memproses sisa audio...")
        on_update(tr.finish())

    print("\n=== TRANSKRIP AKHIR ===")
    print(tr.committed_text)
    print("\n=== RINGKASAN ===")
    print(summarize(updates, tr, src))
    tag = args.tag or timestamp_tag()
    summ = metrics.save(Path("results") / tag, tr, src)
    print("\n=== METRIK LATENCY (detik) ===")
    for key in ("first_partial_latency_seconds", "word_display_latency_seconds",
                "word_commit_latency_seconds", "infer_seconds", "backlog_seconds"):
        print(f"{key:32s}: {summ[key]}")
    print(f"\nLog tersimpan: results/{tag}_summary.json (+ _updates.csv, _words.csv)")


if __name__ == "__main__":
    main()
