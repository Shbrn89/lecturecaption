import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.audio_source import FileSource, MicSource  # noqa: E402
from app.config import Config  # noqa: E402


def level_bar(samples, width=40):
    rms = float(np.sqrt(np.mean(samples ** 2)) + 1e-9)
    db = 20 * math.log10(rms)
    frac = min(max((db + 60) / 60, 0.0), 1.0)  # -60 dB .. 0 dB
    n = int(frac * width)
    return f"{'#' * n}{'.' * (width - n)} {db:6.1f} dB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--file", default=None, help="pakai FileSource, bukan mic")
    args = ap.parse_args()

    cfg = Config()
    if args.list:
        import sounddevice as sd
        print(sd.query_devices())
        return

    if args.file:
        src = FileSource(args.file, cfg.sample_rate, cfg.chunk_ms, realtime=True)
        print(f"FileSource: {args.file} ({src.duration:.1f} s)")
    else:
        src = MicSource(cfg.sample_rate, cfg.chunk_ms, device=args.device)
        print(f"MicSource: device={args.device}, {args.seconds:.0f} detik. Bicaralah...")

    arrivals = []
    n_chunks = 0
    src.start()
    t_end = time.perf_counter() + args.seconds
    try:
        while not src.finished and (args.file or time.perf_counter() < t_end):
            c = src.read(timeout=0.5)
            if c is None:
                continue
            arrivals.append(c.t_arrival)
            n_chunks += 1
            if n_chunks % 2 == 0:
                print("\r" + level_bar(c.samples), end="", flush=True)
    finally:
        src.stop()
    print()

    dur = (arrivals[-1] - arrivals[0]) if len(arrivals) > 1 else 0.0
    gaps = np.diff(arrivals) * 1000 if len(arrivals) > 1 else np.array([0.0])
    print("\n=== STATISTIK CAPTURE ===")
    print(f"Chunk diterima        : {n_chunks} (ukuran {cfg.chunk_ms} ms)")
    print(f"Rentang waktu         : {dur:.2f} s")
    print(f"Selang antar chunk    : rata-rata {gaps.mean():.1f} ms, p95 {np.percentile(gaps, 95):.1f} ms, maks {gaps.max():.1f} ms")
    print(f"Chunk terbuang        : {src.dropped}")
    print(f"Overflow PortAudio    : {src.overflows}")
    print("Sehat jika: rata-rata sekitar 100 ms, terbuang = 0, overflow = 0.")


if __name__ == "__main__":
    main()
