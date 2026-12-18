import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.asr_engine import ASREngine, gpu_memory_used_mb  # noqa: E402
from app.audio_source import read_wav  # noqa: E402
from app.config import Config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="samples/test_sample.wav")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--out", default="results/asr_engine_test.json")
    args = ap.parse_args()

    cfg = Config()
    if args.model:
        cfg.model_name = args.model
    audio = read_wav(args.audio, cfg.sample_rate)
    print(f"Audio: {args.audio} ({len(audio) / cfg.sample_rate:.1f} s)")

    vram0 = gpu_memory_used_mb()
    eng = ASREngine(cfg)
    print(f"Memuat model {cfg.model_name} ({cfg.device}, {cfg.compute_type})...")
    eng.load()
    vram1 = gpu_memory_used_mb()
    print(f"Load: {eng.load_seconds:.2f} s")

    if args.no_warmup:
        print("Warm-up: DILEWATI")
    else:
        print("Warm-up...")
        eng.warmup()
        print("Warm-up per putaran (detik): " + ", ".join(f"{x:.2f}" for x in eng.warmup_seconds))

    runs = []
    hyp = None
    for i in range(1, 4):
        hyp = eng.transcribe(audio)
        runs.append({"run": i, "infer_seconds": round(hyp.infer_seconds, 3), "rtf": round(hyp.rtf, 3)})
        print(f"Transkripsi nyata #{i}: {hyp.infer_seconds:.2f} s -> RTF {hyp.rtf:.3f}")
    vram2 = gpu_memory_used_mb()

    print(f"\nTeks: {hyp.text}")
    print("\n10 kata pertama (start-end detik, probabilitas):")
    for w in hyp.words[:10]:
        print(f"  {w.start:5.2f}-{w.end:5.2f}  {w.text:<15} p={w.prob:.2f}")
    print(f"\nVRAM terpakai (seluruh GPU): sebelum load {vram0} MB, setelah load {vram1} MB, setelah inference {vram2} MB")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": cfg.model_name, "device": cfg.device, "compute_type": cfg.compute_type,
        "warmup": not args.no_warmup, "load_seconds": round(eng.load_seconds, 2),
        "warmup_seconds": [round(x, 2) for x in eng.warmup_seconds], "runs": runs,
        "vram_mb": {"before_load": vram0, "after_load": vram1, "after_inference": vram2},
        "text": hyp.text}, indent=2))
    print(f"Tersimpan: {out}")


if __name__ == "__main__":
    main()
