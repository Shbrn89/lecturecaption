import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
import wave
from pathlib import Path

report = {"steps": {}}


def log(msg=""):
    print(msg, flush=True)


def nvidia_smi():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return None
        name, drv, total, used = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"name": name, "driver": drv, "vram_total_mb": int(total), "vram_used_mb": int(used)}
    except Exception:
        return None


def run_step(name, fn):
    log(f"\n=== {name} ===")
    try:
        info = fn()
        report["steps"][name] = {"status": "PASS", **(info or {})}
        log("-> PASS")
        return True
    except Exception as e:
        report["steps"][name] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"}
        log(f"-> FAIL: {type(e).__name__}: {e}")
        if "--verbose" in sys.argv:
            traceback.print_exc()
        return False


def step_system():
    gpu = nvidia_smi()
    info = {"python": sys.version.split()[0], "os": platform.platform(), "gpu": gpu}
    for k, v in info.items():
        log(f"{k}: {v}")
    if gpu is None:
        log("nvidia-smi tidak ditemukan / gagal. Driver NVIDIA mungkin belum terpasang.")
    return info


def step_torch():
    import torch  # harus diimpor sebelum ctranslate2 (membawa DLL CUDA di Windows)
    info = {"torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available()}
    log(f"torch {info['torch']} (build CUDA {info['torch_cuda_build']}), cuda_available={info['cuda_available']}")
    if not info["cuda_available"]:
        raise RuntimeError("torch.cuda.is_available() = False")
    info["gpu_name"] = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    info["compute_capability"] = f"sm_{cap[0]}{cap[1]}"
    info["supported_arch_in_this_build"] = torch.cuda.get_arch_list()
    log(f"GPU: {info['gpu_name']}, capability {info['compute_capability']}")
    log(f"Arsitektur yang didukung build ini: {info['supported_arch_in_this_build']}")
    x = torch.randn(1024, 1024, device="cuda")
    val = float((x @ x).sum().item())
    log(f"Perkalian matriks di GPU berhasil (hasil {val:.1f})")
    return info


def step_ctranslate2():
    import ctranslate2
    n = ctranslate2.get_cuda_device_count()
    info = {"ctranslate2": ctranslate2.__version__, "cuda_devices": n}
    log(f"ctranslate2 {info['ctranslate2']}, jumlah GPU CUDA terlihat: {n}")
    if n > 0:
        info["cuda_compute_types"] = sorted(ctranslate2.get_supported_compute_types("cuda"))
        log(f"Compute type GPU yang didukung: {info['cuda_compute_types']}")
    else:
        raise RuntimeError("ctranslate2 tidak melihat GPU CUDA (faster-whisper akan jatuh ke CPU)")
    return info


def load_model(model_name, device, compute_type):
    from faster_whisper import WhisperModel
    candidates = []
    if device in ("auto", "cuda"):
        candidates += [("cuda", c) for c in ([compute_type] if compute_type else ["float16", "int8_float16"])]
    if device in ("auto", "cpu"):
        candidates += [("cpu", compute_type or "int8")]
    errors = []
    for dev, ct in candidates:
        try:
            t0 = time.perf_counter()
            model = WhisperModel(model_name, device=dev, compute_type=ct)
            return model, dev, ct, time.perf_counter() - t0, errors
        except Exception as e:  # coba kandidat berikutnya
            msg = f"{dev}/{ct}: {type(e).__name__}: {e}"
            log(f"  gagal load {msg}")
            errors.append(msg)
    raise RuntimeError("Semua kombinasi device/compute_type gagal: " + " | ".join(errors))


def load_wav(path):
    """Baca WAV 16-bit mono 16 kHz jadi array float32 [-1, 1] tanpa PyAV.
    Ini juga meniru bentuk data dari microphone di aplikasi real-time nanti."""
    import numpy as np
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2 or wf.getnchannels() != 1 or wf.getframerate() != 16000:
            return None  # format lain: biarkan faster-whisper (PyAV) yang membaca
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def step_whisper(args):
    audio = Path(args.audio)
    if not audio.exists():
        raise FileNotFoundError(f"File audio tidak ada: {audio}. Jalankan scripts/record_sample.py dulu.")
    log(f"Memuat model '{args.model}' (unduhan pertama bisa beberapa menit)...")
    vram_before = nvidia_smi()
    model, dev, ct, load_s, errors = load_model(args.model, args.device, args.compute_type)
    log(f"Model termuat di {dev} ({ct}) dalam {load_s:.1f} s")

    audio_input = load_wav(audio)
    if audio_input is None:
        audio_input = str(audio)
        log("Format WAV bukan 16-bit mono 16 kHz, memakai PyAV untuk decode.")
    else:
        log(f"Audio dibaca langsung sebagai array ({len(audio_input) / 16000:.1f} s), tanpa PyAV.")

    runs = []
    text = ""
    duration = None
    for i in (1, 2):
        t0 = time.perf_counter()
        segments, info = model.transcribe(audio_input, language="en", beam_size=1)
        text = " ".join(s.text.strip() for s in segments)  # generator: proses sebenarnya terjadi di sini
        dt = time.perf_counter() - t0
        duration = info.duration
        runs.append({"run": i, "seconds": round(dt, 3), "rtf": round(dt / duration, 3)})
        log(f"Run {i}: {dt:.2f} s untuk audio {duration:.1f} s -> RTF {dt / duration:.3f}")
    vram_after = nvidia_smi()
    log(f"\nHasil transkripsi:\n  {text}\n")
    log("RTF < 1 berarti lebih cepat dari durasi audio (syarat dasar untuk real-time).")
    return {"model": args.model, "device": dev, "compute_type": ct, "load_seconds": round(load_s, 2),
            "load_errors": errors, "audio_seconds": round(duration, 2), "runs": runs,
            "vram_used_mb_before": vram_before and vram_before["vram_used_mb"],
            "vram_used_mb_after": vram_after and vram_after["vram_used_mb"],
            "transcript": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="samples/test_sample.wav")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--compute-type", default=None)
    ap.add_argument("--out", default="results/env_check.json")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    run_step("1. Sistem & GPU", step_system)
    if args.device != "cpu":
        run_step("2. PyTorch + CUDA", step_torch)
        run_step("3. CTranslate2 + CUDA", step_ctranslate2)
    run_step("4. faster-whisper (load + transkripsi)", lambda: step_whisper(args))

    log("\n=== RINGKASAN ===")
    for name, r in report["steps"].items():
        log(f"{r['status']:5s} {name}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log(f"\nLaporan lengkap: {out}")
    log("Kirim isi ringkasan di atas (atau file JSON-nya) ke Claude untuk dibaca bersama.")


if __name__ == "__main__":
    main()
