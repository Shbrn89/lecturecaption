import argparse
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000  # Whisper memakai audio 16 kHz mono

SUGGESTED_TEXT = (
    "Today we will discuss speech recognition. The acoustic model maps audio "
    "features to phonemes, and word error rate measures the transcription quality."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="tampilkan perangkat audio lalu keluar")
    ap.add_argument("--device", type=int, default=None, help="nomor perangkat input")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out", default="samples/test_sample.wav")
    args = ap.parse_args()

    if args.list:
        print(sd.query_devices())
        return

    print("Silakan baca kalimat ini dengan suara normal setelah rekaman mulai:\n")
    print(f'  "{SUGGESTED_TEXT}"\n')
    input("Tekan Enter untuk mulai merekam...")
    print(f"Merekam {args.seconds:.0f} detik...")
    audio = sd.rec(int(args.seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                   channels=1, dtype="int16", device=args.device)
    sd.wait()

    peak = int(np.abs(audio).max())
    print(f"Selesai. Level puncak: {peak} / 32767")
    if peak < 500:
        print("PERINGATAN: suara sangat pelan atau mic salah pilih. Cek --list dan --device.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())
    print(f"Tersimpan: {out}")


if __name__ == "__main__":
    main()
