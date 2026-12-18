import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app.streaming as streaming  # noqa: E402
from app.asr_engine import Hypothesis, Word  # noqa: E402
from app.audio_source import Chunk  # noqa: E402
from app.config import Config  # noqa: E402
from app.metrics import MetricsLogger  # noqa: E402

INFER = 0.30


class Clock:
    now = 0.0

    @classmethod
    def perf_counter(cls):
        return cls.now


def main():
    streaming.time = Clock            # StreamingTranscriber memakai jam simulasi
    cfg = Config()
    truth, t = [], 1.0
    for i in range(30):
        truth.append((t, t + 0.35, f"w{i}"))
        t += 0.5
    total_end = truth[-1][1]

    holder = {}

    def fake_asr(audio, prompt=None):
        tr = holder["tr"]
        t0, t1 = tr.buffer_start, tr.buffer_start + len(audio) / cfg.sample_rate
        look = 0.0 if t1 >= total_end else 0.3
        words = [Word(s - t0, e - t0, x, 0.9) for s, e, x in truth if s >= t0 - 0.05 and e <= t1 - look]
        Clock.now += INFER
        return Hypothesis(words, INFER, len(audio) / cfg.sample_rate)

    tr = streaming.StreamingTranscriber(cfg, fake_asr)
    holder["tr"] = tr
    m = MetricsLogger(cfg)
    owner = {}                          # kata -> audio_end update yang meng-commit-nya
    n = int((total_end + 2.0) * 10)
    for i in range(n):
        pos = i * 0.1
        Clock.now = pos + 0.1
        tr.feed(Chunk(pos, pos + 0.1, np.zeros(cfg.chunk_samples, dtype=np.float32)))
        u = tr.step()
        if u:
            m.record(u, tr)
            for w in u.committed:
                owner[w.text] = u.audio_end
    Clock.now = n * 0.1
    fin = tr.finish()
    m.record(fin, tr)
    for w in fin.committed:
        owner[w.text] = fin.audio_end

    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")

    rows = {r["word"]: r for r in m.word_rows}
    check("semua kata tercatat", len(rows) == len(truth), f"({len(rows)}/{len(truth)})")
    errs = []
    for s, e, x in truth:
        if owner.get(x) is None or owner[x] == fin.audio_end:
            continue                    # kata yang di-commit lewat flush akhir tidak diperiksa analitik
        expect = owner[x] + INFER - math.ceil(e * 10 - 1e-9) / 10
        errs.append(abs(rows[x]["commit_latency"] - expect))
    check("commit latency cocok dengan perhitungan analitik", errs and max(errs) < 0.002,
          f"(selisih maks {max(errs):.4f}, {len(errs)} kata)")
    check("display <= commit untuk semua kata", all(r["display_latency"] <= r["commit_latency"] + 1e-9 for r in m.word_rows))
    check("tidak ada latency negatif", all(r["display_latency"] >= -1e-9 for r in m.word_rows))
    check("sebagian kata tampil lebih awal dari commit (partial bekerja)",
          any(r["display_latency"] < r["commit_latency"] - 0.5 for r in m.word_rows))
    ups = [r for r in m.update_rows if not r["final"]]
    check("backlog ~0 pada simulasi", max(r["backlog"] for r in ups) < 1e-6)
    check("first-partial latency wajar", m.first_partial_latency is not None and 0 < m.first_partial_latency < 3.0,
          f"({m.first_partial_latency:.2f}s)")

    with tempfile.TemporaryDirectory() as d:
        summ = m.save(Path(d) / "x", tr, SimpleNamespace(dropped=0, overflows=0))
        loaded = json.loads((Path(d) / "x_summary.json").read_text(encoding="utf-8"))
        check("berkas log tertulis & JSON valid", loaded["n_updates"] == len(m.update_rows)
              and (Path(d) / "x_words.csv").exists() and (Path(d) / "x_updates.csv").exists())
    print("\nContoh ringkasan: commit median", summ["word_commit_latency_seconds"]["median"],
          "s, display median", summ["word_display_latency_seconds"]["median"], "s")
    print("SEMUA TES LOLOS" if ok else "ADA TES GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
