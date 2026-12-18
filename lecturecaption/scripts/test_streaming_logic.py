import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.asr_engine import Hypothesis, Word  # noqa: E402
from app.audio_source import Chunk  # noqa: E402
from app.config import Config  # noqa: E402
from app.streaming import StreamingTranscriber, norm  # noqa: E402


def make_truth():
    words, t = [], 1.0
    for i in range(70):
        if i == 35:
            t += 6.0                                  # hening 6 detik di tengah
        txt = f"word{i}" + ("." if i % 8 == 7 else "")
        words.append((t, t + 0.35, txt))
        t += 0.45
    return words


class FakeASR:
    def __init__(self, truth, sr, total_end, jitter=0.0):
        self.truth, self.sr, self.total_end, self.calls, self.tr = truth, sr, total_end, 0, None
        self.jitter = jitter   # pergeseran timestamp seluruh kata per panggilan (detik), meniru drift antar-inference
        self.prompts = []   # (buffer_start, prompt) tiap panggilan

    def __call__(self, audio, prompt=None):
        self.calls += 1
        self.prompts.append((self.tr.buffer_start, prompt))
        t0 = self.tr.buffer_start
        t1 = t0 + len(audio) / self.sr
        lookahead = 0.0 if t1 >= self.total_end else 0.3
        out = []
        for s, e, txt in self.truth:
            if s >= t0 - 0.05 and e <= t1 - lookahead:
                text = txt
                if e > t1 - 1.0 and self.calls % 2 == 1:
                    text = txt + "_UNSTABLE"          # ekor tidak stabil pada panggilan ganjil
                off = self.jitter * math.sin(self.calls * 2.399)
                out.append(Word(s - t0 + 0.02 * (self.calls % 3) + off, e - t0 + off, text, 0.9))
        return Hypothesis(out, 0.01, len(audio) / self.sr)


def run(cfg, truth, jitter=0.0):
    sr = cfg.sample_rate
    total_end = truth[-1][1]
    asr = FakeASR(truth, sr, total_end, jitter)
    tr = StreamingTranscriber(cfg, asr)
    asr.tr = tr
    n_chunks = int((total_end + 2.0) * 1000 / cfg.chunk_ms)
    max_buf, partial_seen, updates = 0.0, set(), []
    for i in range(n_chunks):
        pos = i * cfg.chunk_ms / 1000
        tr.feed(Chunk(pos, pos, np.zeros(cfg.chunk_samples, dtype=np.float32)))
        up = tr.step()
        if up:
            updates.append(up)
            max_buf = max(max_buf, up.buffer_seconds)
            partial_seen.update(w.text for w in up.partial)
    updates.append(tr.finish())
    run.last_asr = asr
    return tr, updates, max_buf, partial_seen


def main():
    cfg = Config()
    truth = make_truth()
    tr, updates, max_buf, partial_seen = run(cfg, truth)

    expected = [t for _, _, t in truth]
    got = [w.text for w in tr.committed]
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")

    check("teks committed == kunci jawaban", got == expected,
          "" if got == expected else f"\n   dapat: {got[:12]}...\n   harus: {expected[:12]}...")
    check("tidak ada kata tidak-stabil yang ter-commit", not any("UNSTABLE" in g for g in got))
    check("kata tidak-stabil memang sempat muncul sebagai partial (tes bermakna)",
          any("UNSTABLE" in p for p in partial_seen))
    starts = [w.start for w in tr.committed]
    check("waktu kata committed berurutan", all(a <= b + 1e-6 for a, b in zip(starts, starts[1:])))
    end_of = {t: e for _, e, t in truth}
    bad = []
    for bstart, pr in run.last_asr.prompts:
        for tok in (pr or "").split():
            if tok in end_of and end_of[tok] > bstart + 0.06:
                bad.append((bstart, tok))
    check("prompt tidak berisi kata yang masih ada di dalam audio buffer", not bad,
          f"(pelanggaran: {bad[:3]})" if bad else "")
    check("prompt memang dipakai setelah buffer terpotong (tes bermakna)",
          any(pr for _, pr in run.last_asr.prompts))
    limit = cfg.max_buffer_s + cfg.hop_s + 0.2
    check(f"buffer maks {max_buf:.1f}s <= batas {limit:.1f}s", max_buf <= limit)
    check("update punya partial pada saat berjalan (bukan hanya di akhir)",
          any(u.partial for u in updates[:-1]))
    # --- drift timestamp antar-inference (penyebab kata "converts" hilang di tes mic_panjang) ---
    for J in (0.15, 0.25):
        trj, _, _, _ = run(Config(), truth, jitter=J)
        gj = [w.text for w in trj.committed]
        check(f"drift timestamp +-{J}s: tidak ada kata hilang atau ganda", gj == expected,
              "" if gj == expected else f"\n   hilang: {[x for x in expected if x not in gj][:5]}  ganda: {len(gj) - len(set(gj))}")
    old = Config()
    old.overlap_tol_s = 0.1            # perilaku lama
    tro, _, _, _ = run(old, truth, jitter=0.25)
    lost_old = len(expected) - len([w for w in tro.committed if w.text in set(expected)])
    check("tes drift memang mereproduksi bug lama (toleransi 0,1 s kehilangan kata)", lost_old > 0, f"({lost_old} kata hilang)")
    print(f"\nJumlah update: {len(updates)}, kata committed: {len(got)}/{len(expected)}")
    print("SEMUA TES LOLOS" if ok else "ADA TES GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
