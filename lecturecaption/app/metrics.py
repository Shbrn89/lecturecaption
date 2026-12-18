import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from app.streaming import norm


def _stats(values):
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "max": round(float(a.max()), 3)}


class MetricsLogger:
    def __init__(self, cfg):
        self.cfg = cfg
        self.update_rows = []
        self.word_rows = []
        self._seen = []              # (t_wall, Word) pernah tampil sebagai partial
        self._first_display_t = None
        self._first_word_start = None
        self.first_partial_latency = None
        self.transcript = ""

    def record(self, u, tr):
        """Panggil sekali per Update. `tr` = StreamingTranscriber (untuk arrival_time)."""
        now = u.t_commit
        backlog = max(0.0, u.t_start - tr.arrival_time(u.audio_end))
        idx = len(self.update_rows)

        # first-partial: teks pertama yang pernah tampil
        shown = list(u.committed) + list(u.partial)
        if self._first_display_t is None and shown:
            self._first_display_t = now
            self._first_word_start = shown[0].start
            self.first_partial_latency = now - tr.arrival_time(self._first_word_start)

        for w in u.committed:
            first = now
            for t, p in self._seen:                      # kemunculan paling awal dengan teks sama
                if norm(p.text) == norm(w.text) and abs(p.start - w.start) < 0.5:
                    first = t
                    break
            ready = tr.arrival_time(w.end)
            self.word_rows.append({
                "update": idx, "word": w.text, "start": round(w.start, 3), "end": round(w.end, 3),
                "duration": round(w.end - w.start, 3), "prob": round(w.prob, 3),
                "display_latency": round(first - ready, 3), "commit_latency": round(now - ready, 3)})

        for w in u.partial:
            self._seen.append((now, w))
        self._seen = [(t, p) for t, p in self._seen if t > now - 30.0]

        self.update_rows.append({
            "update": idx, "audio_end": round(u.audio_end, 3), "infer_seconds": round(u.infer_seconds, 4),
            "rtf": round(u.rtf, 4), "buffer_seconds": round(u.buffer_seconds, 2),
            "backlog": round(backlog, 4), "new_committed": len(u.committed), "n_partial": len(u.partial),
            "final": int(u.final),
            "raw_text": u.raw_text, "committed_text": " ".join(w.text for w in u.committed),
            "partial_text": " ".join(w.text for w in u.partial),
            "dropped_text": u.dropped_text, "commit_end": u.commit_end, "prompt": u.prompt})

    def summary(self, tr=None, source=None):
        ups = [r for r in self.update_rows if not r["final"]]   # update akhir (flush) tidak mewakili kondisi berjalan
        infer = [r["infer_seconds"] for r in ups]
        keep_up = (sum(1 for x in infer if x < self.cfg.hop_s) / len(infer)) if infer else None
        return {
            "config": asdict(self.cfg),
            "n_updates": len(self.update_rows),
            "infer_seconds": _stats(infer),
            "rtf": _stats([r["rtf"] for r in ups]),
            "backlog_seconds": _stats([r["backlog"] for r in ups]),
            "buffer_seconds": _stats([r["buffer_seconds"] for r in ups]),
            "fraction_updates_faster_than_hop": None if keep_up is None else round(keep_up, 3),
            "first_partial_latency_seconds": None if self.first_partial_latency is None else round(self.first_partial_latency, 3),
            "word_display_latency_seconds": _stats([r["display_latency"] for r in self.word_rows]),
            "word_commit_latency_seconds": _stats([r["commit_latency"] for r in self.word_rows]),
            "dropped_chunks": getattr(source, "dropped", None),
            "overflows": getattr(source, "overflows", None),
            "transcript": tr.committed_text if tr is not None else None,
        }

    def save(self, prefix, tr=None, source=None):
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        for name, rows in (("updates", self.update_rows), ("words", self.word_rows)):
            if not rows:
                continue
            with open(f"{prefix}_{name}.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)
        summ = self.summary(tr, source)
        Path(f"{prefix}_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
        return summ


def timestamp_tag():
    return time.strftime("stream_%Y%m%d_%H%M%S")
