import json
import sys
import tempfile
import time
from pathlib import Path

from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_fake_server import SCRIPT, build_dev_app  # noqa: E402


def main():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")

    logdir = Path(tempfile.mkdtemp())
    app, cfg = build_dev_app(logdir)
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        check("/api/status memuat info model", st["model"].startswith("SIMULASI") and st["state"] == "ready")
        check("halaman utama terlayani", "LectureCaption" in client.get("/").text)
        check("font lokal terlayani (offline)", client.get("/static/fonts/literata-latin-wght-normal.woff2").status_code == 200)

        with client.websocket_connect("/ws") as ws:
            snap = json.loads(ws.receive_text())
            check("snapshot awal kosong & siap", snap["type"] == "snapshot" and snap["state"] == "ready" and snap["words"] == [])

            ws.send_text(json.dumps({"type": "start", "device": None}))
            updates, saw_partial, t_end = [], False, time.time() + 40
            while time.time() < t_end and len(updates) < 9:
                m = json.loads(ws.receive_text())
                if m["type"] == "update":
                    updates.append(m)
                    saw_partial |= bool(m["partial"])
            check("update berdatangan saat sesi berjalan", len(updates) >= 9, f"({len(updates)})")
            check("ada partial pada saat berjalan", saw_partial)
            committed_so_far = " ".join(w["w"] for u in updates for w in u["new"])
            check("kata committed sesuai skrip", committed_so_far.startswith("Good morning everyone,"), f"('{committed_so_far[:50]}')")
            check("metrik latency terisi", any(u["display_latency"] is not None for u in updates))

            ws.send_text(json.dumps({"type": "start", "device": None}))
            err = None
            for _ in range(20):
                m = json.loads(ws.receive_text())
                if m["type"] == "error":
                    err = m
                    break
                if m["type"] == "stopped":
                    break
            check("start ganda ditolak", err is not None and "berjalan" in err["message"])

            ws.send_text(json.dumps({"type": "stop"}))
            stopped = None
            for _ in range(100):
                m = json.loads(ws.receive_text())
                if m["type"] == "stopped":
                    stopped = m
                    break
            check("pesan 'stopped' diterima", stopped is not None)
            files = sorted(p.name for p in logdir.iterdir())
            check("log sesi tersimpan (3 berkas)", len(files) == 3 and any(f.endswith("_summary.json") for f in files), f"({files})")
            summary = json.loads(next(logdir.glob("*_summary.json")).read_text(encoding="utf-8"))
            check("ringkasan memuat transkrip", summary["transcript"].startswith("Good morning everyone,"))

            ws.send_text(json.dumps({"type": "clear"}))
            snap2 = None
            for _ in range(20):
                m = json.loads(ws.receive_text())
                if m["type"] == "snapshot" and m["words"] == []:
                    snap2 = m
                    break
            check("clear mengosongkan transkrip", snap2 is not None)

        # --- tab ditutup saat merekam: sesi harus berhenti sendiri dan tersimpan ---
        hub = app.state.hub
        hub.idle_stop_s = 1.0
        before = len(list(logdir.glob("*_summary.json")))
        with client.websocket_connect("/ws") as ws2:
            json.loads(ws2.receive_text())
            ws2.send_text(json.dumps({"type": "start", "device": None}))
            for _ in range(400):
                m = json.loads(ws2.receive_text())
                if m["type"] == "update" and m["new"]:
                    break
        t_wait = time.time() + 15
        while time.time() < t_wait and not (hub.state == "ready" and len(list(logdir.glob("*_summary.json"))) > before):
            time.sleep(0.2)
        check("sesi berhenti otomatis saat semua browser terputus", hub.state == "ready")
        check("sesi yang berhenti otomatis tetap tersimpan", len(list(logdir.glob("*_summary.json"))) == before + 1)

    print("\nSEMUA TES LOLOS" if ok else "\nADA TES GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
