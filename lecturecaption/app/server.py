import asyncio
import json
import threading
import time
from pathlib import Path
from statistics import median

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.audio_source import MicSource
from app.metrics import MetricsLogger
from app.pipeline import run_pipeline
from app.streaming import StreamingTranscriber

STATIC = Path(__file__).parent / "static"


class Hub:
    """Mengelola klien WebSocket dan SATU sesi mendengarkan."""

    def __init__(self, cfg, engine, source_factory=None, transcriber_factory=None,
                 log_dir="results/sessions"):
        self.cfg = cfg
        self.engine = engine
        self.source_factory = source_factory or (
            lambda device: MicSource(cfg.sample_rate, cfg.chunk_ms, device=device))
        self.transcriber_factory = transcriber_factory or (
            lambda: StreamingTranscriber(cfg, engine.transcribe))
        self.log_dir = Path(log_dir)
        self.clients = set()
        self.loop = None
        self.state = "ready"          # ready | listening | saving
        self.words = []               # kata committed sesi ini: {"w", "s"}
        self.audio_end = 0.0
        self._stop = None
        self._thread = None
        self.idle_stop_s = 10.0       # detik tanpa browser terhubung sebelum sesi dihentikan otomatis

    # ---------- info ----------
    def info(self):
        c = self.cfg
        return {"model": c.model_name, "device": c.device, "compute_type": c.compute_type,
                "hop_s": c.hop_s, "language": c.language,
                "load_seconds": getattr(self.engine, "load_seconds", None),
                "warmup_seconds": getattr(self.engine, "warmup_seconds", [])}

    def snapshot(self):
        return {"type": "snapshot", "state": self.state, "words": list(self.words),
                "audio_end": self.audio_end, "info": self.info()}

    # ---------- komunikasi ----------
    async def broadcast(self, msg):
        text = json.dumps(msg)
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                self.clients.discard(ws)

    def emit(self, msg):
        """Dipanggil dari thread sesi."""
        if self.loop is not None:
            asyncio.run_coroutine_threadsafe(self.broadcast(msg), self.loop)

    def _set_state(self, state):
        self.state = state
        self.emit({"type": "status", "state": state})

    # ---------- kontrol sesi ----------
    def start(self, device):
        if self.state != "ready":
            return {"type": "error", "message": "Sesi sedang berjalan. Berhenti dulu sebelum mulai lagi."}
        self.words = []
        self.audio_end = 0.0
        self._stop = threading.Event()
        try:
            source = self.source_factory(device)
            transcriber = self.transcriber_factory()
        except Exception as e:  # noqa: BLE001
            return {"type": "error", "message": f"Tidak bisa menyiapkan sesi: {e}"}
        self._set_state("listening")
        self.emit(self.snapshot())
        self._thread = threading.Thread(target=self._run, args=(source, transcriber), daemon=True)
        self._thread.start()
        return None

    def stop(self):
        if self._stop is not None:
            self._stop.set()

    def on_disconnect(self):
        """Jika semua browser terputus saat merekam (tab ditutup), hentikan sesi: mikrofon tidak boleh
        tetap aktif tanpa ada yang melihat. Jeda singkat membiarkan refresh halaman tidak memutus sesi."""
        if self.clients or self.state != "listening" or self.loop is None:
            return

        def check():
            if not self.clients and self.state == "listening":
                self.stop()
        self.loop.call_later(self.idle_stop_s, check)

    def clear(self):
        if self.state == "ready":
            self.words = []
            self.audio_end = 0.0
            self.emit(self.snapshot())

    def _run(self, source, tr):
        metrics = MetricsLogger(self.cfg)
        error = None

        def on_update(u):
            metrics.record(u, tr)
            new = [{"w": w.text, "s": round(w.start, 2)} for w in u.committed]
            self.words.extend(new)
            self.audio_end = u.audio_end
            recent = metrics.word_rows[-10:]
            disp = median(r["display_latency"] for r in recent) if recent else None
            comm = median(r["commit_latency"] for r in recent) if recent else None
            self.emit({"type": "update", "final": u.final, "audio_end": round(u.audio_end, 2),
                       "new": new,
                       "partial": [{"w": w.text, "s": round(w.start, 2)} for w in u.partial],
                       "infer": round(u.infer_seconds, 3), "buffer": round(u.buffer_seconds, 1),
                       "display_latency": None if disp is None else round(disp, 2),
                       "commit_latency": None if comm is None else round(comm, 2)})

        try:
            run_pipeline(source, tr, on_update, self._stop)
        except Exception as e:  # noqa: BLE001  (mis. mikrofon tidak bisa dibuka)
            error = f"{type(e).__name__}: {e}"

        self._set_state("saving")
        saved = None
        brief = None
        if metrics.update_rows:
            prefix = self.log_dir / time.strftime("session_%Y%m%d_%H%M%S")
            summ = metrics.save(prefix, tr, source)
            saved = str(prefix) + "_*"
            brief = {k: summ[k] for k in ("n_updates", "first_partial_latency_seconds",
                                          "word_display_latency_seconds", "word_commit_latency_seconds",
                                          "infer_seconds", "dropped_chunks")}
        self._set_state("ready")
        self.emit({"type": "stopped", "saved": saved, "summary": brief, "error": error})


def list_input_devices():
    try:
        import sounddevice as sd
        default_in = sd.default.device[0]
        devs = [{"index": i, "name": d["name"]} for i, d in enumerate(sd.query_devices())
                if d["max_input_channels"] > 0]
        return {"devices": devs, "default": default_in if isinstance(default_in, int) and default_in >= 0 else None}
    except Exception as e:  # noqa: BLE001
        return {"devices": [], "default": None, "error": str(e)}


def create_app(cfg, engine, source_factory=None, transcriber_factory=None, log_dir="results/sessions"):
    hub = Hub(cfg, engine, source_factory, transcriber_factory, log_dir)
    app = FastAPI(title="LectureCaption", docs_url=None, redoc_url=None)
    app.state.hub = hub

    @app.on_event("startup")
    async def _startup():
        hub.loop = asyncio.get_running_loop()

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    async def status():
        return JSONResponse({"state": hub.state, **hub.info()})

    @app.get("/api/devices")
    async def devices():
        return JSONResponse(list_input_devices())

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        hub.clients.add(websocket)
        try:
            await websocket.send_text(json.dumps(hub.snapshot()))
            while True:
                data = json.loads(await websocket.receive_text())
                kind = data.get("type")
                if kind == "start":
                    dev = data.get("device")
                    err = hub.start(dev if isinstance(dev, int) else None)
                    if err:
                        await websocket.send_text(json.dumps(err))
                elif kind == "stop":
                    hub.stop()
                elif kind == "clear":
                    hub.clear()
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.discard(websocket)
            hub.on_disconnect()

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
