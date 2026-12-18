import threading


def run_pipeline(source, transcriber, on_update, stop_event: threading.Event | None = None):
    source.start()
    try:
        while not source.finished and not (stop_event and stop_event.is_set()):
            chunk = source.read(timeout=0.2)
            if chunk is None:
                continue
            transcriber.feed(chunk)
            update = transcriber.step()
            if update is not None:
                on_update(update)
    finally:
        source.stop()
    if transcriber.audio_end > 0:
        on_update(transcriber.finish())
