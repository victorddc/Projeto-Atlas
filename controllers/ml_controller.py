import json
import queue
import threading

from flask import Response, current_app, jsonify, request, stream_with_context
from utils.json_utils import to_json_safe
from services.ml_service import train_active_root_gnn, classify_active_root_event, ml_status, preview_active_root_graphs


def train_gnn():
    data = request.get_json(silent=True) or {}
    epochs = int(data.get("epochs", 20) or 20)
    max_events = int(data.get("max_events", 12) or 12)
    try:
        result = train_active_root_gnn(epochs=epochs, max_events=max_events)
        return jsonify(to_json_safe(result))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_TRAIN_ERROR"}), 500


def train_gnn_stream():
    epochs = int(request.args.get("epochs", 20) or 20)
    max_events = int(request.args.get("max_events", 12) or 12)
    app = current_app._get_current_object()
    event_queue: queue.Queue = queue.Queue()

    def send_progress(payload):
        event_queue.put({
            "event": payload.get("type", "message"),
            "data": to_json_safe(payload),
        })

    def worker():
        with app.app_context():
            try:
                result = train_active_root_gnn(
                    epochs=epochs,
                    max_events=max_events,
                    progress_callback=send_progress,
                )
                event_queue.put({"event": "done", "data": to_json_safe(result)})
            except Exception as exc:
                event_queue.put({
                    "event": "train_error",
                    "data": {"error": str(exc), "error_code": "ML_TRAIN_ERROR"},
                })
            finally:
                event_queue.put(None)

    @stream_with_context
    def generate():
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        yield ": conectado\n\n"
        while True:
            item = event_queue.get()
            if item is None:
                break
            payload = json.dumps(item["data"], ensure_ascii=False)
            yield f"event: {item['event']}\ndata: {payload}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def classify_gnn():
    data = request.get_json(silent=True) or {}
    start_event = int(data.get("start_event", 0) or 0)
    n_events = int(data.get("num_events", 1) or 1)
    try:
        result = classify_active_root_event(start_event=start_event, n_events=n_events)
        return jsonify(to_json_safe(result))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_CLASSIFY_ERROR"}), 500


def status_gnn():
    try:
        return jsonify(to_json_safe(ml_status()))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_STATUS_ERROR"}), 500


def preview_gnn():
    start_event = int(request.args.get("start_event", 0) or 0)
    n_events = int(request.args.get("num_events", 1) or 1)
    max_tracks = int(request.args.get("max_tracks", 40) or 40)
    try:
        return jsonify(to_json_safe(preview_active_root_graphs(start_event=start_event, n_events=n_events, max_tracks=max_tracks)))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_PREVIEW_ERROR"}), 500
