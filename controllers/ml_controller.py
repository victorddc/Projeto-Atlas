import json
import queue
import threading

from flask import Response, current_app, jsonify, request, stream_with_context
from utils.json_utils import to_json_safe
from services.ml_service import train_active_root_gnn, classify_active_root_event, ml_status, preview_active_root_graphs, reset_gnn_memory, import_gnn_memory_bundle, save_last_training_memory
from services.results_service import record_training_result, record_reconstruction_result, get_results_history


_ML_OPERATION_LOCK = threading.Lock()
_ML_STATE_LOCK = threading.Lock()
_ML_OPERATION_STATE = {"active": False, "operation": None}


def _begin_ml_operation(operation):
    if not _ML_OPERATION_LOCK.acquire(blocking=False):
        with _ML_STATE_LOCK:
            active_operation = _ML_OPERATION_STATE.get("operation") or "outra operação neural"
        return False, active_operation
    with _ML_STATE_LOCK:
        _ML_OPERATION_STATE.update({"active": True, "operation": str(operation)})
    return True, None


def _end_ml_operation():
    with _ML_STATE_LOCK:
        _ML_OPERATION_STATE.update({"active": False, "operation": None})
    if _ML_OPERATION_LOCK.locked():
        _ML_OPERATION_LOCK.release()


def _busy_response(active_operation):
    return jsonify({
        "error": f"A GNN já está executando {active_operation}. Aguarde a conclusão antes de iniciar outra operação.",
        "error_code": "ML_OPERATION_BUSY",
        "active_operation": active_operation,
    }), 409


def train_gnn():
    data = request.get_json(silent=True) or {}
    try:
        epochs, max_events = _training_options(data)
    except (ValueError, TypeError):
        return jsonify({"error": "Use 1 a 500 épocas e 1 a 100 eventos.", "error_code": "INVALID_TRAINING_OPTIONS"}), 400
    # O treino usa setores geométricos do evento; lotes são apenas agrupamentos visuais.
    acquired, active_operation = _begin_ml_operation("treinamento")
    if not acquired:
        return _busy_response(active_operation)
    try:
        result = train_active_root_gnn(epochs=epochs, max_events=max_events, selected_batches=None, source=data.get("source", "auto"))
        try:
            result["results_history_id"] = record_training_result(result).get("id")
        except Exception as history_exc:
            current_app.logger.warning("Falha ao registrar resumo do treino: %s", history_exc)
        return jsonify(to_json_safe(result))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_TRAIN_ERROR"}), 500
    finally:
        _end_ml_operation()


def _training_options(source):
    epochs, events = int(source.get("epochs", 20)), int(source.get("max_events", 4))
    if not 1 <= epochs <= 500 or not 1 <= events <= 100:
        raise ValueError("Invalid training limits")
    return epochs, events


def train_gnn_stream():
    try:
        epochs, max_events = _training_options(request.args)
    except (ValueError, TypeError):
        return jsonify({"error": "Use 1 a 500 épocas e 1 a 100 eventos.", "error_code": "INVALID_TRAINING_OPTIONS"}), 400
    app = current_app._get_current_object()
    training_source = request.args.get("source", "auto")
    event_queue: queue.Queue = queue.Queue()

    def send_progress(payload):
        event_queue.put({
            "event": payload.get("type", "message"),
            "data": to_json_safe(payload),
        })

    def worker():
        with app.app_context():
            acquired, active_operation = _begin_ml_operation("treinamento")
            if not acquired:
                event_queue.put({
                    "event": "train_error",
                    "data": {
                        "error": f"A GNN já está executando {active_operation}. Aguarde a conclusão.",
                        "error_code": "ML_OPERATION_BUSY",
                        "active_operation": active_operation,
                    },
                })
                event_queue.put(None)
                return
            try:
                result = train_active_root_gnn(
                    epochs=epochs,
                    max_events=max_events,
                    selected_batches=None,
                    progress_callback=send_progress,
                    source=training_source,
                )
                try:
                    result["results_history_id"] = record_training_result(result).get("id")
                except Exception as history_exc:
                    current_app.logger.warning("Falha ao registrar resumo do treino: %s", history_exc)
                event_queue.put({"event": "done", "data": to_json_safe(result)})
            except Exception as exc:
                event_queue.put({
                    "event": "train_error",
                    "data": {"error": str(exc), "error_code": "ML_TRAIN_ERROR"},
                })
            finally:
                _end_ml_operation()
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
    # A cabeça MLP e a busca geométrica são parte fixa da inferência. A GNN
    # propõe arestas; este segundo estágio reduz saltos e caminhos quebrados.
    use_hybrid = True
    beam_width = max(3, int(data.get("beam_width", 3) or 3))
    selected_batches = data.get("selected_batches") or []
    reconstruction_mode = data.get("reconstruction_mode", "fast")
    max_tracks = data.get("max_tracks")
    acquired, active_operation = _begin_ml_operation("reconstrução")
    if not acquired:
        return _busy_response(active_operation)
    try:
        result = classify_active_root_event(
            start_event=start_event,
            n_events=n_events,
            use_hybrid=bool(use_hybrid),
            beam_width=beam_width,
            selected_batches=selected_batches,
            reconstruction_mode=reconstruction_mode,
            max_tracks=max_tracks,
        )
        try:
            result["results_history_id"] = record_reconstruction_result(result).get("id")
        except Exception as history_exc:
            current_app.logger.warning("Falha ao registrar resumo da reconstrução: %s", history_exc)
        return jsonify(to_json_safe(result))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_CLASSIFY_ERROR"}), 500
    finally:
        _end_ml_operation()


def status_gnn():
    try:
        status = ml_status()
        with _ML_STATE_LOCK:
            status["operation_active"] = bool(_ML_OPERATION_STATE.get("active"))
            status["active_operation"] = _ML_OPERATION_STATE.get("operation")
        return jsonify(to_json_safe(status))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_STATUS_ERROR"}), 500


def reset_memory_gnn():
    acquired, active_operation = _begin_ml_operation("limpeza de memória")
    if not acquired:
        return _busy_response(active_operation)
    try:
        return jsonify(to_json_safe(reset_gnn_memory()))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_RESET_MEMORY_ERROR"}), 500
    finally:
        _end_ml_operation()


def save_memory_gnn():
    acquired, active_operation = _begin_ml_operation("gravação de memória")
    if not acquired:
        return _busy_response(active_operation)
    try:
        return jsonify(to_json_safe(save_last_training_memory()))
    except ValueError as exc:
        return jsonify({"error": str(exc), "error_code": "ML_SAVE_MEMORY_STATE_ERROR"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_SAVE_MEMORY_ERROR"}), 500
    finally:
        _end_ml_operation()


def upload_memory_bundle_gnn():
    acquired, active_operation = _begin_ml_operation("importação de memória")
    if not acquired:
        return _busy_response(active_operation)
    try:
        files = request.files.getlist("memory_files")
        if not files:
            files = list(request.files.values())
        return jsonify(to_json_safe(import_gnn_memory_bundle(files)))
    except ValueError as exc:
        return jsonify({"error": str(exc), "error_code": "ML_UPLOAD_MEMORY_BUNDLE_FORM_ERROR"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_UPLOAD_MEMORY_BUNDLE_ERROR"}), 500
    finally:
        _end_ml_operation()


def preview_gnn():
    start_event = int(request.args.get("start_event", 0) or 0)
    n_events = int(request.args.get("num_events", 1) or 1)
    max_tracks = int(request.args.get("max_tracks", 40) or 40)
    try:
        return jsonify(to_json_safe(preview_active_root_graphs(start_event=start_event, n_events=n_events, max_tracks=max_tracks)))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_PREVIEW_ERROR"}), 500


def results_history_gnn():
    try:
        limit = int(request.args.get("limit", 250) or 250)
        operation = request.args.get("operation") or None
        return jsonify(to_json_safe(get_results_history(limit=limit, operation=operation)))
    except Exception as exc:
        return jsonify({"error": str(exc), "error_code": "ML_RESULTS_HISTORY_ERROR"}), 500


