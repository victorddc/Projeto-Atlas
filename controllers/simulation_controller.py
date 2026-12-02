from flask import request, jsonify, current_app
from services.trackml_service import build_trackml_simulation
from utils.json_utils import to_json_safe
from utils.plot_builder import build_collision_figure


def simulate_event():
    data = request.get_json(silent=True) or {}
    try:
        start_event = int(data.get("start_event", 0) or 0)
    except (TypeError, ValueError):
        start_event = 0
    try:
        n_events = int(data.get("num_events", 1) or 1)
    except (TypeError, ValueError):
        n_events = 1

    try:
        result = build_trackml_simulation(
            upload_folder=current_app.config["UPLOAD_FOLDER"],
            start_event=max(0, start_event),
            n_events=max(1, n_events),
        )
    except IndexError as exc:
        return jsonify({"error": str(exc), "error_code": "EVENT_OUT_OF_RANGE"}), 422
    except (ValueError, KeyError, FileNotFoundError) as exc:
        return jsonify({"error": str(exc), "error_code": "INVALID_TRACKML_INPUT"}), 400
    except Exception as exc:
        return jsonify({"error": f"Erro interno ao processar TrackML: {exc}", "error_code": "SIMULATION_INTERNAL_ERROR"}), 500

    return build_collision_figure(to_json_safe(result))
