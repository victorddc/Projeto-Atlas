"""Persistent, compact experiment summaries for the Results workspace.

Only aggregate metrics are stored here. Raw TrackML hits, graph edges and Plotly
figures remain outside the history file so repeated experiments stay cheap to
load and easy to audit.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ml.gnn_particle_classifier import GLOBAL_TASK


_LOCK = threading.RLock()
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_HISTORY_PATH = _PROJECT_ROOT / "models" / "experiment_results_history.json"
_LEGACY_TRAINING_PATH = _PROJECT_ROOT / "models" / "trackml_edge_gnn_training_history.json"
_MAX_ENTRIES = 500
_DISPLAY_TIMEZONE = "America/Fortaleza"


def _number(value, default=0.0, clamp_unit=False):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(result):
        return float(default)
    if clamp_unit:
        return max(0.0, min(1.0, result))
    return result


def _integer(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _mean(values):
    clean = [_number(value) for value in values if value is not None]
    return float(sum(clean) / len(clean)) if clean else 0.0


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_entries_unlocked():
    try:
        payload = json.loads(_HISTORY_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []
    entries = payload.get("entries", []) if isinstance(payload, dict) else payload
    return [item for item in entries if isinstance(item, dict)]


def _write_entries_unlocked(entries):
    _HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "description": "Resumos numéricos de treinos e reconstruções; não contém hits crus.",
        "updated_at": _timestamp(),
        "entries": entries[-_MAX_ENTRIES:],
    }
    temporary = _HISTORY_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, _HISTORY_PATH)


def _append(entry):
    with _LOCK:
        entries = _load_entries_unlocked()
        entries.append(entry)
        _write_entries_unlocked(entries)
    return entry


def _model_generation(task_key):
    task = str(task_key or "").strip()
    match = re.search(r"(?:^|_)v(\d+)(?:_|$)", task, flags=re.I)
    return f"v{match.group(1)}" if match else ("não registrada" if not task else "legada")


def _base_entry(operation, result):
    timestamp = _timestamp()
    manifest = result.get("trackml_manifest") if isinstance(result.get("trackml_manifest"), dict) else {}
    task_key = str(result.get("task_key") or result.get("model_task") or "").strip()
    return {
        "id": uuid.uuid4().hex[:12],
        "timestamp": timestamp,
        "timestamp_utc": timestamp,
        "timezone": _DISPLAY_TIMEZONE,
        "operation": operation,
        "dataset_type": str(result.get("dataset_type") or "TrackML"),
        "dataset_key": str(result.get("dataset_key") or "trackml-local"),
        "trackml_label": str(result.get("trackml_label") or manifest.get("label") or "TrackML não identificado"),
        "trackml_manifest": manifest,
        "status": str(result.get("status") or "ok"),
        "model_task": task_key,
        "model_generation": _model_generation(task_key),
        "model_compatible": bool(task_key and task_key == GLOBAL_TASK),
        "comparison_group": task_key or "legacy_unidentified",
    }


def record_training_result(result):
    """Record one completed training run without persisting graph samples."""
    result = result if isinstance(result, dict) else {}
    history = [row for row in (result.get("history") or []) if isinstance(row, dict)]
    last = history[-1] if history else {}
    entry = _base_entry("training", result)
    entry.update({
        "metrics": {
            "val_accuracy": _number(result.get("best_val_accuracy"), clamp_unit=True),
            "val_f1": _number(result.get("best_val_f1"), clamp_unit=True),
            "balanced_accuracy": _number(result.get("best_val_balanced_accuracy"), clamp_unit=True),
            "selection_score": _number(result.get("best_selection_score"), clamp_unit=True),
            "train_loss": _number(last.get("train_loss")),
            "val_loss": _number(last.get("val_loss")),
        },
        "counts": {
            "epochs": _integer(result.get("epochs_run"), len(history)),
            "epochs_run": _integer(result.get("epochs_run"), len(history)),
            "epochs_requested": _integer(result.get("epochs_requested"), len(history)),
            "epochs_total": _integer(result.get("epochs_trained_total"), max([_integer(row.get("epoch")) for row in history] or [len(history)])),
            "epochs_processed_total": _integer(result.get("epochs_processed_total"), max([_integer(row.get("epoch")) for row in history] or [len(history)])),
            "best_epoch": _integer(result.get("best_epoch")),
            "graphs": _integer(result.get("num_graphs")),
            "edges": _integer(result.get("num_edges_trainable")),
            "true_edges": _integer(result.get("true_edges")),
            "false_edges": _integer(result.get("false_edges")),
            "events": _integer(result.get("trackml_total_events")),
        },
        "configuration": {
            "scope": str(result.get("training_scope") or "truth_independent_geometric_sectors"),
            "validation_scope": str(result.get("validation_scope") or "not_recorded"),
            "validation_is_independent_event": bool(result.get("validation_is_independent_event")),
            "memory_loaded": bool(result.get("memory_loaded")),
            "task_key": str(result.get("task_key") or ""),
        },
        "coverage": result.get("graph_coverage") if isinstance(result.get("graph_coverage"), dict) else {},
    })
    return _append(entry)


def _prediction_metric(prediction, obj, key):
    prediction = prediction if isinstance(prediction, dict) else {}
    obj = obj if isinstance(obj, dict) else {}
    reco = obj.get("reco") if isinstance(obj.get("reco"), dict) else {}
    value = prediction.get(key)
    if value is None:
        value = reco.get(key)
    return _number(value, clamp_unit=True)


def _has_prediction_metric(prediction, obj, key):
    prediction = prediction if isinstance(prediction, dict) else {}
    obj = obj if isinstance(obj, dict) else {}
    reco = obj.get("reco") if isinstance(obj.get("reco"), dict) else {}
    return prediction.get(key) is not None or reco.get(key) is not None


def record_reconstruction_result(result):
    """Record aggregate reconstruction quality and class distribution."""
    result = result if isinstance(result, dict) else {}
    predictions = [item for item in (result.get("predictions") or []) if isinstance(item, dict)]
    objects = [item for item in (result.get("objects") or []) if isinstance(item, dict)]
    count = max(len(predictions), len(objects))
    confidences, purities, efficiencies, edge_precisions = [], [], [], []
    model_confidences, edge_accuracies, edge_f1_values, edge_balanced_values = [], [], [], []
    class_counts = {"falha": 0, "instavel": 0, "aceitavel": 0, "boa": 0, "excelente": 0}
    lots = set()

    for index in range(count):
        pred = predictions[index] if index < len(predictions) else {}
        obj = objects[index] if index < len(objects) else {}
        reco = obj.get("reco") if isinstance(obj.get("reco"), dict) else {}
        confidence = _prediction_metric(pred, obj, "confidence")
        if not _has_prediction_metric(pred, obj, "confidence"):
            confidence = _number(reco.get("quality_score"), clamp_unit=True)
        confidences.append(confidence)
        purities.append(_prediction_metric(pred, obj, "purity"))
        efficiencies.append(_prediction_metric(pred, obj, "coverage"))
        edge_precisions.append(_prediction_metric(pred, obj, "edge_precision"))
        model_confidences.append(_prediction_metric(pred, obj, "model_confidence"))
        edge_accuracies.append(_prediction_metric(pred, obj, "edge_accuracy"))
        edge_f1_values.append(_prediction_metric(pred, obj, "edge_f1"))
        edge_balanced_values.append(_prediction_metric(pred, obj, "edge_balanced_accuracy"))
        if confidence >= 0.8:
            grade = "excelente"
        elif confidence >= 0.6:
            grade = "boa"
        elif confidence >= 0.4:
            grade = "aceitavel"
        elif confidence >= 0.2:
            grade = "instavel"
        else:
            grade = "falha"
        class_counts[grade] += 1
        raw_lot = pred.get("visual_batch") or pred.get("source_batch") or reco.get("visual_batch") or reco.get("source_batch") or obj.get("visual_batch")
        lot = _integer(raw_lot)
        if lot > 0:
            lots.add(lot)

    entry = _base_entry("reconstruction", result)
    entry.update({
        "metrics": {
            "confidence": _mean(confidences),
            "efficiency": _mean(efficiencies),
            "purity": _mean(purities),
            "edge_precision": _mean(edge_precisions),
            "model_confidence": _mean(model_confidences),
            "edge_accuracy": _mean(edge_accuracies),
            "edge_f1": _mean(edge_f1_values),
            "edge_balanced_accuracy": _mean(edge_balanced_values),
            "acceptable_rate": _mean([value >= 0.4 for value in confidences]),
            "excellent_rate": _mean([value >= 0.8 for value in confidences]),
        },
        "counts": {
            "tracks": count,
            "lots": len(lots) or int(math.ceil(count / 3)) if count else 0,
            "events": _integer(result.get("n_events"), 1),
            "memories": len(result.get("memory_paths_used") or []),
            "eligible_tracks": _integer((result.get("graph_coverage") or {}).get("eligible_particles")),
            "graph_tracks": _integer((result.get("graph_coverage") or {}).get("selected_particles")),
            "omitted_tracks": _integer((result.get("graph_coverage") or {}).get("omitted_particles")),
        },
        "class_counts": class_counts,
        "configuration": {
            "mode": str(result.get("reconstruction_mode") or "fast"),
            "hybrid_enabled": bool(result.get("hybrid_enabled")),
            "beam_width": _integer(result.get("beam_width"), 3),
            "selected_batches": [_integer(value) for value in (result.get("selected_batches") or [])],
            "evaluation_on_seen_dataset": bool(result.get("evaluation_on_seen_dataset")),
            "evaluation_note": str(result.get("evaluation_note") or ""),
        },
        "coverage": result.get("graph_coverage") if isinstance(result.get("graph_coverage"), dict) else {},
    })
    return _append(entry)


def _legacy_training_entry():
    """Expose the current checkpoint's last training when history predates this service."""
    try:
        data = json.loads(_LEGACY_TRAINING_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("status") != "ok":
            return None
        stamp = datetime.fromtimestamp(_LEGACY_TRAINING_PATH.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    history = [row for row in (data.get("history") or []) if isinstance(row, dict)]
    last = history[-1] if history else {}
    epoch_values = [_integer(row.get("epoch")) for row in history]
    manifest = data.get("trackml_manifest") if isinstance(data.get("trackml_manifest"), dict) else {}
    return {
        "id": "checkpoint-inicial",
        "timestamp": stamp,
        "operation": "training",
        "dataset_type": str(data.get("dataset_type") or "TrackML"),
        "dataset_key": str(data.get("dataset_key") or "checkpoint-local"),
        "trackml_label": str(data.get("trackml_label") or manifest.get("label") or "Checkpoint anterior sem manifesto TrackML"),
        "trackml_manifest": manifest,
        "timezone": _DISPLAY_TIMEZONE,
        "status": "ok",
        "source": "checkpoint_existente",
        "metrics": {
            "val_accuracy": _number(data.get("best_val_accuracy"), clamp_unit=True),
            "val_f1": _number(data.get("best_val_f1"), clamp_unit=True),
            "balanced_accuracy": _number(data.get("best_val_balanced_accuracy"), clamp_unit=True),
            "selection_score": _number(data.get("best_selection_score"), clamp_unit=True),
            "train_loss": _number(last.get("train_loss")),
            "val_loss": _number(last.get("val_loss")),
        },
        "counts": {
            "epochs": len(history),
            "epochs_run": len(history),
            "epochs_total": max(epoch_values or [len(history)]),
            "best_epoch": _integer(data.get("best_epoch")),
            "graphs": _integer(data.get("num_graphs")),
            "edges": _integer(data.get("num_edges_trainable")),
            "true_edges": _integer(data.get("true_edges")),
            "false_edges": _integer(data.get("false_edges")),
        },
        "configuration": {
            "scope": str(data.get("training_scope") or "global_full_event"),
            "memory_loaded": bool(data.get("memory_loaded")),
            "task_key": str(data.get("task_key") or ""),
        },
    }


def _summary(entries):
    comparable = [item for item in entries if item.get("model_compatible") is True]
    trainings = [item for item in comparable if item.get("operation") == "training"]
    reconstructions = [item for item in comparable if item.get("operation") == "reconstruction"]
    latest_reco = reconstructions[-1] if reconstructions else None
    best_reco = max(reconstructions, key=lambda item: _number((item.get("metrics") or {}).get("efficiency")), default=None)
    best_training = max(trainings, key=lambda item: _number((item.get("metrics") or {}).get("val_f1")), default=None)
    first_eff = _number((reconstructions[0].get("metrics") or {}).get("efficiency")) if reconstructions else 0.0
    last_eff = _number((latest_reco.get("metrics") or {}).get("efficiency")) if latest_reco else 0.0
    return {
        "total_runs": len(entries),
        "comparable_runs": len(comparable),
        "legacy_runs": len(entries) - len(comparable),
        "training_runs": len(trainings),
        "reconstruction_runs": len(reconstructions),
        "total_tracks": sum(_integer((item.get("counts") or {}).get("tracks")) for item in reconstructions),
        "latest_reconstruction": latest_reco,
        "best_reconstruction": best_reco,
        "best_training": best_training,
        "efficiency_delta": last_eff - first_eff if len(reconstructions) >= 2 else 0.0,
    }


def _upgrade_entry_schema(entry):
    changed = False
    if not entry.get("timestamp_utc") and entry.get("timestamp"):
        entry["timestamp_utc"] = entry["timestamp"]
        changed = True
    if not entry.get("timezone"):
        entry["timezone"] = _DISPLAY_TIMEZONE
        changed = True
    if not entry.get("trackml_label"):
        entry["trackml_label"] = "TrackML não registrado nesta versão do histórico"
        changed = True
    if not isinstance(entry.get("trackml_manifest"), dict):
        entry["trackml_manifest"] = {}
        changed = True
    configuration = entry.get("configuration") if isinstance(entry.get("configuration"), dict) else {}
    task_key = str(entry.get("model_task") or configuration.get("task_key") or "").strip()
    expected = {
        "model_task": task_key,
        "model_generation": _model_generation(task_key),
        "model_compatible": bool(task_key and task_key == GLOBAL_TASK),
        "comparison_group": task_key or "legacy_unidentified",
    }
    for key, value in expected.items():
        if entry.get(key) != value:
            entry[key] = value
            changed = True
    counts = entry.get("counts") if isinstance(entry.get("counts"), dict) else {}
    if entry.get("operation") == "training":
        epochs_run = _integer(counts.get("epochs_run"), _integer(counts.get("epochs")))
        epochs_total = _integer(counts.get("epochs_total"), max(_integer(counts.get("best_epoch")), epochs_run))
        for key, value in (("epochs_run", epochs_run), ("epochs_total", epochs_total), ("epochs_processed_total", max(epochs_total, epochs_run))):
            if key not in counts:
                counts[key] = value
                changed = True
    entry["counts"] = counts
    return changed


def get_results_history(limit=250, operation=None):
    with _LOCK:
        entries = _load_entries_unlocked()
        if not any(item.get("operation") == "training" for item in entries):
            legacy = _legacy_training_entry()
            if legacy:
                entries.append(legacy)
                _write_entries_unlocked(entries)
        upgraded = False
        for item in entries:
            upgraded = _upgrade_entry_schema(item) or upgraded
        if upgraded:
            _write_entries_unlocked(entries)
    entries.sort(key=lambda item: str(item.get("timestamp") or ""))
    filtered = entries
    if operation in {"training", "reconstruction"}:
        filtered = [item for item in entries if item.get("operation") == operation]
    bounded = filtered[-max(1, min(_integer(limit, 250), _MAX_ENTRIES)):]
    return {
        "status": "ok",
        "history_path": str(_HISTORY_PATH),
        "entries": bounded,
        "summary": _summary(entries),
    }
