"""Read-only TrackML event library with fixed holdouts and rotating training."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from flask import current_app, has_app_context

from utils.trackml_reader import read_event, scan_trackml_events

ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = ROOT / "data" / "trackml_library.json"
SPLIT_VERSION = "trackml_library_event_split_v1"


def library_folder():
    configured = None
    if has_app_context():
        configured = current_app.config.get("TRACKML_LIBRARY_FOLDER")
    candidates = [
        Path(configured).expanduser() if configured else None,
        Path(os.environ["TRACKML_LIBRARY_FOLDER"]).expanduser() if os.environ.get("TRACKML_LIBRARY_FOLDER") else None,
        ROOT.parent / "CSV" / "train" / "_1",
        ROOT.parent / "CSV" / "train_1",
        ROOT.parent / "Programa" / "CSV" / "train_1",
        ROOT.parent.parent / "CSV" / "train" / "_1",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_dir():
            return candidate.resolve()
    return next((p for p in candidates if p is not None), ROOT.parent / "CSV" / "train" / "_1")


def _write(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, STATE_PATH)


def _historical_event_ids():
    seen = set()
    fields = {"event_id", "event_ids", "trackml_event_ids", "seen_training_event_ids", "training_event_ids", "last_train_event_ids"}

    def visit(value, key=""):
        if isinstance(value, dict):
            for k, v in value.items():
                if k in fields:
                    visit(v, k)
                elif isinstance(v, (dict, list, tuple)):
                    visit(v, k)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item, key)
        elif key in fields and value is not None:
            text = str(value)
            if text.isdigit():
                seen.add(text)

    model_root = ROOT / "models"
    if model_root.is_dir():
        for path in model_root.rglob("*.json"):
            try:
                visit(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
    checkpoint_path = model_root / "session" / "trackml_edge_gnn_session.pt"
    if checkpoint_path.is_file():
        try:
            from ml.gnn_particle_classifier import _load_torch_checkpoint
            checkpoint = _load_torch_checkpoint(str(checkpoint_path), map_location="cpu")
            visit(checkpoint)
        except Exception:
            pass
    return seen


def _signature(event):
    return {
        suffix: {"size": int(Path(path).stat().st_size), "mtime_ns": int(Path(path).stat().st_mtime_ns)}
        for suffix, path in sorted((event.get("files") or {}).items())
        if Path(path).is_file()
    }


def ensure_library():
    folder = library_folder()
    events = [e for e in scan_trackml_events(str(folder)) if e.get("complete")]
    if len(events) < 12:
        raise ValueError("A biblioteca precisa de pelo menos 12 eventos completos para reservar eventos inteiros.")
    by_id = {str(e["event_id"]): e for e in events}
    current = {eid: _signature(event) for eid, event in by_id.items()}
    if STATE_PATH.is_file():
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if state.get("version") != SPLIT_VERSION:
            raise ValueError("A biblioteca mudou. Preserve a divisão existente antes de configurar outra campanha.")
        saved = state.get("file_versions") or {}
        for eid, signature in saved.items():
            if eid not in current or current[eid] != signature:
                raise ValueError(f"Os arquivos do evento {eid} mudaram ou faltam. A avaliação fixa foi preservada; restaure a biblioteca.")
        roles = dict(state.get("roles") or {})
        added = sorted(set(by_id) - set(roles))
        # New events are training-only; existing holdout membership is immutable.
        for eid in added:
            roles[eid] = "train"
        state["roles"] = roles
        state["file_versions"] = current
        state["folder"] = str(folder)
        state.setdefault("cycle_trained_event_ids", [])
        if added:
            state["split_id"] = hashlib.sha256((state.get("split_id", "") + ":" + ":".join(added)).encode()).hexdigest()
            _write(state)
        return state

    historical = _historical_event_ids()
    clean = [eid for eid in by_id if eid not in historical]
    clean.sort(key=lambda eid: hashlib.sha256(f"{SPLIT_VERSION}:{eid}".encode()).hexdigest())
    reserve = max(2, int(round(len(clean) * 0.1)))
    if len(clean) - 3 * reserve < 1:
        raise ValueError("Não há eventos novos suficientes para calibração, validação e teste separados.")
    roles = {eid: "train" for eid in historical if eid in by_id}
    train_count = len(clean) - 3 * reserve
    for eid in clean[:train_count]:
        roles[eid] = "train"
    offset = train_count
    for role in ("calibration", "validation", "test"):
        for eid in clean[offset:offset + reserve]:
            roles[eid] = role
        offset += reserve
    role_ids = {role: sorted(eid for eid, value in roles.items() if value == role) for role in ("train", "calibration", "validation", "test")}
    split_payload = {"version": SPLIT_VERSION, "roles": roles, "file_versions": current}
    split_id = hashlib.sha256(json.dumps(split_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    state = {
        "version": SPLIT_VERSION, "folder": str(folder), "split_id": split_id,
        "roles": roles, "file_versions": current, "legacy_event_ids": sorted(historical.intersection(by_id)),
        "cursor": 0, "cycle": 0, "completed_runs": 0, "cycle_trained_event_ids": [],
        "trained_event_ids": sorted(historical.intersection(by_id)), "last_train_event_ids": [],
        "calibration_event_ids": role_ids["calibration"], "validation_event_ids": role_ids["validation"],
        "research_test_event_ids": role_ids["test"], "evaluation_sectors": [0, 1, 2, 3], "graph_hit_cap": 640,
    }
    _write(state)
    return state


def select_training_events(state, count):
    pool = sorted(eid for eid, role in (state.get("roles") or {}).items() if role == "train")
    if not pool:
        return []
    count = max(1, min(100, int(count)))
    visited = set(state.get("cycle_trained_event_ids") or [])
    remaining = [eid for eid in pool if eid not in visited]
    if not remaining:
        remaining = pool
    cursor = int(state.get("cursor", 0)) % len(pool)
    ordered = pool[cursor:] + pool[:cursor]
    remaining_set = set(remaining)
    return [eid for eid in ordered if eid in remaining_set][:count]


def library_status():
    state = ensure_library()
    counts = {role: 0 for role in ("train", "calibration", "validation", "test")}
    for role in (state.get("roles") or {}).values():
        if role in counts:
            counts[role] += 1
    return {
        "available": True, "folder": str(library_folder()), "total_events": sum(counts.values()),
        "split_id": state.get("split_id"), "research_test_events": counts["test"],
        "research_test_event_ids": list(state.get("research_test_event_ids") or []), "counts": counts,
        "active_calibration_events": len(state.get("calibration_event_ids") or []),
        "active_validation_events": len(state.get("validation_event_ids") or []),
        "trained_unique_events": len(set(state.get("trained_event_ids") or [])),
        "cycle": int(state.get("cycle", 0)), "completed_runs": int(state.get("completed_runs", 0)),
        "last_train_event_ids": list(state.get("last_train_event_ids") or []),
        "next_train_event_ids": select_training_events(state, 4),
        "note": "Somente treino alterna eventos. Calibração e validação permanecem fixas; teste não é aberto pelo treinamento.",
    }


def prepare_training_graphs(count, progress_callback=None):
    folder = library_folder()
    if not folder.is_dir():
        raise FileNotFoundError("Biblioteca TrackML indisponível.")
    state = ensure_library()
    events = [e for e in scan_trackml_events(str(folder)) if e.get("complete")]
    selected = select_training_events(state, count)
    if not selected:
        raise ValueError("A biblioteca não tem eventos novos disponíveis para treino.")
    calibration_ids = list(state.get("calibration_event_ids") or [])[:2]
    validation_ids = list(state.get("validation_event_ids") or [])[:2]
    if set(selected) & set(state.get("research_test_event_ids") or []):
        raise ValueError("Evento reservado ao teste físico não pode participar do treino ou da promoção.")
    index_by_id = {str(e["event_id"]): i for i, e in enumerate(events)}
    requests = [(eid, "train") for eid in selected]
    requests += [(eid, "calibration") for eid in calibration_ids]
    requests += [(eid, "validation") for eid in validation_ids]
    graphs, used_indices = [], [index_by_id[eid] for eid in selected if eid in index_by_id]
    sectors = state.get("evaluation_sectors") or [0, 1, 2, 3]
    total, current = len(requests) * len(sectors), 0
    from ml.gnn_particle_classifier import trackml_event_to_global_edge_graph
    for eid, role in requests:
        if eid not in index_by_id:
            raise ValueError(f"Evento reservado {eid} não está na biblioteca.")
        event_index = index_by_id[eid]
        raw = read_event(str(folder), event_index, max_hits=None)
        for sector in sectors:
            graph = trackml_event_to_global_edge_graph(
                raw, event_index=event_index, max_hits=int(state.get("graph_hit_cap", 640)),
                max_particles=0, include_truth_candidate_edges=False, sector_index=int(sector),
            )
            if graph is not None:
                graph["event_split"] = role
                graph["library_split_id"] = state["split_id"]
                graphs.append(graph)
            current += 1
            if progress_callback:
                progress_callback({"type": "preparing", "event_id": eid, "partition": role, "current": current, "total": total})
    return graphs, state, selected, used_indices


def commit_training_rotation(state, selected):
    pool = sorted(eid for eid, role in (state.get("roles") or {}).items() if role == "train")
    pool_set = set(pool)
    selected = [str(eid) for eid in selected if str(eid) in pool_set]
    visited = set(state.get("cycle_trained_event_ids") or []) | set(selected)
    trained = set(state.get("trained_event_ids") or []) | set(selected)
    state["last_train_event_ids"] = selected
    state["trained_event_ids"] = sorted(trained)
    if pool and pool_set.issubset(visited):
        state["cycle"] = int(state.get("cycle", 0)) + 1
        state["cycle_trained_event_ids"] = []
        state["cursor"] = 0
    else:
        state["cycle_trained_event_ids"] = sorted(visited)
        if pool:
            state["cursor"] = (int(state.get("cursor", 0)) + len(selected)) % len(pool)
    state["completed_runs"] = int(state.get("completed_runs", 0)) + 1
    _write(state)
