from __future__ import annotations

import os
import json
import re
import shutil
import time
import zipfile
from functools import lru_cache
from flask import current_app

from services.trackml_service import build_trackml_simulation
from ml.reconstruction_metrics import reconstruction_metrics
from utils.training_lock import exclusive_training
from utils.trackml_reader import read_event, scan_trackml_events, trackml_dataset_manifest
from ml.gnn_particle_classifier import (
    GLOBAL_TASK,
    train_gnn_from_global_graphs,
    predict_global_graphs,
    trackml_event_to_global_edge_graph,
    graph_training_sample,
    object_to_edge_graph_arrays,
)


def _active_trackml_folder():
    folder = current_app.config.get("UPLOAD_FOLDER")
    if not folder or not os.path.isdir(folder):
        raise FileNotFoundError("Nenhum dataset TrackML ativo. Faça upload dos CSVs TrackML antes de treinar/classificar.")
    return folder


def _objects_from_trackml(start_event=0, n_events=1, max_tracks=240, event_read_limit=3):
    folder = _active_trackml_folder()
    data = build_trackml_simulation(
        folder,
        start_event=int(start_event),
        n_events=int(n_events),
        max_tracks=max_tracks,
        event_read_limit=event_read_limit,
    )
    return data.get("objects", []), data


@lru_cache(maxsize=32)
def _checkpoint_task_from_file(model_path, mtime_ns, file_size):
    """Load legacy checkpoints only once for each concrete file version."""
    del mtime_ns, file_size
    try:
        import torch
        try:
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(model_path, map_location="cpu")
        task = checkpoint.get("task")
        return task, task == GLOBAL_TASK
    except Exception:
        return "indisponível", False


def _model_task_info(model_path):
    """Read the lightweight sidecar before falling back to a PyTorch load.

    Importing torch and deserializing every checkpoint made `/ml/status` block
    the local server for several seconds. Training writes the task key to the
    memory sidecar, so the usual status path now stays entirely in JSON.
    """
    if not model_path or not os.path.exists(model_path):
        return None, False
    base, _ = os.path.splitext(os.path.abspath(model_path))
    for metadata_path in (f"{base}_memory.json", f"{base}_training_history.json"):
        try:
            with open(metadata_path, "r", encoding="utf-8") as fh:
                metadata = json.load(fh)
            task = metadata.get("task_key") or metadata.get("task")
            if task:
                return task, task == GLOBAL_TASK
        except (OSError, ValueError, TypeError):
            continue
    try:
        stat = os.stat(model_path)
        return _checkpoint_task_from_file(
            os.path.abspath(model_path),
            int(stat.st_mtime_ns),
            int(stat.st_size),
        )
    except OSError:
        return None, False


def _available_gnn_memory_paths(preferred_path=None):
    """Return compatible saved GNN checkpoints, newest first after preferred."""
    candidates = []
    seen = set()

    preferred_abs = os.path.abspath(preferred_path) if preferred_path else None
    session_dir = os.path.abspath(os.path.join("models", "session"))

    def add(path, allow_session=False):
        if not path:
            return
        abs_path = os.path.abspath(path)
        try:
            inside_session = os.path.commonpath([abs_path, session_dir]) == session_dir
        except ValueError:
            inside_session = False
        if inside_session and not allow_session:
            return
        if abs_path in seen or not os.path.exists(abs_path):
            return
        _, compatible = _model_task_info(abs_path)
        if compatible:
            seen.add(abs_path)
            candidates.append(abs_path)

    add(preferred_abs, allow_session=True)
    add(os.path.join(session_dir, "trackml_edge_gnn_session.pt"), allow_session=True)
    model_dir = os.path.abspath("models")
    if os.path.isdir(model_dir):
        paths = []
        for root, directories, files in os.walk(model_dir):
            directories[:] = [name for name in directories if name.lower() != "session"]
            for name in files:
                lower = name.lower()
                if lower.endswith((".pt", ".pth")):
                    paths.append(os.path.join(root, name))
        paths.sort(key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0, reverse=True)
        for path in paths:
            add(path)
    # Deploy the selected incumbent only. Averaging it with older copies would
    # invalidate the measured promotion/rollback guarantee and its threshold.
    return candidates[:1]


def _gnn_import_memory_dir():
    path = os.path.abspath(os.path.join("models", "imported_gnn_memory"))
    os.makedirs(path, exist_ok=True)
    return path


def _gnn_session_memory_dir():
    path = os.path.abspath(os.path.join("models", "session"))
    os.makedirs(path, exist_ok=True)
    return path


def _gnn_saved_memory_dir():
    path = os.path.abspath(os.path.join("models", "saved_gnn_memory"))
    os.makedirs(path, exist_ok=True)
    return path


def _safe_import_filename(name, fallback="memory.pt"):
    raw = os.path.basename(str(name or fallback).replace("\\", "/"))
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return safe or fallback


def _unique_import_path(folder, filename):
    base, ext = os.path.splitext(_safe_import_filename(filename))
    candidate = os.path.join(folder, base + ext)
    counter = 2
    while os.path.exists(candidate):
        candidate = os.path.join(folder, f"{base}_{counter}{ext}")
        counter += 1
    return candidate


def _save_uploaded_memory_file(storage, dest_dir, index):
    filename = _safe_import_filename(getattr(storage, "filename", "") or f"memory_{index}.pt")
    dest = _unique_import_path(dest_dir, filename)
    storage.save(dest)
    return dest


def _extract_memory_zip(zip_path, dest_dir):
    saved = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            suffix = os.path.splitext(info.filename)[1].lower()
            if suffix not in {".pt", ".pth", ".json"}:
                continue
            filename = _safe_import_filename(info.filename)
            dest = _unique_import_path(dest_dir, filename)
            with zf.open(info, "r") as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            saved.append(dest)
    return saved


@exclusive_training
def import_gnn_memory_bundle(file_storages):
    """Import a memory package: multiple compatible checkpoints plus optional JSON metadata."""
    storages = [file for file in (file_storages or []) if file and getattr(file, "filename", "")]
    if not storages:
        raise ValueError("Selecione um pacote de memórias: vários .pt/.pth, JSONs de metadados ou um .zip com esses arquivos.")

    dest_dir = _gnn_import_memory_dir()
    saved_files = []
    imported_checkpoints = []
    imported_metadata = []
    rejected = []
    upload_stamp = int(time.time())

    for index, storage in enumerate(storages, start=1):
        original_name = getattr(storage, "filename", "") or f"memory_{index}"
        suffix = os.path.splitext(original_name)[1].lower()
        if suffix not in {".pt", ".pth", ".json", ".zip"}:
            rejected.append({"filename": original_name, "reason": "tipo não suportado"})
            continue

        saved = _save_uploaded_memory_file(storage, dest_dir, index)
        if suffix == ".zip":
            try:
                extracted = _extract_memory_zip(saved, dest_dir)
                saved_files.extend(extracted)
                os.remove(saved)
            except Exception as exc:
                rejected.append({"filename": original_name, "reason": f"zip inválido: {exc}"})
            continue
        saved_files.append(saved)

    for path in saved_files:
        suffix = os.path.splitext(path)[1].lower()
        if suffix == ".json":
            imported_metadata.append(path)
            continue
        task, compatible = _model_task_info(path)
        if compatible:
            imported_checkpoints.append(path)
        else:
            rejected.append({"filename": os.path.basename(path), "reason": f"checkpoint incompatível ({task or 'sem task'})"})

    compatible_paths = _available_gnn_memory_paths(imported_checkpoints[0] if imported_checkpoints else None)
    if imported_checkpoints:
        current_app.config["GNN_MODEL_PATH"] = imported_checkpoints[0]
        current_app.config["GNN_IMPORTED_MEMORY_BUNDLE"] = {
            "imported_at": upload_stamp,
            "checkpoints": imported_checkpoints,
            "metadata": imported_metadata,
        }

    return {
        "status": "ok",
        "message": "Pacote importado. A reconstrução usa a memória compatível selecionada.",
        "imported_checkpoints": imported_checkpoints,
        "imported_metadata": imported_metadata,
        "rejected": rejected,
        "usable_memory_paths": compatible_paths,
        "usable_memory_count": len(compatible_paths),
        "import_dir": dest_dir,
    }


def _dataset_key(folder):
    try:
        return str(trackml_dataset_manifest(folder).get("dataset_key") or "trackml-local")
    except Exception:
        return "trackml-local"


def _graph_coverage_summary(graphs):
    rows = [graph for graph in (graphs or []) if isinstance(graph, dict)]
    event_rows = {}
    selected_particle_keys = set()
    selected_hit_keys = set()
    selected_truth_links, candidate_truth_links, full_truth_links = set(), set(), set()
    for row in rows:
        event_key = str(row.get("event_id", row.get("event_index", "0")))
        event_rows.setdefault(event_key, row)
        for track in row.get("truth_tracks") or []:
            particle_id = str((track or {}).get("particle_id", ""))
            if particle_id and particle_id != "0":
                selected_particle_keys.add((event_key, particle_id))
        for hit_id in row.get("hit_ids") or []:
            selected_hit_keys.add((event_key, int(hit_id)))
        local_hits = set(row.get("hit_ids") or [])
        for track in row.get("truth_tracks") or []:
            ids = track.get("truth_hit_ids") or []
            for a, b in zip(ids, ids[1:]):
                key = (event_key, *sorted((int(a), int(b))))
                full_truth_links.add(key)
                if a in local_hits and b in local_hits:
                    selected_truth_links.add(key)
        edges, labels, ids = row.get("candidate_edge_index"), row.get("edge_y"), row.get("hit_ids") or []
        if edges is not None and labels is not None:
            for i in labels.nonzero()[0]:
                a, b = edges[:, i]
                candidate_truth_links.add((event_key, *sorted((int(ids[a]), int(ids[b])))))
    true_pairs, candidate_true_pairs, full_truth_pairs = len(selected_truth_links), len(candidate_truth_links), len(full_truth_links)
    eligible_particles = int(sum(int(row.get("eligible_particle_count", 0) or 0) for row in event_rows.values()))
    return {
        "events": int(len(event_rows)),
        "sectors": int(len(rows)),
        "raw_event_hits": int(sum(int(row.get("raw_event_hit_count", row.get("raw_hit_count", 0)) or 0) for row in event_rows.values())),
        "read_hits": int(sum(int(row.get("raw_hit_count", 0) or 0) for row in event_rows.values())),
        "graph_hits": int(sum(int(row.get("selected_hit_count", 0) or 0) for row in rows)),
        "unique_graph_hits": int(len(selected_hit_keys)),
        "hit_coverage": len(selected_hit_keys) / max(sum(int(row.get("raw_hit_count", 0)) for row in event_rows.values()), 1),
        "eligible_particles": eligible_particles,
        "selected_particles": int(len(selected_particle_keys)),
        "omitted_particles": max(0, eligible_particles - int(len(selected_particle_keys))),
        "source_events_truncated": int(sum(1 for row in event_rows.values() if row.get("source_read_truncated"))),
        "true_pairs": true_pairs,
        "full_truth_pairs_in_selected_particles": full_truth_pairs,
        "truth_pair_selection_coverage": float(true_pairs / max(full_truth_pairs, 1)),
        "candidate_true_pairs": candidate_true_pairs,
        "candidate_recall": float(candidate_true_pairs / max(true_pairs, 1)),
        "candidate_recall_scope": "pares truth únicos que coexistem em pelo menos um setor; não inclui ligações entre setores",
        "selection_policy": "setores eta-phi sem truth na seleção; núcleo preservado e margem limitada por custo computacional",
    }


def _read_json_file(path):
    try:
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
    except Exception:
        return None
    return None


def _write_json_file(path, data):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        return True
    except Exception:
        return False


def _metadata_paths_for_checkpoint(checkpoint_path):
    if not checkpoint_path:
        return []
    base, _ = os.path.splitext(os.path.abspath(checkpoint_path))
    return [f"{base}_memory.json", f"{base}_training_history.json"]


def _persist_training_dataset_memory(result):
    dataset_key = result.get("dataset_key") or "trackml-local"
    selected_batches = [int(v) for v in (result.get("selected_batches") or [])]
    prior_count, prior_seen, _ = _dataset_training_status(None, dataset_key)
    new_count = int(result.get("dataset_train_count") or (int(prior_count) + 1))
    updated_count = 0
    for key in ("memory_path", "history_path"):
        path = result.get(key)
        if not path:
            continue
        data = _read_json_file(path) or {}
        data["dataset_key"] = dataset_key
        data["dataset_train_count"] = new_count
        data["last_selected_batches"] = selected_batches
        data["last_training_summary"] = {
            "best_val_accuracy": result.get("best_val_accuracy"),
            "best_epoch": result.get("best_epoch"),
            "num_graphs": result.get("num_graphs"),
            "num_edges_trainable": result.get("num_edges_trainable"),
        }
        if _write_json_file(path, data):
            updated_count = max(updated_count, int(data.get("dataset_train_count", 1) or 1))
    result["dataset_train_count"] = updated_count or new_count
    result["dataset_memory_seen"] = bool(prior_seen)
    return result


@exclusive_training
def save_last_training_memory():
    """Copy the session checkpoint into durable memory after user approval."""
    result = current_app.config.get("GNN_LAST_TRAINING")
    if not isinstance(result, dict):
        status = ml_status()
        result = status.get("last_training")
        if isinstance(result, dict):
            result = dict(result, model_path=status["model_path"])
    if not isinstance(result, dict) or not result.get("model_path"):
        raise ValueError("Nenhum treinamento está disponível para copiar como memória.")
    if result.get("memory_saved") and result.get("saved_model_path") and os.path.exists(result.get("saved_model_path")):
        saved = dict(result)
    else:
        source_model = os.path.abspath(result["model_path"])
        if not os.path.exists(source_model):
            raise FileNotFoundError("O checkpoint temporário desta sessão não está mais disponível.")
        dataset_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", str(result.get("dataset_key") or "trackml"))[:20]
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        destination_model = _unique_import_path(_gnn_saved_memory_dir(), f"gnn_{dataset_slug}_{stamp}.pt")
        shutil.copy2(source_model, destination_model)
        source_base, _ = os.path.splitext(source_model)
        destination_base, _ = os.path.splitext(destination_model)
        copied_sidecars = {}
        for suffix, key in (("_memory.json", "memory_path"), ("_training_history.json", "history_path")):
            source_sidecar = source_base + suffix
            destination_sidecar = destination_base + suffix
            if os.path.exists(source_sidecar):
                shutil.copy2(source_sidecar, destination_sidecar)
                copied_sidecars[key] = destination_sidecar
        saved = dict(result)
        saved.update(copied_sidecars)
        saved["model_path"] = destination_model
        saved["saved_model_path"] = destination_model
        saved["memory_saved"] = True
        saved = _persist_training_dataset_memory(saved)
        current_app.config["GNN_MODEL_PATH"] = destination_model
    current_app.config["GNN_LAST_TRAINING"] = saved
    return {
        "status": "ok",
        "dataset_key": saved.get("dataset_key"),
        "trackml_label": saved.get("trackml_label"),
        "dataset_train_count": int(saved.get("dataset_train_count", 1) or 1),
        "dataset_memory_seen": bool(saved.get("dataset_memory_seen")),
        "model_path": saved.get("model_path"),
        "memory_path": saved.get("memory_path"),
        "history_path": saved.get("history_path"),
    }


def _dataset_training_status(model_path, dataset_key):
    if not dataset_key:
        return 0, False, []
    count = 0
    seen = False
    sources = []
    for checkpoint in _available_gnn_memory_paths(model_path):
        for meta_path in _metadata_paths_for_checkpoint(checkpoint):
            data = _read_json_file(meta_path)
            if not isinstance(data, dict) or data.get("dataset_key") != dataset_key:
                continue
            seen = True
            sources.append(meta_path)
            count = max(count, int(data.get("dataset_train_count", 1) or 1))
    last = current_app.config.get("GNN_LAST_TRAINING") or {}
    if isinstance(last, dict) and last.get("dataset_key") == dataset_key:
        seen = True
        count = max(count, int(last.get("dataset_train_count", 1) or 1))
    return count, seen, sources



def _visual_lot_options(max_tracks=90, tracks_per_batch=3):
    """Describe output groups without using TrackML truth before inference."""
    tracks_per_batch = max(1, int(tracks_per_batch))
    lot_count = max(1, int((max(1, int(max_tracks)) + tracks_per_batch - 1) // tracks_per_batch))
    return [
        {
            "batch": batch,
            "track_count": tracks_per_batch,
            "hit_count": None,
            "recommended": batch <= min(10, lot_count),
            "reason": "grupo visual de saída; não altera o grafo nem usa truth",
        }
        for batch in range(1, lot_count + 1)
    ]


def _prepare_training_session_checkpoint(preferred_path=None):
    """Seed a writable session checkpoint from the selected durable memory."""
    session_model = os.path.join(_gnn_session_memory_dir(), "trackml_edge_gnn_session.pt")
    preferred_abs = os.path.abspath(preferred_path) if preferred_path else None
    _, session_compatible = _model_task_info(session_model)
    if session_compatible and (not preferred_abs or preferred_abs == os.path.abspath(session_model)
                               or not os.path.exists(preferred_abs)
                               or os.path.getmtime(session_model) >= os.path.getmtime(preferred_abs)):
        return session_model
    source = None
    if preferred_abs and preferred_abs != os.path.abspath(session_model):
        _, compatible = _model_task_info(preferred_abs)
        if compatible:
            source = preferred_abs
    if source is None:
        # A sessão v12 persiste entre reinícios; uma cópia nomeada é opcional.
        last_training = current_app.config.get("GNN_LAST_TRAINING") or {}
        last_model = os.path.abspath(last_training.get("model_path")) if last_training.get("model_path") else None
        _, session_compatible = _model_task_info(session_model)
        if session_compatible and last_model == os.path.abspath(session_model):
            return session_model
        durable = _available_gnn_memory_paths(None)
        source = durable[0] if durable else None
        if source is None and os.path.exists(session_model):
            # Preserve incompatible historical weights instead of deleting them.
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            session_base, _ = os.path.splitext(session_model)
            for previous in (session_model, session_base + "_memory.json", session_base + "_training_history.json"):
                if os.path.exists(previous):
                    shutil.copy2(previous, previous + ".pre_v12_" + stamp + ".bak")
    if source and os.path.abspath(source) != os.path.abspath(session_model):
        shutil.copy2(source, session_model)
        source_base, _ = os.path.splitext(source)
        session_base, _ = os.path.splitext(session_model)
        for suffix in ("_memory.json", "_training_history.json"):
            source_sidecar = source_base + suffix
            if os.path.exists(source_sidecar):
                shutil.copy2(source_sidecar, session_base + suffix)
    return session_model


@exclusive_training
def train_active_root_gnn(epochs=16, max_events=4, selected_batches=None, progress_callback=None, source="auto"):
    # Mantive o nome da função para compatibilidade com os controllers antigos.
    from services.training_library import (library_folder, prepare_training_graphs,
                                           commit_training_rotation, library_status)
    if source not in {"auto", "library", "upload"}:
        raise ValueError("Fonte de treino inválida.")
    use_library = source == "library" or (source == "auto" and library_folder().is_dir())
    folder = str(library_folder()) if use_library else _active_trackml_folder()
    events_to_read = max(1, int(max_events))
    events = scan_trackml_events(folder)
    if not events:
        raise FileNotFoundError("Nenhum evento TrackML encontrado para montar o grafo global.")
    graphs = []
    used_event_indices = list(range(min(events_to_read, len(events))))
    sector_budget = 12
    sectors_per_event = max(1, min(8, sector_budget // max(len(used_event_indices), 1)))
    graph_hit_cap = 560 if events_to_read <= 3 else 420
    library_state, library_selected = None, []
    if use_library:
        graphs, library_state, library_selected, used_event_indices = prepare_training_graphs(events_to_read, progress_callback)
        sectors_per_event = len(library_state["evaluation_sectors"])
    for event_index in ([] if use_library else used_event_indices):
        raw_event = read_event(folder, event_index, max_hits=None)
        for sector_index in range(sectors_per_event):
            graph = trackml_event_to_global_edge_graph(
                raw_event,
                event_index=event_index,
                max_hits=graph_hit_cap,
                max_particles=0,
                include_truth_candidate_edges=False,
                sector_index=sector_index,
            )
            if graph is not None:
                graphs.append(graph)
    if not graphs:
        raise ValueError("Não foi possível construir grafos globais com hits crus suficientes para treino.")
    preferred_model = current_app.config.get("GNN_MODEL_PATH") or os.path.abspath("models/trackml_edge_gnn.pt")
    model_path = _prepare_training_session_checkpoint(preferred_model)
    if use_library:
        # Keep an immutable rollback/baseline for the migration to event holdouts.
        backup = os.path.join(_gnn_session_memory_dir(), "before_event_holdout.pt.bak")
        if os.path.exists(model_path) and not os.path.exists(backup):
            shutil.copy2(model_path, backup)
    manifest = trackml_dataset_manifest(folder, used_event_indices)
    dataset_key = manifest.get("dataset_key") or _dataset_key(folder)
    previous_count, _, _ = _dataset_training_status(model_path, dataset_key)
    result = train_gnn_from_global_graphs(graphs, epochs=int(epochs), max_graphs=len(graphs), save_path=model_path, progress_callback=progress_callback)
    if use_library:
        commit_training_rotation(library_state, library_selected)
        result["training_library"] = library_status()
        result["training_event_ids"] = library_selected
        result["training_source"] = "library"
    else:
        result["training_source"] = "upload"
    current_app.config["GNN_MODEL_PATH"] = result["model_path"]
    result["dataset_type"] = "TrackML"
    result["dataset_train_count"] = previous_count + 1
    result["trackml_total_events"] = len(events)
    result["dataset_key"] = manifest.get("dataset_key") or _dataset_key(folder)
    result["trackml_manifest"] = manifest
    result["trackml_label"] = manifest.get("label")
    result["trackml_event_ids"] = manifest.get("event_ids") or []
    result["graph_coverage"] = _graph_coverage_summary(graphs)
    result["selected_batches"] = []
    result["ignored_selected_batches"] = [int(v) for v in (selected_batches or [])]
    result["training_scope"] = "truth_independent_geometric_sectors"
    result["sectors_per_event"] = int(sectors_per_event)
    result["classes_note"] = "Os hits são selecionados por janelas eta-phi estratificadas simetricamente em eta, sem consultar truth. A truth é usada somente depois, como rótulo supervisionado de aresta e métrica de validação."
    provenance = {
        "dataset_type": "TrackML",
        "dataset_key": result["dataset_key"],
        "trackml_label": result["trackml_label"],
        "trackml_manifest": result["trackml_manifest"],
        "graph_coverage": result["graph_coverage"],
        "epochs_requested": result.get("epochs_requested"),
        "epochs_run": result.get("epochs_run"),
        "epochs_processed_total": result.get("epochs_processed_total"),
        "epochs_trained_total": result.get("epochs_trained_total"),
        "validation_scope": result.get("validation_scope"),
        "candidate_recall": (result.get("graph_coverage") or {}).get("candidate_recall"),
        "training_library": result.get("training_library"),
        "training_event_ids": result.get("training_event_ids"),
        "training_source": result.get("training_source"),
    }
    for metadata_path in (result.get("history_path"), result.get("memory_path")):
        if not metadata_path:
            continue
        metadata = _read_json_file(metadata_path) or {}
        metadata.update(provenance)
        _write_json_file(metadata_path, metadata)
    result = _persist_training_dataset_memory(result)
    current_app.config["GNN_LAST_TRAINING"] = result
    return result


def _classification_batch_number(obj, pred, idx):
    """Return the UI batch number: groups of three reconstructed tracks.

    The GNN internals may expose source_batch values from graph components; those are
    not the user-facing lots. The UI and reconstruction filters use visual lots:
    1 = tracks 1-3, 2 = tracks 4-6, and so on.
    """
    reco = (obj or {}).get("reco") or {}
    candidates = [
        (pred or {}).get("visual_batch"),
        reco.get("visual_batch"),
        (obj or {}).get("visual_batch"),
    ]
    for raw in candidates:
        try:
            batch = int(raw)
            if batch > 0:
                return batch
        except Exception:
            pass
    return int(idx // 3 + 1)


def _annotate_visual_batches(objects, predictions):
    for idx, obj in enumerate(objects or []):
        batch = int(idx // 3 + 1)
        slot = int(idx % 3 + 1)
        pred = (predictions or [])[idx] if idx < len(predictions or []) else None
        if isinstance(pred, dict):
            pred["visual_batch"] = batch
            pred["source_batch"] = batch
            pred["track_in_batch"] = slot
        if isinstance(obj, dict):
            obj["visual_batch"] = batch
            obj["source_batch"] = batch
            reco = obj.get("reco") if isinstance(obj.get("reco"), dict) else {}
            obj["reco"] = reco
            reco["visual_batch"] = batch
            reco["source_batch"] = batch
            reco["track_in_batch"] = slot
            ml_pred = obj.get("ml_prediction")
            if isinstance(ml_pred, dict):
                ml_pred["visual_batch"] = batch
                ml_pred["source_batch"] = batch
                ml_pred["track_in_batch"] = slot


def _filter_classification_by_batches(objects, predictions, selected_batches):
    batches = []
    for value in selected_batches or []:
        try:
            batch = int(value)
            if batch > 0 and batch not in batches:
                batches.append(batch)
        except Exception:
            pass
    if not batches:
        return objects, predictions, []
    allowed = set(batches)
    kept_objects, kept_predictions = [], []
    for idx, obj in enumerate(objects or []):
        pred = (predictions or [])[idx] if idx < len(predictions or []) else (obj or {}).get("ml_prediction") or {}
        if _classification_batch_number(obj, pred, idx) in allowed:
            kept_objects.append(obj)
            kept_predictions.append(pred)
    return kept_objects, kept_predictions, batches


def classify_active_root_event(start_event=0, n_events=1, use_hybrid=True, beam_width=3, selected_batches=None, reconstruction_mode="fast", max_tracks=None):
    # O refinamento MLP + beam search é permanente. Manter a proteção também
    # no serviço impede clientes antigos de desativarem a etapa por engano.
    use_hybrid = True
    beam_width = max(3, int(beam_width or 3))
    folder = _active_trackml_folder()
    model_path = current_app.config.get("GNN_MODEL_PATH") or os.path.abspath("models/trackml_edge_gnn.pt")
    memory_paths = _available_gnn_memory_paths(model_path)
    bootstrap_training = None
    if not memory_paths:
        bootstrap_training = train_active_root_gnn(epochs=12, max_events=1)
        model_path = bootstrap_training.get("model_path", model_path)
        memory_paths = _available_gnn_memory_paths(model_path)
    if memory_paths:
        model_path = memory_paths[0]
    events = scan_trackml_events(folder)
    if not events:
        raise FileNotFoundError("Nenhum evento TrackML encontrado para classificar.")
    start = max(0, min(int(start_event), len(events) - 1))
    n_read = max(1, min(int(n_events), len(events) - start, 2))
    selected_batches_clean = []
    for value in selected_batches or []:
        try:
            batch = int(value)
            if batch > 0 and batch not in selected_batches_clean:
                selected_batches_clean.append(batch)
        except Exception:
            pass
    mode = "full" if str(reconstruction_mode or "").lower() in {"full", "completo", "complete"} else "fast"
    if max_tracks is None:
        if selected_batches_clean:
            max_tracks = max(34, min(120, max(selected_batches_clean) * 3 + 6))
        else:
            max_tracks = 240 if mode == "full" else 80
    max_tracks = int(max(1, min(int(max_tracks), 1000)))

    # O modo rápido processa menos setores eta-phi; o completo amplia a cobertura
    # do evento. Ambos usam a mesma seleção geométrica independente de truth.
    if mode == "full":
        graph_hit_cap, sector_count = 640, 28 * 14
    else:
        graph_hit_cap, sector_count = 640, 16

    graphs, event_truth = [], {}
    used_event_indices = list(range(start, start + n_read))
    for event_index in used_event_indices:
        raw_event = read_event(folder, event_index, max_hits=None)
        event_truth[str(events[event_index]["event_id"])] = raw_event["truth"][["hit_id", "particle_id", "weight"]]
        for sector_index in range(sector_count):
            graph = trackml_event_to_global_edge_graph(
                raw_event,
                event_index=event_index,
                max_hits=graph_hit_cap,
                max_particles=0,
                include_truth_candidate_edges=False,
                sector_index=sector_index,
            )
            if graph is not None:
                graphs.append(graph)
                if sector_index + 1 >= graph.get("available_nonempty_sectors", sector_count):
                    break
    if not graphs:
        raise ValueError("Não foi possível construir o grafo global do evento atual.")
    predicted = predict_global_graphs(
        graphs,
        model_path=memory_paths or model_path,
        max_tracks=None,
        preview_limit=max_tracks,
        event_truth=event_truth,
        use_hybrid=bool(use_hybrid),
        beam_width=int(max(1, beam_width or 1)),
    )
    objects = predicted.get("objects", [])
    predictions = predicted.get("predictions", [])
    _annotate_visual_batches(objects, predictions)
    objects, predictions, selected_batches_clean = _filter_classification_by_batches(objects, predictions, selected_batches_clean)
    manifest = trackml_dataset_manifest(folder, used_event_indices)
    dataset_key = manifest.get("dataset_key") or _dataset_key(folder)
    dataset_train_count, dataset_memory_seen, dataset_memory_sources = _dataset_training_status(model_path, dataset_key)
    evaluation_on_seen_dataset = bool(dataset_memory_seen or bootstrap_training)
    seen_ids = set()
    for metadata_path in _metadata_paths_for_checkpoint(model_path):
        metadata = _read_json_file(metadata_path) or {}
        seen_ids.update(str(e) for e in metadata.get("seen_training_event_ids", []))
    evaluation_on_seen_dataset = evaluation_on_seen_dataset or bool(seen_ids & set(manifest.get("event_ids", [])))
    return {
        "status": "ok",
        "task_key": GLOBAL_TASK,
        "model_task": GLOBAL_TASK,
        "dataset_type": "TrackML",
        "dataset_key": dataset_key,
        "trackml_manifest": manifest,
        "trackml_label": manifest.get("label"),
        "trackml_event_ids": manifest.get("event_ids") or [],
        "mode": "truth_independent_geometric_sectors",
        "reconstruction_mode": mode,
        "gnn_internal_reconstruction_mode": predicted.get("reconstruction_mode"),
        "selected_batches": selected_batches_clean,
        "hybrid_enabled": bool(predicted.get("hybrid_enabled")),
        "beam_width": int(predicted.get("beam_width", beam_width or 1)),
        "max_tracks": int(max_tracks),
        "track_limit_scope": "visualization_only",
        "reconstructed_track_count": predicted.get("reconstructed_track_count", len(predictions)),
        "displayed_track_count": len(predictions),
        "graph_limits": {
            "raw_hits": None,
            "graph_hits": int(graph_hit_cap),
            "particles": None,
            "sectors_per_event": int(sector_count),
        },
        "graph_coverage": _graph_coverage_summary(graphs),
        "start_event": int(start),
        "n_events": int(n_read),
        "total_events": int(len(events)),
        "objects": objects,
        "predictions": predictions,
        "training_samples": predicted.get("samples", []),
        "edge_metrics": predicted.get("edge_metrics"),
        "edge_metrics_scope": predicted.get("edge_metrics_scope"),
        "decision_threshold": predicted.get("decision_threshold"),
        "reconstruction_metrics": predicted.get("reconstruction_metrics"),
        "trackml_metrics": predicted.get("trackml_metrics"),
        "decoder_policy": predicted.get("decoder_policy"),
        "trajectory_selection": predicted.get("trajectory_selection"),
        "confidence_grades": predicted.get("confidence_grades", []),
        "bootstrap_training": bootstrap_training,
        "model_path": model_path,
        "memory_paths_used": memory_paths,
        "dataset_train_count": int(dataset_train_count),
        "dataset_memory_seen": bool(dataset_memory_seen),
        "dataset_memory_sources": dataset_memory_sources,
        "evaluation_on_seen_dataset": evaluation_on_seen_dataset,
        "evaluation_note": (
            "Este dataset participou do treino atual ou de uma memória carregada; as métricas TrackML são de reavaliação, não de teste independente."
            if evaluation_on_seen_dataset
            else "O dataset não consta nas memórias registradas; as métricas TrackML funcionam como avaliação fora da memória conhecida."
        ),
    }


def preview_active_root_graphs(start_event=0, n_events=1, max_tracks=36):
    """Return a compact, inspectable view of the TrackML data used by the GNN."""
    folder = _active_trackml_folder()
    events = scan_trackml_events(folder)
    global_graphs = []
    if events:
        start = max(0, min(int(start_event), len(events) - 1))
        n_read = max(1, min(int(n_events), len(events) - start, 3))
        for event_index in range(start, start + n_read):
            raw_event = read_event(folder, event_index, max_hits=None)
            for sector_index in range(2):
                graph = trackml_event_to_global_edge_graph(
                    raw_event,
                    event_index=event_index,
                    max_hits=max(360, min(620, int(max_tracks) * 18)),
                    max_particles=0,
                    include_truth_candidate_edges=False,
                    sector_index=sector_index,
                )
                if graph is not None:
                    global_graphs.append(graph)
    objects, data = _objects_from_trackml(
        start_event=int(start_event),
        n_events=max(1, int(n_events)),
        max_tracks=max(1, int(max_tracks)),
    )
    tracks = []
    total_edges = 0
    total_true_edges = 0
    total_false_edges = 0
    total_hits = 0

    for idx, obj in enumerate(objects):
        reco = obj.get("reco") or {}
        trajectory = obj.get("trajectory") or []
        graph = object_to_edge_graph_arrays(obj)
        hits = [
            {
                "index": int(i),
                "x_cm": float(point[0]),
                "y_cm": float(point[1]),
                "z_cm": float(point[2]),
            }
            for i, point in enumerate(trajectory[:28])
        ]
        edge_preview = []
        true_edges = false_edges = 0
        if graph is not None:
            edges = graph["candidate_edge_index"].T.astype(int).tolist()
            labels = graph["edge_y"].astype(int).tolist()
            true_edges = int(sum(1 for label in labels if label == 1))
            false_edges = int(len(labels) - true_edges)
            total_edges += int(len(labels))
            total_true_edges += true_edges
            total_false_edges += false_edges
            for edge_idx, (src, dst) in enumerate(edges[:80]):
                label = int(labels[edge_idx]) if edge_idx < len(labels) else 0
                edge_preview.append({
                    "src": int(src),
                    "dst": int(dst),
                    "label": "verdadeira" if label == 1 else "candidata_falsa",
                })

        total_hits += len(trajectory)
        tracks.append({
            "index": int(idx),
            "particle_id": str(reco.get("particle_id", idx)),
            "type": obj.get("type", "track"),
            "track_class": reco.get("track_class", obj.get("type", "track")),
            "hit_count": int(len(trajectory)),
            "shown_hits": int(len(hits)),
            "pt_gev": float((reco.get("pt_gev") or {}).get("nominal", 0.0)) if isinstance(reco.get("pt_gev"), dict) else float(reco.get("pt_gev") or 0.0),
            "eta": float(reco.get("eta", 0.0)),
            "phi": float(reco.get("phi", 0.0)),
            "charge": int(reco.get("charge", 0) or 0),
            "nodes": int(len(trajectory)) if graph is not None else 0,
            "candidate_edges": int(true_edges + false_edges),
            "true_edges": true_edges,
            "false_edges": false_edges,
            "hits": hits,
            "edge_preview": edge_preview,
        })

    batches = []
    if global_graphs:
        for graph in global_graphs:
            batches.append({
                "batch": int(len(batches) + 1),
                "start_track": 1,
                "end_track": int(graph.get("selected_particle_count", 0)),
                "track_count": int(graph.get("selected_particle_count", 0)),
                "hit_count": int(graph.get("selected_hit_count", 0)),
                "candidate_edges": int(len(graph.get("edge_y", []))),
                "true_edges": int(graph.get("edge_y", []).sum()) if hasattr(graph.get("edge_y", []), "sum") else 0,
                "mode": "truth_independent_eta_phi_sector",
                "event_index": int(graph.get("event_index", 0)),
                "sector_rank": int(graph.get("sector_rank", 0)),
                "candidate_recall": float(graph.get("candidate_recall", 0.0)),
            })
    batch_size = 10
    for start in range(0, len(tracks), batch_size):
        chunk = tracks[start:start + batch_size]
        batches.append({
            "batch": int(len(batches) + 1),
            "start_track": int(start + 1),
            "end_track": int(start + len(chunk)),
            "track_count": int(len(chunk)),
            "hit_count": int(sum(t["hit_count"] for t in chunk)),
            "candidate_edges": int(sum(t["candidate_edges"] for t in chunk)),
            "true_edges": int(sum(t["true_edges"] for t in chunk)),
        })

    summaries = data.get("event_summaries") or []
    preview_indices = list(range(int(start_event), min(int(start_event) + int(data.get("n_events", 1) or 1), len(events)))) if events else []
    manifest = trackml_dataset_manifest(folder, preview_indices)
    return {
        "status": "ok",
        "dataset_type": "TrackML",
        "dataset_key": manifest.get("dataset_key") or _dataset_key(folder),
        "trackml_manifest": manifest,
        "trackml_label": manifest.get("label"),
        "trackml_event_ids": manifest.get("event_ids") or [],
        "start_event": int(start_event),
        "n_events": data.get("n_events", 1),
        "total_events": data.get("total_events", 1),
        "event_summaries": summaries,
        "summary": {
            "tracks": int(len(tracks)),
            "hits_in_tracks": int(total_hits),
            "candidate_edges": int(total_edges),
            "true_edges": int(total_true_edges),
            "false_edges": int(total_false_edges),
            "raw_hits": int(sum(int(s.get("n_hits", 0)) for s in summaries)),
            "raw_particles": int(sum(int(s.get("n_particles", 0)) for s in summaries)),
            "global_graphs": int(len(global_graphs)),
            "global_graph_hits": int(sum(int(g.get("selected_hit_count", 0)) for g in global_graphs)),
            "global_graph_edges": int(sum(len(g.get("edge_y", [])) for g in global_graphs)),
        },
        "tracks": tracks,
        "global_graph_sample": graph_training_sample(global_graphs[0]) if global_graphs else None,
        "training_lot_options": _visual_lot_options(max_tracks=max_tracks),
        "training_batches": batches,
        "process_note": "Os hits entram por janelas eta-phi estratificadas simetricamente em eta e escolhidas sem consultar truth. A truth só fornece rótulos supervisionados e métricas posteriores.",
    }


def ml_status():
    from services.training_library import library_status
    try:
        training_library = library_status()
    except (OSError, ValueError) as exc:
        training_library = {"available": False, "error": str(exc)}
    configured_model_path = current_app.config.get("GNN_MODEL_PATH") or os.path.abspath("models/trackml_edge_gnn.pt")
    configured_model_task, configured_model_compatible = _model_task_info(configured_model_path)
    memory_paths = _available_gnn_memory_paths(configured_model_path)
    # A inferência usa o primeiro checkpoint compatível da lista. O status deve
    # descrever esse modelo efetivo, e não um caminho legado ainda configurado.
    model_path = memory_paths[0] if memory_paths else configured_model_path
    model_task, model_compatible = _model_task_info(model_path)
    dataset_key = None
    manifest = None
    try:
        folder = _active_trackml_folder()
        manifest = trackml_dataset_manifest(folder)
        dataset_key = manifest.get("dataset_key") or _dataset_key(folder)
    except Exception:
        dataset_key = None
    dataset_train_count, dataset_memory_seen, dataset_memory_sources = _dataset_training_status(model_path, dataset_key)
    return {
        "status": "ok",
        "training_library": training_library,
        "dataset_type": "TrackML",
        "dataset_key": dataset_key,
        "trackml_manifest": manifest,
        "trackml_label": (manifest or {}).get("label") if isinstance(manifest, dict) else None,
        "dataset_train_count": dataset_train_count,
        "dataset_memory_seen": bool(dataset_memory_seen),
        "dataset_memory_sources": dataset_memory_sources,
        "model_exists": os.path.exists(model_path),
        "model_compatible": bool(model_compatible),
        "model_task": model_task,
        "required_task": GLOBAL_TASK,
        "model_path": model_path,
        "configured_model_path": configured_model_path,
        "configured_model_task": configured_model_task,
        "configured_model_compatible": bool(configured_model_compatible),
        "memory_paths": memory_paths,
        "memory_count": len(memory_paths),
        "last_training": current_app.config.get("GNN_LAST_TRAINING") or (
            _read_json_file(os.path.splitext(model_path)[0] + "_training_history.json") if model_compatible else None
        ),
    }


@exclusive_training
def reset_gnn_memory():
    model_path = current_app.config.get("GNN_MODEL_PATH") or os.path.abspath("models/trackml_edge_gnn.pt")
    base, _ = os.path.splitext(model_path)
    candidates = [
        model_path,
        f"{base}_memory.json",
        f"{base}_training_history.json",
    ]
    for path in _available_gnn_memory_paths(model_path):
        pbase, _ = os.path.splitext(path)
        candidates.extend([path, f"{pbase}_memory.json", f"{pbase}_training_history.json"])
    for memory_dir in (_gnn_session_memory_dir(), _gnn_saved_memory_dir(), _gnn_import_memory_dir()):
        for root, _, files in os.walk(memory_dir):
            for name in files:
                if os.path.splitext(name)[1].lower() in {".pt", ".pth", ".json"}:
                    candidates.append(os.path.join(root, name))
    removed = []
    for path in sorted(set(candidates)):
        try:
            if path and os.path.exists(path):
                os.remove(path)
                removed.append(path)
        except OSError:
            pass
    current_app.config.pop("GNN_MODEL_PATH", None)
    current_app.config.pop("GNN_LAST_TRAINING", None)
    return {
        "status": "ok",
        "removed": removed,
        "message": "Memória/checkpoint da GNN removidos. O próximo treino ou reconstrução começará de um checkpoint novo.",
    }


