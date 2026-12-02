from __future__ import annotations

import os
from flask import current_app

from services.trackml_service import build_trackml_simulation
from utils.trackml_reader import read_event, scan_trackml_events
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


def _model_task_info(model_path):
    if not os.path.exists(model_path):
        return None, False
    try:
        import torch
        checkpoint = torch.load(model_path, map_location="cpu")
        task = checkpoint.get("task")
        return task, task == GLOBAL_TASK
    except Exception:
        return "indisponível", False


def train_active_root_gnn(epochs=16, max_events=1, progress_callback=None):
    # Mantive o nome da função para compatibilidade com os controllers antigos.
    folder = _active_trackml_folder()
    events_to_read = max(1, int(max_events))
    events = scan_trackml_events(folder)
    if not events:
        raise FileNotFoundError("Nenhum evento TrackML encontrado para montar o grafo global.")
    graphs = []
    for event_index in range(min(events_to_read, len(events))):
        raw_event = read_event(folder, event_index)
        graph = trackml_event_to_global_edge_graph(
            raw_event,
            event_index=event_index,
            max_hits=560 if events_to_read <= 3 else 420,
            max_particles=30 if events_to_read <= 3 else 22,
        )
        if graph is not None:
            graphs.append(graph)
    if not graphs:
        raise ValueError("Não foi possível construir grafos globais com hits crus suficientes para treino.")
    model_path = current_app.config.get("GNN_MODEL_PATH") or os.path.abspath("models/trackml_edge_gnn.pt")
    result = train_gnn_from_global_graphs(graphs, epochs=int(epochs), save_path=model_path, progress_callback=progress_callback)
    current_app.config["GNN_MODEL_PATH"] = result["model_path"]
    current_app.config["GNN_LAST_TRAINING"] = result
    result["dataset_type"] = "TrackML"
    result["trackml_total_events"] = len(events)
    result["classes_note"] = "Tarefa full ATLAS: hits crus do evento em um grafo global; a GNN aprende arestas verdadeiras/falsas sem receber agrupamento por truth como entrada."
    return result


def classify_active_root_event(start_event=0, n_events=1):
    folder = _active_trackml_folder()
    model_path = current_app.config.get("GNN_MODEL_PATH") or os.path.abspath("models/trackml_edge_gnn.pt")
    _, compatible = _model_task_info(model_path)
    bootstrap_training = None
    if not compatible:
        bootstrap_training = train_active_root_gnn(epochs=12, max_events=1)
        model_path = bootstrap_training.get("model_path", model_path)
    events = scan_trackml_events(folder)
    if not events:
        raise FileNotFoundError("Nenhum evento TrackML encontrado para classificar.")
    start = max(0, min(int(start_event), len(events) - 1))
    n_read = max(1, min(int(n_events), len(events) - start, 2))
    graphs = []
    for event_index in range(start, start + n_read):
        raw_event = read_event(folder, event_index)
        graph = trackml_event_to_global_edge_graph(raw_event, event_index=event_index, max_hits=620, max_particles=34)
        if graph is not None:
            graphs.append(graph)
    if not graphs:
        raise ValueError("Não foi possível construir o grafo global do evento atual.")
    predicted = predict_global_graphs(graphs, model_path=model_path, max_tracks=20)
    objects = predicted.get("objects", [])
    predictions = predicted.get("predictions", [])
    return {
        "status": "ok",
        "dataset_type": "TrackML",
        "mode": "full_atlas_global",
        "start_event": int(start),
        "n_events": int(n_read),
        "total_events": int(len(events)),
        "objects": objects,
        "predictions": predictions,
        "training_samples": predicted.get("samples", []),
        "confidence_grades": predicted.get("confidence_grades", []),
        "bootstrap_training": bootstrap_training,
        "model_path": model_path,
    }


def preview_active_root_graphs(start_event=0, n_events=1, max_tracks=40):
    """Return a compact, inspectable view of the TrackML data used by the GNN."""
    folder = _active_trackml_folder()
    events = scan_trackml_events(folder)
    global_graphs = []
    if events:
        start = max(0, min(int(start_event), len(events) - 1))
        n_read = max(1, min(int(n_events), len(events) - start, 3))
        for event_index in range(start, start + n_read):
            graph = trackml_event_to_global_edge_graph(
                read_event(folder, event_index),
                event_index=event_index,
                max_hits=360,
                max_particles=18,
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
                "mode": "full_atlas_global",
                "event_index": int(graph.get("event_index", 0)),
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
    return {
        "status": "ok",
        "dataset_type": "TrackML",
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
        "training_batches": batches,
        "process_note": "Modo full ATLAS: os hits crus selecionados do evento entram misturados em um grafo global. A truth é usada apenas como label supervisionado das arestas durante o treino.",
    }


def ml_status():
    model_path = current_app.config.get("GNN_MODEL_PATH") or os.path.abspath("models/trackml_edge_gnn.pt")
    model_task, model_compatible = _model_task_info(model_path)
    return {
        "status": "ok",
        "dataset_type": "TrackML",
        "model_exists": os.path.exists(model_path),
        "model_compatible": bool(model_compatible),
        "model_task": model_task,
        "required_task": GLOBAL_TASK,
        "model_path": model_path,
        "last_training": current_app.config.get("GNN_LAST_TRAINING"),
    }
