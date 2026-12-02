"""Stable supervised partitions and metrics for continual TrackML training.

Truth is used to assign labels to partitions, never as model input.  The
unlabelled message-passing topology remains transductive within an event.
"""

from __future__ import annotations

import hashlib
import json
from itertools import combinations

import numpy as np

PROTOCOL = "particle_holdout_calibration_selection_v1"
EVENT_PROTOCOL = "event_holdout_calibration_selection_v1"
ARRAY_KEYS = ("x", "candidate_edge_index", "message_edge_index", "edge_attr", "edge_y")


def particle_partition(event_id, particle_id, hit_id):
    """Return a stable 70/15/15 particle split, independent of input order."""
    try:
        pid = int(particle_id)
    except (TypeError, ValueError, OverflowError):
        pid = 0
    event = str(event_id)
    identity = f"{PROTOCOL}:{event}:p:{pid}" if pid else f"{PROTOCOL}:{event}:h:{int(hit_id)}"
    bucket = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest()[:8], "big") % 100
    return "train" if bucket < 70 else "calibration" if bucket < 85 else "validation"


def graph_key(graph):
    hits = sorted(int(x) for x in graph.get("hit_ids", []))
    payload = json.dumps([str(graph.get("event_id", "")), hits], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _edge_arrays(graph):
    edges = np.asarray(graph.get("candidate_edge_index", []), dtype=np.int64)
    labels = np.asarray(graph.get("edge_y", []), dtype=np.int64).reshape(-1)
    attrs = np.asarray(graph.get("edge_attr", []), dtype=np.float32)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] != len(labels):
        raise ValueError("Índice de arestas e rótulos incompatíveis.")
    if attrs.ndim != 2 or attrs.shape[0] != len(labels):
        raise ValueError("Atributos e rótulos de aresta incompatíveis.")
    return edges, attrs, labels


def _view(graph, indices, split_name):
    out = dict(graph)
    edges, attrs, labels = _edge_arrays(graph)
    idx = np.asarray(indices, dtype=np.int64)
    out["candidate_edge_index"] = edges[:, idx]
    out["edge_attr"] = attrs[idx]
    out["edge_y"] = labels[idx]
    out["message_edge_index"] = np.asarray(graph.get("message_edge_index", edges), dtype=np.int64)
    out["edge_split"] = str(split_name)
    out["source_edge_count"] = int(len(labels))
    return out


def _fingerprint(items, protocol):
    canonical = json.dumps(items, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256((protocol + ":" + canonical).encode("utf-8")).hexdigest()


def split_graphs(graphs):
    """Split supervised edges by particle while retaining unlabelled topology."""
    names = ("train", "calibration", "validation")
    splits = {name: [] for name in names}
    overlap_count = 0
    signatures = {name: set() for name in names}
    audit_rows = []

    for graph in graphs:
        event = str(graph.get("event_id", ""))
        hits = np.asarray(graph.get("hit_ids", []), dtype=np.int64).reshape(-1)
        particles = np.asarray(graph.get("particle_ids", []), dtype=np.int64).reshape(-1)
        if len(hits) != len(particles):
            raise ValueError("IDs de hits e partículas incompatíveis.")
        groups = [particle_partition(event, p, h) for p, h in zip(particles, hits)]
        edges, _, labels = _edge_arrays(graph)
        kept = {name: [] for name in names}
        for i, (a, b) in enumerate(edges.T):
            if a < 0 or b < 0 or a >= len(groups) or b >= len(groups):
                raise ValueError("Índice de aresta fora do grafo.")
            left, right = groups[int(a)], groups[int(b)]
            # Positive edges share one particle and therefore one partition.
            # A negative edge is supervised only if both endpoints share a split.
            if left != right:
                continue
            name = left
            pair = tuple(sorted((int(hits[int(a)]), int(hits[int(b)]))))
            sig = (event, pair)
            if sig in signatures[name]:
                overlap_count += 1
                continue
            signatures[name].add(sig)
            kept[name].append(i)
        for name in names:
            if kept[name]:
                splits[name].append(_view(graph, kept[name], name))
        audit_rows.append({
            "event_id": event,
            "graph_key": graph_key(graph),
            "edges": int(len(labels)),
            "positive_edges": int(np.count_nonzero(labels == 1)),
            "particle_partitions": sorted(zip(hits.astype(int).tolist(), groups)),
        })

    partition_counts = {}
    for name, items in splits.items():
        edge_count = sum(len(g["edge_y"]) for g in items)
        positive_count = sum(int(np.count_nonzero(g["edge_y"] == 1)) for g in items)
        partition_counts[name] = {"edges": edge_count, "positive_edges": positive_count}
        if edge_count and (positive_count == 0 or positive_count == edge_count):
            raise ValueError(f"O grupo de {name} precisa de arestas verdadeiras e falsas. Carregue mais eventos/setores; os grupos não serão misturados.")

    audit = {
        "protocol": PROTOCOL,
        "fingerprint": _fingerprint(audit_rows, PROTOCOL),
        "overlapping_labelled_edges": int(overlap_count),
        "partitions": partition_counts,
        "note": "Partículas reservadas; arestas entre grupos excluídas. Topologia sem rótulos compartilhada. Validação interna usada para seleção, sem teste em evento independente.",
    }
    return splits, audit


def split_event_graphs(graphs):
    """Keep complete events in one train/calibration/validation partition."""
    names = ("train", "calibration", "validation")
    splits = {name: [] for name in names}
    event_roles = {}
    seen_edges = {name: set() for name in names}
    overlap_events = set()
    overlap_edges = 0
    audit_rows = []

    for graph in graphs:
        role = str(graph.get("event_split", "")).lower()
        if role not in names:
            raise ValueError("Grafo sem partição de evento ou reservado para teste: treino bloqueado.")
        event = str(graph.get("event_id", ""))
        if event in event_roles:
            overlap_events.add(event)
        previous = event_roles.setdefault(event, role)
        if previous != role:
            raise ValueError(f"Evento {event} aparece em mais de uma partição.")
        edges, _, labels = _edge_arrays(graph)
        hits = np.asarray(graph.get("hit_ids", []), dtype=np.int64).reshape(-1)
        keep = []
        for i, (src, dst) in enumerate(edges.T):
            if src < 0 or dst < 0 or src >= len(hits) or dst >= len(hits):
                raise ValueError("Índice de aresta fora do grafo.")
            pair = tuple(sorted((int(hits[int(src)]), int(hits[int(dst)]))))
            signature = (event, pair)
            if signature in seen_edges[role]:
                overlap_edges += 1
                overlap_events.add(event)
                continue
            seen_edges[role].add(signature)
            keep.append(i)
        if keep:
            splits[role].append(_view(graph, keep, role))
        audit_rows.append({"event_id": event, "role": role, "graph_key": graph_key(graph), "edges": int(len(labels))})

    partition_counts = {}
    for name, items in splits.items():
        edge_count = sum(len(g["edge_y"]) for g in items)
        positive_count = sum(int(np.count_nonzero(g["edge_y"] == 1)) for g in items)
        partition_counts[name] = {
            "events": len({str(g.get("event_id", "")) for g in items}),
            "edges": edge_count,
            "positive_edges": positive_count,
        }
        if edge_count and (positive_count == 0 or positive_count == edge_count):
            raise ValueError(f"A partição {name} precisa de arestas positivas e negativas.")

    audit = {
        "protocol": EVENT_PROTOCOL,
        "fingerprint": _fingerprint(audit_rows, EVENT_PROTOCOL),
        "overlapping_labelled_edges": int(overlap_edges),
        "overlapping_events": len(overlap_events),
        "partitions": partition_counts,
        "note": "Eventos inteiros separados. Calibração ajusta o limiar; validação fixa seleciona o modelo. Teste final reservado, sem participar do treino ou da promoção.",
    }
    return splits, audit


def metrics(probabilities, labels, threshold=0.5):
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(p) == 0 or len(p) != len(y) or not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Probabilidades/rótulos ausentes ou não finitos na avaliação.")
    pred = p >= float(threshold)
    tp = int(np.count_nonzero(pred & (y == 1)))
    fp = int(np.count_nonzero(pred & (y == 0)))
    fn = int(np.count_nonzero(~pred & (y == 1)))
    tn = int(np.count_nonzero(~pred & (y == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    order = np.argsort(-p, kind="stable")
    sorted_p, sorted_y = p[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_p) != 0), len(sorted_p) - 1]
    cumulative = np.cumsum(sorted_y)[ends]
    recall_curve = cumulative / max(int(y.sum()), 1)
    precision_curve = cumulative / (ends + 1)
    previous = np.r_[0.0, recall_curve[:-1]]
    ap = float(np.sum((recall_curve - previous) * precision_curve)) if y.sum() else 0.0
    balanced = (recall + specificity) / 2
    return {
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "specificity": float(specificity), "accuracy": float((tp + tn) / len(y)),
        "balanced_accuracy": float(balanced), "average_precision": ap,
        "selection_score": float(f1), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def calibrate_threshold(probabilities, labels, minimum_recall=0.0):
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(p) == 0 or len(p) != len(y) or not np.isfinite(p).all():
        raise ValueError("Calibração sem probabilidades finitas.")
    if not np.isin(y, [0, 1]).all() or not np.any(y == 1):
        raise ValueError("Calibração requer rótulos binários e arestas positivas.")
    minimum_recall = float(np.clip(minimum_recall, 0.0, 1.0))
    order = np.argsort(-p, kind="stable")
    ordered_p, ordered_y = p[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_p) != 0), len(p) - 1]
    tp = np.cumsum(ordered_y)[ends]
    predicted = ends + 1
    recall = tp / max(int(y.sum()), 1)
    precision = tp / predicted
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    allowed = np.flatnonzero(recall + 1e-12 >= minimum_recall)
    idx = int(allowed[np.argmax(f1[allowed])]) if len(allowed) else int(np.argmax(recall))
    threshold = float(ordered_p[ends[idx]])
    return threshold, metrics(p, y, threshold)


def can_promote(candidate, champion=None, baseline=None, resumed=False):
    if not resumed and not isinstance(champion, dict):
        return bool(isinstance(candidate, dict) and float(candidate.get("f1", 0.0)) > 0.0)
    reference = champion if isinstance(champion, dict) else baseline
    if not isinstance(candidate, dict) or not isinstance(reference, dict):
        return bool(isinstance(candidate, dict) and float(candidate.get("f1", 0.0)) > 0.0)
    tolerance = 1e-8
    f1_new, f1_old = float(candidate.get("f1", 0.0)), float(reference.get("f1", 0.0))
    if f1_new <= f1_old + tolerance:
        return False
    return all(float(candidate.get(key, 0.0)) + tolerance >= float(reference.get(key, 0.0)) for key in ("precision", "recall"))


def restore_replay(payload):
    output = []
    for saved in (payload or {}).get("replay_graphs", []):
        if not isinstance(saved, dict):
            continue
        graph = {}
        for key, value in saved.items():
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            graph[key] = np.asarray(value) if key in ARRAY_KEYS else value
        output.append(graph)
    return output


def pack_replay(graphs, torch, limit=16):
    output, seen = [], set()
    for graph in graphs:
        key = graph_key(graph)
        if key in seen:
            continue
        seen.add(key)
        saved = {k: torch.from_numpy(np.asarray(graph[k]).copy()) for k in ARRAY_KEYS if k in graph}
        for k in ("event_id", "event_split", "sector_rank", "library_split_id", "truth_candidates_forced"):
            if k in graph:
                saved[k] = graph[k]
        output.append(saved)
        if len(output) >= max(1, int(limit)):
            break
    return output
