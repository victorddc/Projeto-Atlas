"""GNN didática para TrackML baseada em classificação de arestas.

Esta versão deixa de classificar a trajetória pronta por categoria e passa a
aproximar melhor a lógica GNN4ITk/TrackML:

hits/spacepoints -> nós do grafo
pares de hits candidatos -> arestas
GNN -> probabilidade de a aresta ligar hits consecutivos da mesma trajetória
segmentação simples -> trajetória reconstruída pela GNN

A implementação é em PyTorch puro para manter o projeto leve e executável em
notebooks sem torch-geometric. Ela é uma versão local/didática, não a cadeia
oficial completa do ATLAS.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

EDGE_LABELS = {"aresta_falsa": 0, "aresta_verdadeira": 1}
LABEL_TO_EDGE = {0: "aresta_falsa", 1: "aresta_verdadeira"}
GLOBAL_TASK = "trackml_full_atlas_global_edge_classification"
CONFIDENCE_GRADES = [
    {"min": 0.80, "key": "excelente", "label": "Excelente", "color": "#facc15"},
    {"min": 0.60, "key": "boa", "label": "Boa", "color": "#22c55e"},
    {"min": 0.40, "key": "aceitavel", "label": "Aceitável", "color": "#38bdf8"},
    {"min": 0.20, "key": "instavel", "label": "Instável", "color": "#ef4444"},
    {"min": 0.00, "key": "falha", "label": "Falha", "color": "#7f1d4d"},
]

# Mantidos para compatibilidade com partes antigas do frontend/backend.
PARTICLE_LABELS = {"track_reconstructed": 0, "track_unreliable": 1}
LABEL_TO_PARTICLE = {0: "track_reconstructed", 1: "track_unreliable"}


def _safe_float(value, default=0.0):
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _eta_from_xyz(x: float, y: float, z: float) -> float:
    rxy = float(np.hypot(x, y))
    if rxy <= 0:
        return 0.0
    theta = float(np.arctan2(rxy, z if abs(z) > 1e-12 else 1e-12))
    return float(-np.log(np.tan(max(theta, 1e-9) / 2.0)))


def _torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        try:
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        return torch, nn, F
    except Exception as exc:
        raise ImportError("PyTorch não está instalado. Rode: pip install -r requirements-ml.txt") from exc


def object_to_edge_graph_arrays(obj: dict, k_skip: int = 5) -> Optional[dict]:
    """Cria um grafo de hits para classificação de arestas.

    Os hits já vêm ordenados pela leitura TrackML/truth no serviço. As arestas
    verdadeiras são as ligações consecutivas i -> i+1. As falsas são ligações
    plausíveis mas não consecutivas i -> i+s. Isso permite que a GNN aprenda a
    reconstruir a trajetória ponto a ponto.
    """
    trajectory = obj.get("trajectory") or []
    if len(trajectory) < 3:
        return None

    pts_cm = np.asarray(trajectory, dtype=np.float32)
    if pts_cm.ndim != 2 or pts_cm.shape[1] != 3:
        return None

    x, y, z = pts_cm[:, 0], pts_cm[:, 1], pts_cm[:, 2]
    r = np.sqrt(x * x + y * y)
    rho = np.sqrt(x * x + y * y + z * z) + 1e-9
    phi = np.arctan2(y, x)
    theta = np.arccos(np.clip(z / rho, -1.0, 1.0))
    eta = -np.log(np.tan(theta / 2.0) + 1e-9)
    step = np.linspace(0.0, 1.0, len(pts_cm), dtype=np.float32)

    reco = obj.get("reco") or {}
    pt_block = reco.get("pt_gev") or {}
    if isinstance(pt_block, dict):
        pt = _safe_float(pt_block.get("nominal"), 0.0)
    else:
        pt = _safe_float(pt_block, 0.0)
    charge = _safe_float(reco.get("charge"), 0.0)
    reco_eta = _safe_float(reco.get("eta"), _eta_from_xyz(float(x[-1]), float(y[-1]), float(z[-1])))
    reco_phi = _safe_float(reco.get("phi"), float(phi[-1]))
    n_hits = float(len(pts_cm))

    global_features = np.repeat(
        np.array([[np.log1p(max(pt, 0.0)) / 6.0, charge, reco_eta / 4.5, reco_phi / np.pi, n_hits / 20.0]], dtype=np.float32),
        len(pts_cm),
        axis=0,
    )

    # Coordenadas em cm normalizadas por evento/track para estabilidade.
    coord = np.column_stack([x, y, z, r, rho]).astype(np.float32)
    scale = np.maximum(np.std(coord, axis=0), 1.0).astype(np.float32)
    coord_norm = coord / scale

    node_features = np.column_stack([
        coord_norm,
        np.sin(phi), np.cos(phi),
        np.clip(eta / 4.5, -2.0, 2.0),
        step,
        global_features,
    ]).astype(np.float32)

    candidate_edges = []
    labels = []
    edge_features = []
    n = len(pts_cm)
    max_skip = max(2, min(int(k_skip), n - 1))

    for i in range(n - 1):
        for skip in range(1, max_skip + 1):
            j = i + skip
            if j >= n:
                break
            p0, p1 = pts_cm[i], pts_cm[j]
            delta = p1 - p0
            dr = float(np.hypot(p1[0], p1[1]) - np.hypot(p0[0], p0[1]))
            dz = float(p1[2] - p0[2])
            dphi = float((np.arctan2(p1[1], p1[0]) - np.arctan2(p0[1], p0[0]) + np.pi) % (2 * np.pi) - np.pi)
            dist = float(np.linalg.norm(delta))
            candidate_edges.append([i, j])
            labels.append(1 if skip == 1 else 0)
            edge_features.append([skip / max_skip, dr / 50.0, dz / 200.0, dphi / np.pi, np.log1p(dist) / 6.0])

    if not candidate_edges:
        return None

    candidate_edges = np.asarray(candidate_edges, dtype=np.int64).T
    labels = np.asarray(labels, dtype=np.int64)
    edge_features = np.asarray(edge_features, dtype=np.float32)

    # Arestas de message passing: usa as candidatas em ambas as direções para
    # atualizar os nós, mas a classificação é feita somente nas candidatas i -> j.
    rev = candidate_edges[[1, 0], :]
    mp_edge_index = np.concatenate([candidate_edges, rev], axis=1).astype(np.int64)

    return {
        "x": node_features,
        "candidate_edge_index": candidate_edges,
        "message_edge_index": mp_edge_index,
        "edge_attr": edge_features,
        "edge_y": labels,
        "points_cm": pts_cm.astype(np.float32),
        "object_type": obj.get("type", "track"),
    }


def build_model(input_dim: int = 14, edge_dim: int = 5, hidden_dim: int = 48, dropout: float = 0.14):
    torch, nn, F = _torch()

    class MeanGraphConv(nn.Module):
        def __init__(self, in_dim, out_dim):
            super().__init__()
            self.self_lin = nn.Linear(in_dim, out_dim)
            self.neigh_lin = nn.Linear(in_dim, out_dim)
            self.norm = nn.LayerNorm(out_dim)

        def forward(self, x, edge_index):
            src, dst = edge_index[0], edge_index[1]
            agg = torch.zeros_like(x)
            deg = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
            agg.index_add_(0, dst, x[src])
            deg.index_add_(0, dst, torch.ones((dst.shape[0], 1), device=x.device, dtype=x.dtype))
            agg = agg / deg.clamp_min(1.0)
            return self.norm(self.self_lin(x) + self.neigh_lin(agg))

    class TrackEdgeGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.node_in = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
            self.conv1 = MeanGraphConv(hidden_dim, hidden_dim)
            self.conv2 = MeanGraphConv(hidden_dim, hidden_dim)
            self.conv3 = MeanGraphConv(hidden_dim, hidden_dim)
            self.edge_classifier = nn.Sequential(
                nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 2),
            )

        def encode_nodes(self, graph):
            x = self.node_in(graph["x"])
            x = F.elu(self.conv1(x, graph["message_edge_index"]))
            x = F.dropout(x, p=dropout, training=self.training)
            x = F.elu(self.conv2(x, graph["message_edge_index"]))
            x = F.dropout(x, p=dropout, training=self.training)
            x = F.elu(self.conv3(x, graph["message_edge_index"]))
            return x

        def forward_one(self, graph):
            x = self.encode_nodes(graph)
            edges = graph["candidate_edge_index"]
            src, dst = edges[0], edges[1]
            edge_input = torch.cat([x[src], x[dst], graph["edge_attr"]], dim=1)
            return self.edge_classifier(edge_input)

        def forward(self, graphs):
            return [self.forward_one(g) for g in graphs]

    return TrackEdgeGNN()


def arrays_to_torch_graph(graph, device):
    torch, _, _ = _torch()
    return {
        "x": torch.tensor(graph["x"], dtype=torch.float32, device=device),
        "candidate_edge_index": torch.tensor(graph["candidate_edge_index"], dtype=torch.long, device=device),
        "message_edge_index": torch.tensor(graph["message_edge_index"], dtype=torch.long, device=device),
        "edge_attr": torch.tensor(graph["edge_attr"], dtype=torch.float32, device=device),
        "edge_y": torch.tensor(graph["edge_y"], dtype=torch.long, device=device),
        "points_cm": graph.get("points_cm"),
    }


def _build_graphs(objects: List[Dict[str, Any]], max_graphs: int) -> List[Dict[str, Any]]:
    graphs = [object_to_edge_graph_arrays(obj) for obj in objects]
    graphs = [g for g in graphs if g is not None]
    if len(graphs) > max_graphs:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(graphs), size=max_graphs, replace=False)
        graphs = [graphs[int(i)] for i in idx]
    return graphs


def confidence_grade(score: float) -> Dict[str, Any]:
    score = max(0.0, min(1.0, float(score or 0.0)))
    for grade in CONFIDENCE_GRADES:
        if score >= grade["min"]:
            return dict(grade)
    return dict(CONFIDENCE_GRADES[-1])


def _particle_vertex_lookup(particles: pd.DataFrame) -> Dict[int, Dict[str, float]]:
    if particles is None or particles.empty or "particle_id" not in particles.columns:
        return {}
    lookup: Dict[int, Dict[str, float]] = {}
    for row in particles.itertuples(index=False):
        try:
            pid = int(getattr(row, "particle_id"))
        except Exception:
            continue
        lookup[pid] = {
            "vx": _safe_float(getattr(row, "vx", 0.0), 0.0),
            "vy": _safe_float(getattr(row, "vy", 0.0), 0.0),
            "vz": _safe_float(getattr(row, "vz", 0.0), 0.0),
            "px": _safe_float(getattr(row, "px", 0.0), 0.0),
            "py": _safe_float(getattr(row, "py", 0.0), 0.0),
            "pz": _safe_float(getattr(row, "pz", 0.0), 0.0),
            "q": _safe_float(getattr(row, "q", 0.0), 0.0),
        }
    return lookup


def _cell_lookup(cells: pd.DataFrame) -> tuple:
    if cells is None or cells.empty or "hit_id" not in cells.columns:
        return {}, {}
    count_map = cells.groupby("hit_id").size().to_dict()
    if "value" in cells.columns:
        value_map = cells.groupby("hit_id")["value"].sum().to_dict()
    else:
        value_map = {}
    return {int(k): int(v) for k, v in count_map.items()}, {int(k): float(v) for k, v in value_map.items()}


def _sort_group_by_vertex(group: pd.DataFrame, vertex: Dict[str, float]) -> pd.DataFrame:
    vx = float(vertex.get("vx", 0.0))
    vy = float(vertex.get("vy", 0.0))
    vz = float(vertex.get("vz", 0.0))
    coords = group[["x", "y", "z"]].astype(float).to_numpy()
    dist = np.sqrt((coords[:, 0] - vx) ** 2 + (coords[:, 1] - vy) ** 2 + (coords[:, 2] - vz) ** 2)
    out = group.copy()
    out["_order_dist"] = dist
    return out.sort_values("_order_dist")


def trackml_event_to_global_edge_graph(
    event_data: Dict[str, Any],
    event_index: int = 0,
    max_hits: int = 520,
    max_particles: int = 28,
    max_hits_per_particle: int = 34,
    k_neighbors: int = 8,
) -> Optional[Dict[str, Any]]:
    """Build one mixed event graph from raw TrackML hits.

    Truth is used only to label candidate edges during supervised training.
    It is not placed in node features, so the network sees one global cloud of
    hits and learns which hit pairs probably belong to the same trajectory.
    """
    hits = event_data.get("hits")
    truth = event_data.get("truth")
    particles = event_data.get("particles")
    cells = event_data.get("cells")
    if hits is None or truth is None or hits.empty or truth.empty:
        return None

    required = {"hit_id", "x", "y", "z"}
    if not required.issubset(set(hits.columns)) or "particle_id" not in truth.columns:
        return None

    merged = truth.merge(hits, on="hit_id", how="inner", suffixes=("_truth", ""))
    if merged.empty:
        return None
    merged = merged.dropna(subset=["x", "y", "z"]).copy()
    if merged.empty:
        return None

    vertex_lookup = _particle_vertex_lookup(particles if particles is not None else pd.DataFrame())
    real = merged[merged["particle_id"].astype(np.int64) != 0].copy()
    if real.empty:
        return None

    groups = []
    for pid, group in real.groupby("particle_id"):
        if len(group) < 3:
            continue
        pid_int = int(pid)
        ordered = _sort_group_by_vertex(group, vertex_lookup.get(pid_int, {})).head(int(max_hits_per_particle))
        if len(ordered) >= 3:
            groups.append((pid_int, ordered))
    groups.sort(key=lambda item: len(item[1]), reverse=True)

    selected_frames = []
    selected_count = 0
    for pid, group in groups[: int(max_particles)]:
        remaining = int(max_hits) - selected_count
        if remaining < 3:
            break
        take = min(len(group), remaining)
        if take >= 3:
            selected_frames.append(group.head(take))
            selected_count += take

    if not selected_frames:
        return None

    selected = pd.concat(selected_frames, ignore_index=True)
    noise_budget = max(0, int(max_hits) - len(selected))
    if noise_budget > 0:
        noise = merged[merged["particle_id"].astype(np.int64) == 0].head(max(0, min(noise_budget, int(max_hits * 0.08))))
        if not noise.empty:
            selected = pd.concat([selected, noise], ignore_index=True)

    selected = selected.sample(frac=1.0, random_state=17 + int(event_index)).reset_index(drop=True)
    if len(selected) < 6:
        return None

    pts_mm = selected[["x", "y", "z"]].astype(float).to_numpy(dtype=np.float32)
    pts_cm = pts_mm * 0.1
    hit_ids = selected["hit_id"].astype(np.int64).to_numpy()
    particle_ids = selected["particle_id"].astype(np.int64).to_numpy()
    volume = selected["volume_id"].astype(float).to_numpy() if "volume_id" in selected.columns else np.zeros(len(selected), dtype=np.float32)
    layer = selected["layer_id"].astype(float).to_numpy() if "layer_id" in selected.columns else np.zeros(len(selected), dtype=np.float32)
    module = selected["module_id"].astype(float).to_numpy() if "module_id" in selected.columns else np.zeros(len(selected), dtype=np.float32)
    cell_count_map, cell_value_map = _cell_lookup(cells if cells is not None else pd.DataFrame())
    cell_count = np.asarray([cell_count_map.get(int(h), 0) for h in hit_ids], dtype=np.float32)
    cell_value = np.asarray([cell_value_map.get(int(h), 0.0) for h in hit_ids], dtype=np.float32)

    x, y, z = pts_cm[:, 0], pts_cm[:, 1], pts_cm[:, 2]
    r = np.sqrt(x * x + y * y)
    rho = np.sqrt(x * x + y * y + z * z) + 1e-9
    phi = np.arctan2(y, x)
    theta = np.arccos(np.clip(z / rho, -1.0, 1.0))
    eta = -np.log(np.tan(theta / 2.0) + 1e-9)
    radial_rank = np.argsort(np.argsort(r)).astype(np.float32) / max(len(r) - 1, 1)
    coord = np.column_stack([x, y, z, r, rho]).astype(np.float32)
    scale = np.maximum(np.percentile(np.abs(coord), 92, axis=0), 1.0).astype(np.float32)
    coord_norm = coord / scale

    node_features = np.column_stack([
        coord_norm,
        np.sin(phi), np.cos(phi),
        np.clip(eta / 4.5, -2.0, 2.0),
        radial_rank,
        np.clip(volume / 30.0, -3.0, 3.0),
        np.clip(layer / 20.0, -3.0, 3.0),
        np.clip(module / 4000.0, -3.0, 3.0),
        np.log1p(cell_count) / 6.0,
        np.log1p(np.maximum(cell_value, 0.0)) / 10.0,
    ]).astype(np.float32)

    by_pid: Dict[int, List[int]] = defaultdict(list)
    for idx, pid in enumerate(particle_ids.tolist()):
        if int(pid) != 0:
            by_pid[int(pid)].append(idx)

    true_pairs = set()
    truth_tracks = []
    for pid, idxs in by_pid.items():
        vertex = vertex_lookup.get(pid, {})
        vx, vy, vz = float(vertex.get("vx", 0.0)) * 0.1, float(vertex.get("vy", 0.0)) * 0.1, float(vertex.get("vz", 0.0)) * 0.1
        idxs_sorted = sorted(idxs, key=lambda i: float(np.linalg.norm(pts_cm[i] - np.asarray([vx, vy, vz], dtype=np.float32))))
        if len(idxs_sorted) < 2:
            continue
        for a, b in zip(idxs_sorted[:-1], idxs_sorted[1:]):
            true_pairs.add(tuple(sorted((int(a), int(b)))))
        truth_tracks.append({
            "particle_id": str(pid),
            "hit_indices": [int(i) for i in idxs_sorted],
            "hit_count": int(len(idxs_sorted)),
        })

    if not true_pairs:
        return None

    coord_for_knn = pts_cm / np.maximum(np.std(pts_cm, axis=0), 1.0)
    edges = []
    seen = set()

    def add_edge(i: int, j: int):
        if i == j:
            return
        pair = (int(i), int(j))
        if pair in seen:
            return
        seen.add(pair)
        edges.append(pair)

    for a, b in sorted(true_pairs):
        add_edge(a, b)
        add_edge(b, a)

    n = len(pts_cm)
    k = max(3, int(k_neighbors))
    for i in range(n):
        delta = coord_for_knn - coord_for_knn[i]
        dist = np.sqrt(np.sum(delta * delta, axis=1))
        order = np.argsort(dist)[1:k + 1]
        for j in order:
            add_edge(i, int(j))

    if not edges:
        return None

    candidate = np.asarray(edges, dtype=np.int64).T
    labels = []
    edge_features = []
    for src, dst in candidate.T.tolist():
        p0, p1 = pts_cm[int(src)], pts_cm[int(dst)]
        delta = p1 - p0
        dr = float(np.hypot(p1[0], p1[1]) - np.hypot(p0[0], p0[1]))
        dz = float(p1[2] - p0[2])
        dphi = float((np.arctan2(p1[1], p1[0]) - np.arctan2(p0[1], p0[0]) + np.pi) % (2 * np.pi) - np.pi)
        dist = float(np.linalg.norm(delta))
        same_layer = 1.0 if int(volume[int(src)]) == int(volume[int(dst)]) and int(layer[int(src)]) == int(layer[int(dst)]) else 0.0
        labels.append(1 if tuple(sorted((int(src), int(dst)))) in true_pairs else 0)
        edge_features.append([np.log1p(dist) / 7.0, dr / 120.0, dz / 350.0, dphi / np.pi, same_layer])

    labels_np = np.asarray(labels, dtype=np.int64)
    if int(labels_np.sum()) == 0:
        return None
    edge_attr = np.asarray(edge_features, dtype=np.float32)
    rev = candidate[[1, 0], :]
    mp_edge_index = np.concatenate([candidate, rev], axis=1).astype(np.int64)

    event_meta = event_data.get("event") or {}
    return {
        "x": node_features,
        "candidate_edge_index": candidate,
        "message_edge_index": mp_edge_index,
        "edge_attr": edge_attr,
        "edge_y": labels_np,
        "points_cm": pts_cm.astype(np.float32),
        "hit_ids": [int(v) for v in hit_ids.tolist()],
        "particle_ids": [str(int(v)) for v in particle_ids.tolist()],
        "truth_tracks": truth_tracks,
        "event_index": int(event_index),
        "event_id": str(event_meta.get("event_id", event_index)),
        "object_type": "full_atlas_global_event",
        "graph_mode": "full_atlas_global",
        "raw_hit_count": int(len(hits)),
        "selected_hit_count": int(len(pts_cm)),
        "selected_particle_count": int(len(truth_tracks)),
    }


def graph_training_sample(graph: Dict[str, Any], true_prob: Optional[np.ndarray] = None, max_tracks: int = 5, max_edges: int = 260) -> Dict[str, Any]:
    tracks = sorted(graph.get("truth_tracks") or [], key=lambda t: t.get("hit_count", 0), reverse=True)[:max_tracks]
    selected = []
    for track in tracks:
        selected.extend(track.get("hit_indices") or [])
    selected = sorted(set(int(i) for i in selected))
    points = np.asarray(graph.get("points_cm"), dtype=np.float32)
    if not selected:
        selected = list(range(min(len(points), 90)))
    selected_set = set(selected)
    pids = graph.get("particle_ids") or []

    hits = []
    for i in selected:
        if i < 0 or i >= len(points):
            continue
        p = points[i]
        hits.append({
            "index": int(i),
            "x_cm": float(p[0]),
            "y_cm": float(p[1]),
            "z_cm": float(p[2]),
            "r_cm": float(np.hypot(p[0], p[1])),
            "particle_id": str(pids[i]) if i < len(pids) else "",
        })

    edges = []
    labels = graph["edge_y"].astype(int).tolist()
    probs = true_prob if true_prob is not None else None
    for eidx, (src, dst) in enumerate(graph["candidate_edge_index"].T.astype(int).tolist()):
        if src not in selected_set or dst not in selected_set:
            continue
        score = float(probs[eidx]) if probs is not None and eidx < len(probs) else None
        grade = confidence_grade(score if score is not None else (1.0 if labels[eidx] == 1 else 0.0))
        edges.append({
            "src": int(src),
            "dst": int(dst),
            "label": int(labels[eidx]),
            "score": score,
            "grade": grade["key"],
            "grade_label": grade["label"],
            "color": "#ffffff" if score is None else grade["color"],
        })
        if len(edges) >= max_edges:
            break

    return {
        "event_index": int(graph.get("event_index", 0)),
        "event_id": graph.get("event_id"),
        "mode": "full_atlas_global",
        "hits": hits,
        "edges": edges,
        "tracks": tracks,
        "legend": CONFIDENCE_GRADES,
    }


def _edge_true_probs(model, graph: Dict[str, Any], device) -> np.ndarray:
    torch, _, F = _torch()
    model.eval()
    with torch.no_grad():
        tg = arrays_to_torch_graph(graph, device)
        logits = model([tg])[0]
        probs = F.softmax(logits, dim=1).cpu().numpy()
    return probs[:, 1]


def train_gnn_from_global_graphs(
    graphs: List[Dict[str, Any]],
    epochs: int = 20,
    lr: float = 8e-4,
    max_graphs: int = 48,
    save_path: str = "models/trackml_edge_gnn.pt",
    progress_callback=None,
    resume: bool = True,
) -> Dict[str, Any]:
    torch, nn, F = _torch()
    graphs = [g for g in graphs if g is not None]
    if len(graphs) > max_graphs:
        graphs = graphs[:max_graphs]
    if not graphs:
        raise ValueError("Nenhum grafo global válido foi criado a partir dos hits TrackML crus.")

    rng = random.Random(123)
    rng.shuffle(graphs)
    split = max(1, int(0.8 * len(graphs)))
    train_graphs = graphs[:split] or graphs
    val_graphs = graphs[split:] or graphs
    total_edges_all = int(sum(len(g["edge_y"]) for g in graphs))
    true_edges_all = int(sum(int(np.asarray(g["edge_y"]).sum()) for g in graphs))
    false_edges_all = max(0, total_edges_all - true_edges_all)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(hidden_dim=48).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    save_path_obj = Path(save_path)
    save_path_obj.parent.mkdir(parents=True, exist_ok=True)
    memory_path = save_path_obj.with_name(save_path_obj.stem + "_memory.json")
    history_path = save_path_obj.with_name(save_path_obj.stem + "_training_history.json")

    resumed = False
    memory_status = "sem memória anterior: treino iniciado do zero"
    prior_epochs = 0
    if resume and save_path_obj.exists():
        try:
            checkpoint = torch.load(str(save_path_obj), map_location=device)
            if checkpoint.get("task") == GLOBAL_TASK and checkpoint.get("input_dim", 14) == 14 and checkpoint.get("edge_dim", 5) == 5:
                model.load_state_dict(checkpoint["model_state_dict"])
                if "optimizer_state_dict" in checkpoint:
                    try:
                        opt.load_state_dict(checkpoint["optimizer_state_dict"])
                    except Exception:
                        pass
                prior_epochs = int((checkpoint.get("memory") or {}).get("epochs_trained_total", 0))
                resumed = True
                memory_status = "memória global carregada: pesos anteriores usados como ponto de partida"
            else:
                memory_status = "memória antiga incompatível com full ATLAS: treino reiniciado"
        except Exception as exc:
            memory_status = f"memória encontrada, mas não carregada: {exc}"

    pos_weight = min(14.0, max(3.0, false_edges_all / max(true_edges_all, 1)))
    class_weight = torch.tensor([1.0, float(pos_weight)], dtype=torch.float32, device=device)

    def to_device(batch):
        return [arrays_to_torch_graph(g, device) for g in batch]

    if progress_callback:
        progress_callback({
            "type": "training_start",
            "mode": "full_atlas_global",
            "num_graphs": int(len(graphs)),
            "num_edges_trainable": total_edges_all,
            "true_edges": true_edges_all,
            "false_edges": false_edges_all,
            "train_graphs": int(len(train_graphs)),
            "val_graphs": int(len(val_graphs)),
            "epochs": int(epochs),
            "memory_status": memory_status,
            "sample": graph_training_sample(graphs[0]),
        })

    history = []
    best_acc = -1.0
    best_epoch = 0
    patience = 8
    stale = 0
    batch_size = 1

    for epoch in range(1, int(epochs) + 1):
        model.train()
        rng.shuffle(train_graphs)
        total_loss = total_ok = total_edges = 0
        for i in range(0, len(train_graphs), batch_size):
            batch_raw = train_graphs[i:i + batch_size]
            batch = to_device(batch_raw)
            opt.zero_grad()
            logits_list = model(batch)
            y = torch.cat([g["edge_y"] for g in batch], dim=0)
            logits = torch.cat(logits_list, dim=0)
            loss = F.cross_entropy(logits, y, weight=class_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()
            pred = logits.argmax(dim=1)
            total_loss += float(loss.item()) * int(y.numel())
            total_ok += int((pred == y).sum().item())
            total_edges += int(y.numel())
            if progress_callback:
                sample_prediction = None
                if i == 0 or (i // batch_size) % 3 == 0:
                    try:
                        sample_prediction = graph_training_sample(graphs[0], _edge_true_probs(model, graphs[0], device))
                    except Exception:
                        sample_prediction = None
                progress_callback({
                    "type": "batch",
                    "mode": "full_atlas_global",
                    "epoch": int(epoch),
                    "batch": int(i // batch_size + 1),
                    "batches": int((len(train_graphs) + batch_size - 1) // batch_size),
                    "graphs": int(len(batch)),
                    "edges": int(y.numel()),
                    "loss": float(loss.item()),
                    "accuracy": float((pred == y).sum().item() / max(int(y.numel()), 1)),
                    "sample_prediction": sample_prediction,
                })
        train_loss = total_loss / max(total_edges, 1)
        train_acc = total_ok / max(total_edges, 1)

        model.eval()
        with torch.no_grad():
            val_batches = to_device(val_graphs)
            logits = torch.cat(model(val_batches), dim=0)
            y = torch.cat([g["edge_y"] for g in val_batches], dim=0)
            val_loss = float(F.cross_entropy(logits, y, weight=class_weight).item())
            pred = logits.argmax(dim=1)
            val_acc = int((pred == y).sum().item()) / max(int(y.numel()), 1)

        sample_prediction = None
        try:
            sample_prediction = graph_training_sample(graphs[0], _edge_true_probs(model, graphs[0], device))
        except Exception:
            pass

        row = {"epoch": epoch + prior_epochs, "train_loss": train_loss, "train_accuracy": train_acc, "val_loss": val_loss, "val_accuracy": val_acc}
        history.append(row)
        if progress_callback:
            progress_callback({
                "type": "epoch",
                "mode": "full_atlas_global",
                "epoch": int(epoch),
                "epochs": int(epochs),
                "row": row,
                "best_val_accuracy": float(max(best_acc, val_acc)),
                "sample_prediction": sample_prediction,
            })
        if val_acc >= best_acc:
            best_acc = val_acc
            best_epoch = epoch + prior_epochs
            stale = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "input_dim": 14,
                "edge_dim": 5,
                "hidden_dim": 48,
                "task": GLOBAL_TASK,
                "labels": EDGE_LABELS,
                "confidence_grades": CONFIDENCE_GRADES,
                "memory": {
                    "epochs_trained_total": int(prior_epochs + epoch),
                    "global_graphs_seen": int(len(graphs)),
                    "edges_seen": total_edges_all,
                    "true_edges_seen": true_edges_all,
                    "resumed": bool(resumed),
                    "memory_status": memory_status,
                },
            }, str(save_path_obj))
        else:
            stale += 1
        if stale >= patience:
            break

    summary = {
        "status": "ok",
        "task": "full ATLAS: classificação de arestas em grafo global de hits crus",
        "task_key": GLOBAL_TASK,
        "num_graphs": len(graphs),
        "num_edges_trainable": total_edges_all,
        "true_edges": true_edges_all,
        "false_edges": false_edges_all,
        "classes": EDGE_LABELS,
        "confidence_grades": CONFIDENCE_GRADES,
        "history": history,
        "best_val_accuracy": best_acc,
        "best_epoch": best_epoch,
        "model_path": str(save_path_obj),
        "history_path": str(history_path),
        "memory_path": str(memory_path),
        "memory_loaded": bool(resumed),
        "memory_status": memory_status,
        "training_cache_note": "A memória é o checkpoint .pt com pesos, otimizador e metadados; o JSON guarda histórico por época e estatísticas dos grafos globais.",
        "global_graph_note": "Os hits crus selecionados do evento são misturados em um único grafo. Truth entra apenas como label de aresta verdadeira/falsa durante treino supervisionado.",
    }
    try:
        history_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        memory_path.write_text(json.dumps({
            "model_path": str(save_path_obj),
            "task_key": GLOBAL_TASK,
            "best_val_accuracy": best_acc,
            "best_epoch": best_epoch,
            "history_tail": history[-12:],
            "memory_status": memory_status,
            "num_graphs": len(graphs),
            "num_edges_trainable": total_edges_all,
            "true_edges": true_edges_all,
            "false_edges": false_edges_all,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        summary["history_path"] = None
        summary["memory_path"] = None
    return summary


def train_gnn_from_objects(
    objects: List[Dict[str, Any]],
    epochs: int = 20,
    lr: float = 1e-3,
    max_graphs: int = 600,
    save_path: str = "models/trackml_edge_gnn.pt",
    progress_callback=None,
) -> Dict[str, Any]:
    torch, nn, F = _torch()
    graphs = _build_graphs(objects, max_graphs=max_graphs)
    if not graphs:
        raise ValueError("Nenhum grafo de arestas válido foi criado a partir dos hits TrackML.")

    rng = random.Random(123)
    rng.shuffle(graphs)
    split = max(1, int(0.8 * len(graphs)))
    train_graphs = graphs[:split] or graphs
    val_graphs = graphs[split:] or graphs

    if progress_callback:
        progress_callback({
            "type": "training_start",
            "num_graphs": int(len(graphs)),
            "num_edges_trainable": int(sum(len(g["edge_y"]) for g in graphs)),
            "train_graphs": int(len(train_graphs)),
            "val_graphs": int(len(val_graphs)),
            "epochs": int(epochs),
        })

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    class_weight = torch.tensor([1.0, 4.0], dtype=torch.float32, device=device)

    def to_device(batch):
        return [arrays_to_torch_graph(g, device) for g in batch]

    history = []
    best_acc = -1.0
    best_epoch = 0
    patience = 5
    stale = 0
    save_path_obj = Path(save_path)
    save_path_obj.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(epochs) + 1):
        model.train()
        rng.shuffle(train_graphs)
        total_loss = total_ok = total_edges = 0
        batch_size = 8
        for i in range(0, len(train_graphs), batch_size):
            batch = to_device(train_graphs[i:i + batch_size])
            opt.zero_grad()
            logits_list = model(batch)
            y = torch.cat([g["edge_y"] for g in batch], dim=0)
            logits = torch.cat(logits_list, dim=0)
            loss = F.cross_entropy(logits, y, weight=class_weight)
            loss.backward()
            opt.step()
            pred = logits.argmax(dim=1)
            total_loss += float(loss.item()) * int(y.numel())
            total_ok += int((pred == y).sum().item())
            total_edges += int(y.numel())
            if progress_callback:
                progress_callback({
                    "type": "batch",
                    "epoch": int(epoch),
                    "batch": int(i // batch_size + 1),
                    "batches": int((len(train_graphs) + batch_size - 1) // batch_size),
                    "graphs": int(len(batch)),
                    "edges": int(y.numel()),
                    "loss": float(loss.item()),
                    "accuracy": float((pred == y).sum().item() / max(int(y.numel()), 1)),
                })
        train_loss = total_loss / max(total_edges, 1)
        train_acc = total_ok / max(total_edges, 1)

        model.eval()
        with torch.no_grad():
            batch = to_device(val_graphs)
            logits = torch.cat(model(batch), dim=0)
            y = torch.cat([g["edge_y"] for g in batch], dim=0)
            val_loss = float(F.cross_entropy(logits, y, weight=class_weight).item())
            pred = logits.argmax(dim=1)
            val_acc = int((pred == y).sum().item()) / max(int(y.numel()), 1)

        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc, "val_loss": val_loss, "val_accuracy": val_acc}
        history.append(row)
        if progress_callback:
            progress_callback({
                "type": "epoch",
                "epoch": int(epoch),
                "epochs": int(epochs),
                "row": row,
                "best_val_accuracy": float(max(best_acc, val_acc)),
            })
        if val_acc >= best_acc:
            best_acc = val_acc
            best_epoch = epoch
            stale = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_dim": 14,
                "edge_dim": 5,
                "hidden_dim": 48,
                "task": "trackml_edge_classification",
                "labels": EDGE_LABELS,
            }, str(save_path_obj))
        else:
            stale += 1
        if stale >= patience:
            break

    summary = {
        "status": "ok",
        "task": "classificação de arestas TrackML",
        "num_graphs": len(graphs),
        "num_edges_trainable": int(sum(len(g["edge_y"]) for g in graphs)),
        "classes": EDGE_LABELS,
        "history": history,
        "best_val_accuracy": best_acc,
        "best_epoch": best_epoch,
        "model_path": str(save_path_obj),
        "training_cache_note": "O modelo treinado classifica arestas entre hits. A trajetória GNN é reconstruída ligando ponto a ponto as arestas com maior score.",
    }
    history_path = save_path_obj.with_name(save_path_obj.stem + "_training_history.json")
    try:
        history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["history_path"] = str(history_path)
    except Exception:
        summary["history_path"] = None
    return summary


def load_model(model_path: str = "models/trackml_edge_gnn.pt", required_task: Optional[str] = None):
    torch, _, _ = _torch()
    checkpoint = torch.load(model_path, map_location="cpu")
    if required_task and checkpoint.get("task") != required_task:
        raise ValueError(
            "A memória/modelo salvo não é compatível com o modo full ATLAS global. "
            "Treine a GNN novamente para criar um checkpoint global."
        )
    model = build_model(
        input_dim=checkpoint.get("input_dim", 14),
        edge_dim=checkpoint.get("edge_dim", 5),
        hidden_dim=checkpoint.get("hidden_dim", 48),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _global_components_from_edges(graph: Dict[str, Any], true_prob: np.ndarray, threshold: float = 0.52, max_tracks: int = 20) -> List[Dict[str, Any]]:
    points = np.asarray(graph.get("points_cm"), dtype=np.float32)
    candidate = graph["candidate_edge_index"].T.astype(int).tolist()
    particle_ids = graph.get("particle_ids") or []
    adjacency: Dict[int, List[tuple]] = defaultdict(list)
    selected_edge_indices = []

    for eidx, (src, dst) in enumerate(candidate):
        score = float(true_prob[eidx]) if eidx < len(true_prob) else 0.0
        if score >= threshold:
            adjacency[int(src)].append((int(dst), score, int(eidx)))
            adjacency[int(dst)].append((int(src), score, int(eidx)))
            selected_edge_indices.append(int(eidx))

    if not selected_edge_indices:
        top = np.argsort(true_prob)[-min(80, len(true_prob)):].tolist()
        for eidx in top:
            if float(true_prob[eidx]) < 0.28:
                continue
            src, dst = candidate[int(eidx)]
            adjacency[int(src)].append((int(dst), float(true_prob[eidx]), int(eidx)))
            adjacency[int(dst)].append((int(src), float(true_prob[eidx]), int(eidx)))
            selected_edge_indices.append(int(eidx))

    visited = set()
    components = []
    for node in sorted(adjacency):
        if node in visited:
            continue
        q = deque([node])
        visited.add(node)
        nodes = []
        comp_edges = set()
        comp_scores = []
        while q:
            cur = q.popleft()
            nodes.append(cur)
            for nxt, score, eidx in adjacency.get(cur, []):
                comp_edges.add(int(eidx))
                comp_scores.append(float(score))
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        if len(nodes) >= 3:
            components.append({
                "nodes": sorted(nodes, key=lambda i: float(np.linalg.norm(points[int(i)]))),
                "edge_indices": sorted(comp_edges),
                "confidence": float(np.mean(comp_scores)) if comp_scores else 0.0,
            })

    components.sort(key=lambda c: (len(c["nodes"]) * max(c["confidence"], 0.01)), reverse=True)
    return components[:max_tracks]


def predict_global_graphs(
    graphs: List[Dict[str, Any]],
    model_path: str = "models/trackml_edge_gnn.pt",
    max_tracks: int = 20,
) -> Dict[str, Any]:
    torch, _, F = _torch()
    model = load_model(model_path, required_task=GLOBAL_TASK)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    objects: List[Dict[str, Any]] = []
    predictions: List[Dict[str, Any]] = []
    samples = []
    for graph_index, graph in enumerate(graphs):
        tg = arrays_to_torch_graph(graph, device)
        with torch.no_grad():
            logits = model([tg])[0]
            probs = F.softmax(logits, dim=1).cpu().numpy()
        true_prob = probs[:, 1]
        edge_y = graph["edge_y"].astype(np.int64)
        edge_pred = (true_prob >= 0.5).astype(np.int64)
        edge_acc = float((edge_pred == edge_y).mean()) if len(edge_y) else 0.0
        components = _global_components_from_edges(graph, true_prob, max_tracks=max_tracks)
        points = np.asarray(graph.get("points_cm"), dtype=np.float32)
        pids = graph.get("particle_ids") or []
        for comp_index, comp in enumerate(components):
            nodes = [int(i) for i in comp["nodes"] if int(i) < len(points)]
            if len(nodes) < 3:
                continue
            traj = points[nodes].astype(float).tolist()
            conf = float(comp.get("confidence", 0.0))
            grade = confidence_grade(conf)
            pid_votes = defaultdict(int)
            for node in nodes:
                if node < len(pids):
                    pid_votes[str(pids[node])] += 1
            dominant_pid = max(pid_votes.items(), key=lambda item: item[1])[0] if pid_votes else f"gnn-{graph_index}-{comp_index}"
            obj = {
                "type": "gnn_global_" + grade["key"],
                "color": grade["color"],
                "trajectory": traj,
                "reco": {
                    "particle_id": dominant_pid,
                    "tracker_hits": int(len(nodes)),
                    "source": "GNN full ATLAS global graph",
                    "event_index": int(graph.get("event_index", graph_index)),
                    "event_id": graph.get("event_id"),
                    "confidence_grade": grade["label"],
                    "global_graph_hits": int(graph.get("selected_hit_count", len(points))),
                    "raw_event_hits": int(graph.get("raw_hit_count", len(points))),
                },
            }
            pred = {
                "object_index": len(objects),
                "task": "full_atlas_global_edge_classification",
                "predicted_particle": "gnn_global_" + grade["key"],
                "predicted_label": grade["key"],
                "confidence": conf,
                "confidence_grade": grade["label"],
                "confidence_color": grade["color"],
                "edge_accuracy": edge_acc,
                "probabilities": {
                    "excelente_80_100": 1.0 if grade["key"] == "excelente" else 0.0,
                    "boa_60_79": 1.0 if grade["key"] == "boa" else 0.0,
                    "aceitavel_40_59": 1.0 if grade["key"] == "aceitavel" else 0.0,
                    "instavel_20_39": 1.0 if grade["key"] == "instavel" else 0.0,
                    "falha_0_19": 1.0 if grade["key"] == "falha" else 0.0,
                },
                "edge_scores": [float(true_prob[i]) for i in comp.get("edge_indices", [])[:240]],
                "edge_labels": [int(edge_y[i]) for i in comp.get("edge_indices", [])[:240] if i < len(edge_y)],
                "candidate_edges": graph["candidate_edge_index"].T.astype(int).tolist()[:900],
                "reconstructed_trajectory": traj,
                "path_indices": nodes,
                "selected_edge_indices": [int(i) for i in comp.get("edge_indices", [])],
                "truth_particle_id_majority": dominant_pid,
            }
            obj["ml_prediction"] = pred
            objects.append(obj)
            predictions.append(pred)
        samples.append(graph_training_sample(graph, true_prob))

    return {
        "objects": objects[:max_tracks],
        "predictions": predictions[:max_tracks],
        "samples": samples,
        "confidence_grades": CONFIDENCE_GRADES,
    }


def _reconstruct_path(points_cm: np.ndarray, candidate_edges: np.ndarray, true_prob: np.ndarray) -> dict:
    n = len(points_cm)
    by_src: Dict[int, List[tuple]] = {}
    for eidx, (src, dst) in enumerate(candidate_edges.T.tolist()):
        if dst <= src:
            continue
        by_src.setdefault(int(src), []).append((int(dst), float(true_prob[eidx]), int(eidx)))

    path = [0]
    selected_edge_indices = []
    current = 0
    visited = {0}
    while current < n - 1:
        candidates = [c for c in by_src.get(current, []) if c[0] not in visited]
        if not candidates:
            break
        # Preferimos arestas com maior score, mas com leve preferência por conexões locais.
        candidates.sort(key=lambda t: (t[1] - 0.025 * max(0, t[0] - current - 1)), reverse=True)
        nxt, score, eidx = candidates[0]
        if score < 0.35 and nxt != current + 1:
            # fallback físico: se a rede ficou insegura, tenta a próxima camada/hit.
            local = [c for c in candidates if c[0] == current + 1]
            if local:
                nxt, score, eidx = local[0]
            else:
                break
        path.append(nxt)
        selected_edge_indices.append(eidx)
        visited.add(nxt)
        current = nxt
        if len(path) > n + 2:
            break

    if len(path) < 2 and n >= 2:
        path = list(range(n))
        selected_edge_indices = []

    reco_pts = points_cm[path].astype(float).tolist()
    mean_conf = float(np.mean([true_prob[i] for i in selected_edge_indices])) if selected_edge_indices else float(np.mean(true_prob))
    return {
        "path_indices": [int(i) for i in path],
        "reconstructed_trajectory": reco_pts,
        "selected_edge_indices": [int(i) for i in selected_edge_indices],
        "mean_edge_score": mean_conf,
    }


def predict_objects(objects: List[Dict[str, Any]], model_path: str = "models/trackml_edge_gnn.pt") -> List[Dict[str, Any]]:
    torch, _, F = _torch()
    model = load_model(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    raw_graphs = []
    graph_positions = []
    results: List[Optional[Dict[str, Any]]] = [None] * len(objects)
    for idx, obj in enumerate(objects):
        graph = object_to_edge_graph_arrays(obj)
        if graph is None:
            results[idx] = {"object_index": idx, "error": "grafo de arestas inválido"}
        else:
            raw_graphs.append(graph)
            graph_positions.append(idx)

    if raw_graphs:
        batch = [arrays_to_torch_graph(g, device) for g in raw_graphs]
        with torch.no_grad():
            logits_list = model(batch)
        for local, (idx, graph, logits) in enumerate(zip(graph_positions, raw_graphs, logits_list)):
            probs = F.softmax(logits, dim=1).cpu().numpy()
            true_prob = probs[:, 1]
            edge_pred = (true_prob >= 0.5).astype(np.int64)
            edge_y = graph["edge_y"].astype(np.int64)
            edge_acc = float((edge_pred == edge_y).mean()) if len(edge_y) else 0.0
            path = _reconstruct_path(graph["points_cm"], graph["candidate_edge_index"], true_prob)
            confidence = float(path["mean_edge_score"])
            results[idx] = {
                "object_index": idx,
                "task": "edge_classification",
                "predicted_particle": "track_reconstructed" if confidence >= 0.5 else "track_unreliable",
                "predicted_label": 0 if confidence >= 0.5 else 1,
                "confidence": confidence,
                "edge_accuracy": edge_acc,
                "probabilities": {
                    "aresta_verdadeira_media": confidence,
                    "aresta_falsa_media": 1.0 - confidence,
                },
                "edge_scores": [float(v) for v in true_prob.tolist()],
                "edge_labels": [int(v) for v in edge_y.tolist()],
                "candidate_edges": graph["candidate_edge_index"].T.astype(int).tolist(),
                "reconstructed_trajectory": path["reconstructed_trajectory"],
                "path_indices": path["path_indices"],
                "selected_edge_indices": path["selected_edge_indices"],
            }
    return [r if r is not None else {"error": "sem resultado"} for r in results]
