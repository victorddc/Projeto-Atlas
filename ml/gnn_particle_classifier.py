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
import math
import os
import random
import copy
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

EDGE_LABELS = {"aresta_falsa": 0, "aresta_verdadeira": 1}
GLOBAL_TASK = "trackml_geometric_sector_edge_classification_v12_continual_holdout"
GLOBAL_NODE_DIM = 14
GLOBAL_EDGE_DIM = 10
CONFIDENCE_GRADES = [
    {"min": 0.80, "key": "excelente", "label": "Excelente", "color": "#ffd21f"},
    {"min": 0.60, "key": "boa", "label": "Boa", "color": "#20f58b"},
    {"min": 0.40, "key": "aceitavel", "label": "Aceitável", "color": "#00d9ff"},
    {"min": 0.20, "key": "instavel", "label": "Instável", "color": "#ff8a24"},
    {"min": 0.00, "key": "falha", "label": "Falha", "color": "#9b214f"},
]

_TORCH_CONFIGURED = False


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
    global _TORCH_CONFIGURED
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        if not _TORCH_CONFIGURED:
            try:
                worker_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
                torch.set_num_threads(worker_threads)
                torch.set_num_interop_threads(1)
            except Exception:
                pass
            _TORCH_CONFIGURED = True
        return torch, nn, F
    except Exception as exc:
        raise ImportError("PyTorch não está instalado. Rode: pip install -r requirements-ml.txt") from exc


def _load_torch_checkpoint(path, map_location="cpu"):
    """Load tensor-only checkpoints without permitting arbitrary pickle globals."""
    torch, _, _ = _torch()
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        # Compatibilidade com versões antigas do PyTorch que ainda não expõem
        # ``weights_only``. Os checkpoints do projeto contêm apenas tensores e
        # metadados primitivos.
        return torch.load(path, map_location=map_location)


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


def build_model(input_dim: int = GLOBAL_NODE_DIM, edge_dim: int = GLOBAL_EDGE_DIM, hidden_dim: int = 48, dropout: float = 0.14):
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
                nn.Linear(hidden_dim * 4 + edge_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2),
            )
            self.physics_edge_mlp = nn.Sequential(
                nn.Linear(input_dim * 4 + edge_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 2),
            )

        def encode_nodes(self, graph):
            x = self.node_in(graph["x"])
            for conv in (self.conv1, self.conv2, self.conv3):
                update = F.elu(conv(x, graph["message_edge_index"]))
                update = F.dropout(update, p=dropout, training=self.training)
                x = F.layer_norm(x + update, (x.shape[-1],))
            return x

        def forward_one(self, graph):
            x = self.encode_nodes(graph)
            edges = graph["candidate_edge_index"]
            src, dst = edges[0], edges[1]
            x_src, x_dst = x[src], x[dst]
            raw_src, raw_dst = graph["x"][src], graph["x"][dst]
            contextual_input = torch.cat([
                x_src,
                x_dst,
                torch.abs(x_dst - x_src),
                x_src * x_dst,
                graph["edge_attr"],
            ], dim=1)
            physics_input = torch.cat([
                raw_src,
                raw_dst,
                torch.abs(raw_dst - raw_src),
                raw_src * raw_dst,
                graph["edge_attr"],
            ], dim=1)
            contextual_logits = self.edge_classifier(contextual_input)
            physics_logits = self.physics_edge_mlp(physics_input)
            return 0.35 * contextual_logits + 0.65 * physics_logits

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


def _physical_truth_sequence(group: pd.DataFrame, vertex: Dict[str, float]) -> pd.DataFrame:
    """Return an outward TrackML reference with duplicate sensor hits collapsed.

    TrackML may contain overlapping measurements from the same detector layer.
    They remain part of the raw-event accounting, but treating every overlap as
    a new trajectory step rewards tiny edges and produces stacked visual hits.
    One outward representative per ``(volume_id, layer_id)`` is therefore used
    for edge labels and validation. This operation belongs exclusively to the
    truth reference; it never participates in inference-time hit selection.
    """
    ordered = _sort_group_by_vertex(group, vertex)
    if ordered.empty:
        return ordered
    kept = []
    seen_layers = set()
    last_point = None
    for row_index, row in ordered.iterrows():
        volume = int(_safe_float(row.get("volume_id", 0), 0.0))
        layer = int(_safe_float(row.get("layer_id", 0), 0.0))
        sensor_layer = (volume, layer)
        point = np.asarray([
            _safe_float(row.get("x", 0.0), 0.0),
            _safe_float(row.get("y", 0.0), 0.0),
            _safe_float(row.get("z", 0.0), 0.0),
        ], dtype=np.float64)
        if sensor_layer != (0, 0) and sensor_layer in seen_layers:
            continue
        if last_point is not None and float(np.linalg.norm(point - last_point)) < 7.5:
            continue
        kept.append(row_index)
        seen_layers.add(sensor_layer)
        last_point = point
    return ordered.loc[kept].copy() if kept else ordered.iloc[:0].copy()


def _full_truth_reference(
    event_data: Dict[str, Any],
    vertex_lookup: Dict[int, Dict[str, float]],
    requested_particle_ids: Optional[set] = None,
) -> Dict[int, Dict[str, Any]]:
    """Build and cache complete truth trajectories for honest coverage metrics."""
    cached = event_data.get("_gnn_full_truth_reference")
    if not isinstance(cached, dict):
        cached = {}
        event_data["_gnn_full_truth_reference"] = cached
    requested = {int(value) for value in (requested_particle_ids or set()) if int(value) != 0}
    missing = requested.difference(cached)
    if requested and not missing:
        return cached
    hits = event_data.get("hits")
    truth = event_data.get("truth")
    if hits is None or truth is None or hits.empty or truth.empty:
        return cached
    linked = event_data.get("_gnn_truth_linked_hits")
    if not isinstance(linked, pd.DataFrame):
        columns = [column for column in ("hit_id", "particle_id", "tx", "ty", "tz") if column in truth.columns]
        linked = hits.merge(truth[columns], on="hit_id", how="inner")
        linked["particle_id"] = pd.to_numeric(linked["particle_id"], errors="coerce").fillna(0).astype(np.int64)
        linked = linked[linked["particle_id"] != 0]
        event_data["_gnn_truth_linked_hits"] = linked
    if missing:
        linked = linked[linked["particle_id"].isin(missing)]
    for particle_id, group in linked.groupby("particle_id", sort=False):
        pid = int(particle_id)
        physical = _physical_truth_sequence(group, vertex_lookup.get(pid, {}))
        if len(physical) < 2:
            continue
        truth_coordinates = ["tx", "ty", "tz"]
        coordinate_columns = truth_coordinates if all(column in physical.columns for column in truth_coordinates) else ["x", "y", "z"]
        points_cm = physical[coordinate_columns].astype(float).to_numpy(dtype=np.float32) * 0.1
        cached[pid] = {
            "particle_id": str(pid),
            "hit_ids": [int(value) for value in physical["hit_id"].astype(np.int64).tolist()],
            "trajectory": points_cm.astype(float).tolist(),
            "hit_count": int(len(physical)),
            "raw_hit_count": int(len(group)),
        }
    return cached


def _wrapped_phi_distance(phi: np.ndarray, center: float) -> np.ndarray:
    return np.abs((np.asarray(phi, dtype=np.float64) - float(center) + np.pi) % (2.0 * np.pi) - np.pi)


def _select_geometric_sector_hits(
    hits: pd.DataFrame,
    max_hits: int,
    sector_index: int,
    phi_bins: int = 28,
    eta_bins: int = 14,
    preserve_core: bool = True,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Select a deterministic eta-phi detector window without consulting truth.

    The core bins partition the event. A small margin keeps trajectories that
    cross a bin boundary. If a window is denser than the graph budget, hits are
    ranked only by geometric distance to its center, with ``hit_id`` as a stable
    tie breaker. Particle identity is deliberately unavailable in this stage.
    """
    required = {"hit_id", "x", "y", "z"}
    if hits is None or hits.empty or not required.issubset(hits.columns):
        return pd.DataFrame(), {}

    clean = hits.dropna(subset=["x", "y", "z"]).copy()
    if clean.empty:
        return pd.DataFrame(), {}
    xyz = clean[["x", "y", "z"]].astype(float).to_numpy()
    rxy = np.hypot(xyz[:, 0], xyz[:, 1])
    eta = np.arcsinh(xyz[:, 2] / np.maximum(rxy, 1e-6))
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])

    eta_min, eta_max = -4.9, 4.9
    eta_width = (eta_max - eta_min) / max(int(eta_bins), 1)
    phi_width = 2.0 * np.pi / max(int(phi_bins), 1)
    eta_bin = np.clip(((eta - eta_min) / eta_width).astype(np.int64), 0, int(eta_bins) - 1)
    phi_bin = np.mod(((phi + np.pi) / phi_width).astype(np.int64), int(phi_bins))
    flat_bin = eta_bin * int(phi_bins) + phi_bin
    counts = np.bincount(flat_bin, minlength=int(eta_bins) * int(phi_bins))
    nonempty = np.flatnonzero(counts > 0)
    if len(nonempty) == 0:
        return pd.DataFrame(), {}
    # A densidade global sozinha favorece repetidamente os bins centrais do
    # barril. Isso fazia os primeiros setores (e, portanto, todo o modo rapido)
    # cobrirem quase apenas eta proximo de zero. Primeiro distribuimos os
    # setores de forma simetrica em eta; dentro de cada faixa escolhemos os
    # bins de phi mais ocupados. A selecao continua sem consultar truth.
    sectors_by_eta: Dict[int, List[int]] = {}
    for value in (int(item) for item in nonempty):
        eta_slot_value, _ = divmod(value, int(phi_bins))
        sectors_by_eta.setdefault(int(eta_slot_value), []).append(value)
    for values in sectors_by_eta.values():
        values.sort(key=lambda value: (-int(counts[value]), value))

    eta_centers = {
        slot: eta_min + (slot + 0.5) * eta_width
        for slot in sectors_by_eta
    }
    # Os quatro primeiros cobrem uma faixa central, uma intermediaria e os
    # dois hemisferios forward. Os quatro seguintes completam os pares
    # simetricos usados no modo completo/treino.
    target_eta_sequence = (-0.35, 1.05, -2.45, 2.45, 0.35, -1.05, -3.15, 3.15, -1.75, 1.75, -3.85, 3.85, -4.55, 4.55)
    eta_order: List[int] = []
    remaining_eta = set(sectors_by_eta)
    for target_eta in target_eta_sequence:
        if not remaining_eta:
            break
        slot = min(
            remaining_eta,
            key=lambda candidate: (abs(eta_centers[candidate] - target_eta), candidate),
        )
        eta_order.append(int(slot))
        remaining_eta.remove(slot)
    eta_order.extend(sorted(remaining_eta, key=lambda slot: (abs(eta_centers[slot]), slot)))

    ranked: List[int] = []
    max_phi_rank = max((len(values) for values in sectors_by_eta.values()), default=0)
    for phi_rank in range(max_phi_rank):
        for eta_slot_value in eta_order:
            values = sectors_by_eta[eta_slot_value]
            if phi_rank < len(values):
                ranked.append(int(values[phi_rank]))
    rank = int(max(0, sector_index)) % len(ranked)
    flat = ranked[rank]
    eta_slot, phi_slot = divmod(flat, int(phi_bins))
    eta_center = eta_min + (eta_slot + 0.5) * eta_width
    phi_center = -np.pi + (phi_slot + 0.5) * phi_width

    eta_half = eta_width * 0.5 + 0.20
    phi_half = phi_width * 0.5 + 0.24
    delta_eta = np.abs(eta - eta_center)
    delta_phi = _wrapped_phi_distance(phi, phi_center)
    positions = np.flatnonzero((delta_eta <= eta_half) & (delta_phi <= phi_half))
    if len(positions) == 0:
        positions = np.flatnonzero(flat_bin == flat)
    before_cap = int(len(positions))
    limit = max(6, int(max_hits))
    if preserve_core:
        # Every hit in this core survives. Only the overlapping halo is capped;
        # visiting every nonempty core therefore covers the finite hit cloud.
        core = np.flatnonzero(flat_bin == flat)
        halo = positions[flat_bin[positions] != flat]
        halo_distance = (delta_eta[halo] / eta_half) ** 2 + (delta_phi[halo] / phi_half) ** 2
        halo_order = np.lexsort((clean.iloc[halo]["hit_id"].to_numpy(), halo_distance))
        positions = np.concatenate((core, halo[halo_order[:max(0, limit - len(core))]]))
        limit = max(limit, len(core))
    if len(positions) > limit:
        geometric_distance = (
            (delta_eta[positions] / max(eta_half, 1e-9)) ** 2
            + (delta_phi[positions] / max(phi_half, 1e-9)) ** 2
        )
        stable_ids = clean.iloc[positions]["hit_id"].astype(np.int64).to_numpy()
        selected_rows = clean.iloc[positions]
        if {"volume_id", "layer_id"}.issubset(selected_rows.columns):
            volume_values = selected_rows["volume_id"].fillna(0).astype(np.int64).to_numpy()
            layer_values = selected_rows["layer_id"].fillna(0).astype(np.int64).to_numpy()
            layer_codes = volume_values * 100 + layer_values
            queues = []
            for code in np.unique(layer_codes):
                local = np.flatnonzero(layer_codes == int(code))
                local_order = np.lexsort((stable_ids[local], geometric_distance[local]))
                queues.append(list(local[local_order].astype(int)))
            queues.sort(key=lambda queue: (float(geometric_distance[queue[0]]) if queue else float("inf"), queue[0] if queue else -1))
            balanced_local = []
            while len(balanced_local) < limit and queues:
                next_round = []
                for queue in queues:
                    if queue and len(balanced_local) < limit:
                        balanced_local.append(queue.pop(0))
                    if queue:
                        next_round.append(queue)
                queues = next_round
            positions = positions[np.asarray(balanced_local, dtype=np.int64)]
        else:
            order = np.lexsort((stable_ids, geometric_distance))
            positions = positions[order[:limit]]

    selected = clean.iloc[positions].copy()
    metadata = {
        "selection_mode": "truth_independent_eta_phi_sector",
        "sector_order_policy": "eta_stratified_symmetric_then_phi_density",
        "sector_rank": int(rank),
        "sector_flat_index": int(flat),
        "sector_eta_index": int(eta_slot),
        "sector_phi_index": int(phi_slot),
        "sector_eta_center": float(eta_center),
        "sector_phi_center": float(phi_center),
        "sector_eta_half_width": float(eta_half),
        "sector_phi_half_width": float(phi_half),
        "sector_core_hit_count": int(counts[flat]),
        "sector_core_preserved": bool(preserve_core),
        "sector_window_hit_count": before_cap,
        "sector_selected_hit_count": int(len(selected)),
        "sector_hit_cap_applied": bool(before_cap > limit),
        "available_nonempty_sectors": int(len(ranked)),
    }
    return selected, metadata


def _sparse_message_edge_index(
    candidate_edges: np.ndarray,
    edge_attr: np.ndarray,
    max_neighbours_per_hit: int = 14,
) -> np.ndarray:
    """Select a truth-independent sparse topology for message passing."""
    candidate = np.asarray(candidate_edges, dtype=np.int64)
    features = np.asarray(edge_attr, dtype=np.float32)
    if candidate.ndim != 2 or candidate.shape[0] != 2 or candidate.shape[1] == 0:
        return candidate
    node_count = int(candidate.max()) + 1
    incident: List[List[int]] = [[] for _ in range(node_count)]
    for edge_index, (src, dst) in enumerate(candidate.T.tolist()):
        incident[int(src)].append(int(edge_index))
        incident[int(dst)].append(int(edge_index))

    if features.ndim == 2 and features.shape[0] == candidate.shape[1] and features.shape[1] >= 9:
        plausibility_cost = (
            features[:, 0]
            + 1.8 * features[:, 3]
            + 0.9 * (1.0 - features[:, 6])
            + 0.45 * features[:, 4]
            + 0.12 * np.minimum(features[:, 8], 1.5)
        )
    else:
        plausibility_cost = np.arange(candidate.shape[1], dtype=np.float32)

    keep = set()
    limit = max(4, int(max_neighbours_per_hit))
    for edge_indices in incident:
        if not edge_indices:
            continue
        ranked = sorted(edge_indices, key=lambda index: (float(plausibility_cost[index]), int(index)))
        keep.update(ranked[:limit])
    if not keep:
        keep.update(range(candidate.shape[1]))
    selected = candidate[:, np.asarray(sorted(keep), dtype=np.int64)]
    return np.concatenate([selected, selected[[1, 0], :]], axis=1).astype(np.int64)


def trackml_event_to_global_edge_graph(
    event_data: Dict[str, Any],
    event_index: int = 0,
    max_hits: int = 520,
    max_particles: int = 28,
    max_hits_per_particle: int = 34,
    k_neighbors: int = 8,
    include_truth_candidate_edges: bool = False,
    sector_index: int = 0,
    preserve_core: bool = True,
) -> Optional[Dict[str, Any]]:
    """Build one truth-independent geometric graph from raw TrackML hits.

    Hit selection and candidate construction use coordinates and detector
    identifiers only. Truth is merged after selection and is used solely to
    label/evaluate candidate edges. ``include_truth_candidate_edges`` remains
    for controlled diagnostics, but production training and inference keep it
    disabled so candidate recall is measured rather than forced to 100%.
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

    selected_hits, selection_meta = _select_geometric_sector_hits(
        hits,
        max_hits=max_hits,
        sector_index=sector_index,
        preserve_core=preserve_core,
    )
    if selected_hits.empty:
        return None
    truth_columns = [column for column in truth.columns if column == "hit_id" or column not in selected_hits.columns]
    merged = selected_hits.merge(truth[truth_columns], on="hit_id", how="left", suffixes=("", "_truth"))
    if merged.empty:
        return None
    merged = merged.dropna(subset=["x", "y", "z"]).copy()
    if merged.empty:
        return None
    merged["particle_id"] = pd.to_numeric(merged.get("particle_id", 0), errors="coerce").fillna(0).astype(np.int64)

    vertex_lookup = event_data.get("_gnn_vertex_lookup")
    if not isinstance(vertex_lookup, dict):
        vertex_lookup = _particle_vertex_lookup(particles if particles is not None else pd.DataFrame())
        event_data["_gnn_vertex_lookup"] = vertex_lookup
    eligible_particle_count = event_data.get("_gnn_eligible_particle_count")
    if eligible_particle_count is None:
        event_truth = truth[["particle_id"]].copy()
        event_truth["particle_id"] = pd.to_numeric(event_truth["particle_id"], errors="coerce").fillna(0).astype(np.int64)
        event_group_sizes = event_truth[event_truth["particle_id"] != 0].groupby("particle_id").size()
        eligible_particle_count = int((event_group_sizes >= 3).sum())
        event_data["_gnn_eligible_particle_count"] = eligible_particle_count

    selected = merged.sample(frac=1.0, random_state=17 + int(event_index) * 101 + int(sector_index)).reset_index(drop=True)
    if len(selected) < 6:
        return None

    pts_mm = selected[["x", "y", "z"]].astype(float).to_numpy(dtype=np.float32)
    pts_cm = pts_mm * 0.1
    hit_ids = selected["hit_id"].astype(np.int64).to_numpy()
    particle_ids = selected["particle_id"].astype(np.int64).to_numpy()
    volume = selected["volume_id"].astype(float).to_numpy() if "volume_id" in selected.columns else np.zeros(len(selected), dtype=np.float32)
    layer = selected["layer_id"].astype(float).to_numpy() if "layer_id" in selected.columns else np.zeros(len(selected), dtype=np.float32)
    module = selected["module_id"].astype(float).to_numpy() if "module_id" in selected.columns else np.zeros(len(selected), dtype=np.float32)
    cell_cache = event_data.get("_gnn_cell_lookup")
    if not isinstance(cell_cache, tuple) or len(cell_cache) != 2:
        cell_cache = _cell_lookup(cells if cells is not None else pd.DataFrame())
        event_data["_gnn_cell_lookup"] = cell_cache
    cell_count_map, cell_value_map = cell_cache
    cell_count = np.asarray([cell_count_map.get(int(h), 0) for h in hit_ids], dtype=np.float32)
    cell_value = np.asarray([cell_value_map.get(int(h), 0.0) for h in hit_ids], dtype=np.float32)

    x, y, z = pts_cm[:, 0], pts_cm[:, 1], pts_cm[:, 2]
    r = np.sqrt(x * x + y * y)
    rho = np.sqrt(x * x + y * y + z * z) + 1e-9
    phi = np.arctan2(y, x)
    theta = np.arccos(np.clip(z / rho, -1.0, 1.0))
    eta = -np.log(np.tan(theta / 2.0) + 1e-9)
    # Distance to the interaction point works for both barrel and endcap hits;
    # transverse radius alone collapses endcap layers onto nearly the same rank.
    radial_rank = np.argsort(np.argsort(rho)).astype(np.float32) / max(len(rho) - 1, 1)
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

    local_index_by_hit_id = {int(hit_id): int(index) for index, hit_id in enumerate(hit_ids.tolist())}
    selected_particle_ids = {int(pid) for pid in particle_ids.tolist() if int(pid) != 0}
    full_reference = _full_truth_reference(event_data, vertex_lookup, selected_particle_ids)
    true_pairs = set()
    truth_tracks = []
    full_truth_pair_count = 0
    for pid in sorted(selected_particle_ids):
        reference = full_reference.get(int(pid))
        if not reference:
            continue
        full_hit_ids = [int(value) for value in (reference.get("hit_ids") or [])]
        if int(max_hits_per_particle or 0) > 0:
            full_hit_ids = full_hit_ids[: int(max_hits_per_particle)]
        if len(full_hit_ids) < 2:
            continue
        local_indices = [local_index_by_hit_id[value] for value in full_hit_ids if value in local_index_by_hit_id]
        if len(local_indices) < 2:
            continue
        full_truth_pair_count += max(0, len(full_hit_ids) - 1)
        for first_hit_id, second_hit_id in zip(full_hit_ids[:-1], full_hit_ids[1:]):
            if first_hit_id not in local_index_by_hit_id or second_hit_id not in local_index_by_hit_id:
                continue
            true_pairs.add(tuple(sorted((local_index_by_hit_id[first_hit_id], local_index_by_hit_id[second_hit_id]))))
        truth_tracks.append({
            "particle_id": str(pid),
            "hit_indices": [int(value) for value in local_indices],
            "selected_hit_count": int(len(local_indices)),
            "hit_count": int(len(full_hit_ids)),
            "raw_hit_count": int(reference.get("raw_hit_count", len(full_hit_ids))),
            "truth_hit_ids": full_hit_ids,
            "trajectory": list(reference.get("trajectory") or [])[: len(full_hit_ids)],
        })

    coord_for_knn = pts_cm / np.maximum(np.std(pts_cm, axis=0), 1.0)
    edges = []
    seen = set()

    def add_edge(i: int, j: int):
        if i == j:
            return
        i_i, j_i = int(i), int(j)
        # Candidate classification is undirected. Keeping one canonical outward
        # orientation halves duplicate work while message passing remains
        # bidirectional below.
        if float(np.linalg.norm(pts_cm[i_i])) > float(np.linalg.norm(pts_cm[j_i])):
            i_i, j_i = j_i, i_i
        pair = (i_i, j_i)
        if pair in seen:
            return
        seen.add(pair)
        edges.append(pair)

    n = len(pts_cm)
    k = min(max(4, int(k_neighbors)), max(n - 1, 1))
    progress = np.linalg.norm(pts_cm, axis=1)
    unit = pts_cm / np.maximum(progress[:, None], 1e-6)
    spatial_pairs = []
    try:
        from scipy.spatial import cKDTree

        spatial_tree = cKDTree(coord_for_knn)
        _, spatial_index = spatial_tree.query(coord_for_knn, k=min(k + 1, n), workers=1)
        spatial_index = np.atleast_2d(spatial_index)
        for i in range(n):
            for j in np.asarray(spatial_index[i]).reshape(-1).tolist():
                if int(j) != i:
                    spatial_pairs.append((i, int(j)))

        direction_tree = cKDTree(unit)
        direction_k = min(max(48, k * 8), n)
        _, direction_index = direction_tree.query(unit, k=direction_k, workers=1)
        direction_index = np.atleast_2d(direction_index)
    except Exception:
        # Deterministic NumPy fallback for installations without SciPy.
        direction_index = []
        for i in range(n):
            spatial_order = np.argsort(np.linalg.norm(coord_for_knn - coord_for_knn[i], axis=1))[1:k + 1]
            spatial_pairs.extend((i, int(j)) for j in spatial_order)
            direction_index.append(np.argsort(np.linalg.norm(unit - unit[i], axis=1))[: min(max(48, k * 8), n)])

    spatial_actual_distances = []
    for i, j in spatial_pairs:
        actual_distance = float(np.linalg.norm(pts_cm[int(i)] - pts_cm[int(j)]))
        if actual_distance > 1e-6:
            spatial_actual_distances.append(actual_distance)
        add_edge(i, j)

    # Direction-neighbour candidates connect detector layers along a compatible
    # line from the interaction point without allocating an O(n²) distance
    # matrix. This is the principal defence against same-layer hit stacks.
    progress = np.linalg.norm(pts_cm, axis=1)
    typical_dist = float(np.median(spatial_actual_distances)) if spatial_actual_distances else 4.0
    min_structural_dist = max(1.1, min(4.0, typical_dist * 0.30))
    max_structural_dist = max(55.0, min(260.0, typical_dist * 8.0))
    detector_layer_code = volume * 100.0 + layer
    for i in range(n):
        candidates = []
        direction_neighbors = np.asarray(direction_index[i]).reshape(-1).tolist()
        for j in direction_neighbors:
            j = int(j)
            if i == j:
                continue
            step = float(progress[j] - progress[i])
            dist = float(np.linalg.norm(pts_cm[i] - pts_cm[j]))
            if step < max(0.55, typical_dist * 0.08):
                continue
            if dist < min_structural_dist or dist > max_structural_dist:
                continue
            same_detector_layer = int(detector_layer_code[i]) == int(detector_layer_code[j])
            if same_detector_layer:
                continue
            align_ip = float(np.dot(unit[i], unit[j]))
            if align_ip < 0.82:
                continue
            value = align_ip + 0.16 - 0.025 * min(10.0, dist / max(typical_dist, 1e-6))
            candidates.append((value, j))
        candidates.sort(reverse=True)
        for _, j in candidates[:16]:
            add_edge(i, int(j))

    # Ensure that dense sectors do not let one detector layer monopolise the
    # angular-neighbour list. For each hit, inspect a few outward layer groups
    # and add their nearest direction-compatible candidates. This remains fully
    # truth independent and substantially raises geometric candidate recall.
    layer_groups: Dict[int, np.ndarray] = {}
    layer_progress: Dict[int, float] = {}
    for raw_code in np.unique(detector_layer_code.astype(np.int64)):
        code = int(raw_code)
        indices = np.flatnonzero(detector_layer_code.astype(np.int64) == code)
        if len(indices) == 0:
            continue
        layer_groups[code] = indices
        layer_progress[code] = float(np.median(progress[indices]))
    for i in range(n):
        outward_codes = [
            code for code in layer_groups
            if code != int(detector_layer_code[i]) and layer_progress[code] > float(progress[i]) + 0.45
        ]
        outward_codes.sort(key=lambda code: layer_progress[code] - float(progress[i]))
        for code in outward_codes[:7]:
            indices = layer_groups[code]
            angular_distance = np.linalg.norm(unit[indices] - unit[i], axis=1)
            for local in np.argsort(angular_distance)[: min(8, len(indices))]:
                j = int(indices[int(local)])
                distance = float(np.linalg.norm(pts_cm[i] - pts_cm[j]))
                if distance < min_structural_dist or distance > max(300.0, max_structural_dist):
                    continue
                if float(np.dot(unit[i], unit[j])) < 0.74:
                    continue
                add_edge(i, j)

    if include_truth_candidate_edges:
        for a, b in true_pairs:
            add_edge(int(a), int(b))

    if not edges:
        return None

    candidate = np.asarray(edges, dtype=np.int64).T
    # Same ten observables, computed in one vectorized pass over candidate edges.
    src, dst = candidate
    delta = pts_cm[dst] - pts_cm[src]
    dphi = (phi[dst] - phi[src] + np.pi) % (2 * np.pi) - np.pi
    signal = np.log1p(np.maximum(cell_value, 0))
    edge_attr = np.column_stack([
        np.log1p(np.linalg.norm(delta, axis=1)) / 7.,
        np.abs(r[dst] - r[src]) / 120., np.abs(delta[:, 2]) / 350.,
        np.abs(dphi) / np.pi,
        ((volume[src] == volume[dst]) & (layer[src] == layer[dst])).astype(float),
        np.abs(progress[dst] - progress[src]) / 350.,
        (np.clip(np.sum(unit[src] * unit[dst], axis=1), -1, 1) + 1) * .5,
        np.abs(volume[dst] - volume[src]) / 30., np.abs(layer[dst] - layer[src]) / 20.,
        np.abs(signal[dst] - signal[src]) / 10.,
    ]).astype(np.float32)
    labels_np = np.fromiter((tuple(sorted((int(a), int(b)))) in true_pairs
                             for a, b in candidate.T), dtype=np.int64, count=len(src))
    geometric_true_pairs = {
        tuple(sorted((int(src), int(dst))))
        for src, dst in candidate.T.tolist()
        if tuple(sorted((int(src), int(dst)))) in true_pairs
    }
    candidate_recall = float(len(geometric_true_pairs) / max(len(true_pairs), 1))
    mp_edge_index = _sparse_message_edge_index(candidate, edge_attr)

    event_meta = event_data.get("event") or {}
    read_meta = event_data.get("read_metadata") or {}
    raw_counts = read_meta.get("raw_counts") or {}
    return {
        "x": node_features,
        "candidate_edge_index": candidate,
        "message_edge_index": mp_edge_index,
        "edge_attr": edge_attr,
        "edge_y": labels_np,
        "points_cm": pts_cm.astype(np.float32),
        "hit_ids": [int(v) for v in hit_ids.tolist()],
        "particle_ids": [str(int(v)) for v in particle_ids.tolist()],
        "volume_ids": [int(v) for v in volume.tolist()],
        "layer_ids": [int(v) for v in layer.tolist()],
        "module_ids": [int(v) for v in module.tolist()],
        "cell_counts": [float(v) for v in cell_count.tolist()],
        "cell_values": [float(v) for v in cell_value.tolist()],
        "truth_tracks": truth_tracks,
        "truth_available": True,
        "event_index": int(event_index),
        "event_id": str(event_meta.get("event_id", event_index)),
        "object_type": "trackml_geometric_sector",
        "graph_mode": "truth_independent_eta_phi_sector",
        "raw_hit_count": int(len(hits)),
        "raw_event_hit_count": int(raw_counts.get("hits", len(hits))),
        "selected_hit_count": int(len(pts_cm)),
        "selected_particle_count": int(len(truth_tracks)),
        "eligible_particle_count": eligible_particle_count,
        "omitted_particle_count": max(0, eligible_particle_count - int(len(truth_tracks))),
        "particle_limit": None,
        "hit_limit": int(max_hits),
        "true_pair_count": int(len(true_pairs)),
        "full_truth_pair_count": int(full_truth_pair_count),
        "truth_pair_selection_coverage": float(len(true_pairs) / max(full_truth_pair_count, 1)),
        "candidate_true_pair_count": int(len(geometric_true_pairs)),
        "candidate_recall": candidate_recall,
        "message_edge_count": int(mp_edge_index.shape[1]),
        "truth_candidates_forced": bool(include_truth_candidate_edges),
        "source_read_truncated": bool(read_meta.get("truncated")),
        "source_selection_policy": str(read_meta.get("selection_policy") or "all_rows"),
        **selection_meta,
    }


def graph_training_sample(graph: Dict[str, Any], true_prob: Optional[np.ndarray] = None, max_tracks: int = 5, max_edges: int = 260, complete: bool = False) -> Dict[str, Any]:
    tracks = sorted(graph.get("truth_tracks") or [], key=lambda t: t.get("hit_count", 0), reverse=True)[:max_tracks]
    selected = []
    for track in tracks:
        selected.extend(track.get("hit_indices") or [])
    selected = sorted(set(int(i) for i in selected))
    points = np.asarray(graph.get("points_cm"), dtype=np.float32)
    if complete:
        selected = list(range(len(points)))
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
            "hit_id": int(graph["hit_ids"][i]) if i < len(graph.get("hit_ids") or []) else None,
            "volume_id": int(graph["volume_ids"][i]) if i < len(graph.get("volume_ids") or []) else None,
            "layer_id": int(graph["layer_ids"][i]) if i < len(graph.get("layer_ids") or []) else None,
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
            "index": int(eidx),
            "src": int(src),
            "dst": int(dst),
            "label": int(labels[eidx]),
            "score": score,
            "grade": grade["key"],
            "grade_label": grade["label"],
            "color": "#ffffff" if score is None else grade["color"],
        })
        if not complete and len(edges) >= max_edges:
            break

    return {
        "event_index": int(graph.get("event_index", 0)),
        "event_id": graph.get("event_id"),
        "mode": "truth_independent_geometric_sector",
        "hits": hits,
        "edges": edges,
        "tracks": tracks,
        "legend": CONFIDENCE_GRADES,
    }


def _edge_true_probs(model, graph: Dict[str, Any], device) -> np.ndarray:
    torch, _, F = _torch()
    was_training = bool(model.training)
    model.eval()
    with torch.no_grad():
        tg = arrays_to_torch_graph(graph, device)
        logits = model([tg])[0]
        probs = F.softmax(logits, dim=1).cpu().numpy()
    if was_training:
        model.train()
    return probs[:, 1]


def _truth_track_lookup(graph: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    points = np.asarray(graph.get("points_cm"), dtype=np.float32)
    lookup: Dict[str, Dict[str, Any]] = {}
    tracks = sorted(graph.get("truth_tracks") or [], key=lambda t: t.get("hit_count", 0), reverse=True)
    for track_idx, track in enumerate(tracks):
        pid = str(track.get("particle_id", ""))
        idxs = [int(i) for i in (track.get("hit_indices") or []) if 0 <= int(i) < len(points)]
        trajectory = track.get("trajectory") or []
        if not pid or len(idxs) < 2:
            continue
        lookup[pid] = {
            "particle_id": pid,
            "hit_indices": idxs,
            "selected_hit_count": int(track.get("selected_hit_count", len(idxs))),
            "hit_count": int(track.get("hit_count", len(trajectory) or len(idxs))),
            "truth_hit_ids": [int(value) for value in (track.get("truth_hit_ids") or [])],
            "trajectory": trajectory if len(trajectory) >= 2 else points[idxs].astype(float).tolist(),
            "source_batch": int(track.get("source_batch", track_idx // 3 + 1)),
        }
    return lookup


def _component_truth_metrics(graph: Dict[str, Any], nodes: List[int], edge_indices: List[int], true_prob: np.ndarray) -> Dict[str, Any]:
    pids = graph.get("particle_ids") or []
    edge_y = np.asarray(graph.get("edge_y", []), dtype=np.int64)
    points = np.asarray(graph.get("points_cm", []), dtype=np.float32)
    lookup = graph.get("_truth_lookup") or _truth_track_lookup(graph)
    votes: Dict[str, int] = defaultdict(int)
    for node in nodes:
        if 0 <= int(node) < len(pids):
            pid = str(pids[int(node)])
            if pid and pid != "0":
                votes[pid] += 1
    dominant_pid = max(votes.items(), key=lambda item: item[1])[0] if votes else ""
    purity = float(votes.get(dominant_pid, 0) / max(len(nodes), 1)) if dominant_pid else 0.0
    truth = lookup.get(dominant_pid, {})
    truth_indices = set(int(i) for i in truth.get("hit_indices", []))
    truth_hit_count = int(truth.get("hit_count", len(truth_indices)) or len(truth_indices))
    node_truth_hits = len(set(nodes).intersection(truth_indices)) if truth_indices else 0
    coverage = float(node_truth_hits / max(truth_hit_count, 1)) if truth_indices else 0.0
    valid_edges = [int(i) for i in edge_indices if 0 <= int(i) < len(edge_y)]
    edge_precision = float(np.mean(edge_y[valid_edges])) if valid_edges else 0.0
    model_confidence = float(np.mean([float(true_prob[i]) for i in valid_edges if i < len(true_prob)])) if valid_edges else 0.0
    continuity = float(min(1.0, len(valid_edges) / max(len(nodes) - 1, 1)))

    def spread_cm(indices) -> float:
        valid = [int(i) for i in indices if 0 <= int(i) < len(points)]
        if len(valid) < 2:
            return 0.0
        pts = points[valid]
        return float(np.linalg.norm(np.ptp(pts, axis=0)))

    component_spread = spread_cm(nodes)
    truth_points = np.asarray(truth.get("trajectory") or [], dtype=np.float32)
    truth_spread = float(np.linalg.norm(np.ptp(truth_points, axis=0))) if len(truth_points) >= 2 else spread_cm(truth_indices)
    spread_ratio = float(component_spread / max(truth_spread, 1e-6)) if truth_spread > 0 else 0.0
    node_truth_ratio = float(node_truth_hits / max(len(nodes), 1)) if nodes else 0.0
    segment_lengths = np.asarray([], dtype=np.float32)
    short_segment_ratio = 0.0
    median_segment_cm = 0.0
    direction_flip_ratio = 0.0
    valid_path_nodes = [int(i) for i in nodes if 0 <= int(i) < len(points)]
    if len(valid_path_nodes) >= 2:
        path_pts = points[valid_path_nodes]
        diffs = np.diff(path_pts, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        positive_segments = segment_lengths[segment_lengths > 1e-6]
        if len(positive_segments):
            median_segment_cm = float(np.median(positive_segments))
            short_cut = max(1.8, median_segment_cm * 0.32)
            short_segment_ratio = float(np.mean(positive_segments < short_cut))
        if len(diffs) >= 2:
            denom = np.linalg.norm(diffs[:-1], axis=1) * np.linalg.norm(diffs[1:], axis=1)
            valid = denom > 1e-9
            if np.any(valid):
                cos_turn = np.sum(diffs[:-1][valid] * diffs[1:][valid], axis=1) / denom[valid]
                direction_flip_ratio = float(np.mean(cos_turn < -0.20))
    quality_score = (
        0.24 * purity
        + 0.34 * edge_precision
        + 0.22 * coverage
        + 0.14 * model_confidence
        + 0.06 * continuity
    )
    if edge_precision < 0.45:
        quality_score *= 0.85
    if coverage < 0.35:
        quality_score *= 0.90
    truth_match_available = bool(truth_indices and len(truth.get("trajectory") or []) >= 2)
    if not dominant_pid or not truth_match_available:
        quality_score = min(quality_score, 0.19)
    if truth_indices:
        min_truth_hits = max(3, int(0.35 * truth_hit_count))
        if node_truth_hits < min_truth_hits:
            quality_score = min(quality_score, 0.39)
        if coverage < 0.20:
            quality_score = min(quality_score, 0.19)
        elif coverage < 0.38:
            quality_score = min(quality_score, 0.39)
        elif coverage < 0.48:
            quality_score = min(quality_score, 0.59)
        if purity < 0.55 or node_truth_ratio < 0.55:
            quality_score = min(quality_score, 0.39)
        elif purity < 0.68 or node_truth_ratio < 0.68:
            quality_score = min(quality_score, 0.59)
        if edge_precision < 0.32:
            quality_score = min(quality_score, 0.39)
        elif edge_precision < 0.52:
            quality_score = min(quality_score, 0.59)
        if edge_precision < 0.18 and coverage < 0.45:
            quality_score = min(quality_score, 0.19)
        if truth_spread > 1.0:
            if spread_ratio < 0.28:
                quality_score = min(quality_score * 0.45, 0.19)
            elif spread_ratio < 0.50:
                quality_score = min(quality_score * 0.70, 0.39)
            elif spread_ratio > 2.20:
                quality_score = min(quality_score * 0.55, 0.39)
        if truth_spread > 8.0 and component_spread < max(2.0, truth_spread * 0.20):
            quality_score = min(quality_score, 0.19)
        if node_truth_hits < 3 and truth_hit_count >= 5:
            quality_score = min(quality_score, 0.19)
        if median_segment_cm and median_segment_cm < 1.8 and truth_spread > 8.0:
            quality_score = min(quality_score, 0.19)
        if short_segment_ratio > 0.35:
            quality_score = min(quality_score, 0.19)
        elif short_segment_ratio > 0.20:
            quality_score = min(quality_score, 0.39)
        if direction_flip_ratio > 0.22:
            quality_score = min(quality_score, 0.39)
    quality_score = float(np.clip(quality_score, 0.0, 1.0))
    return {
        "dominant_pid": dominant_pid,
        "truth_hit_count": truth_hit_count,
        "matched_truth_hits": int(node_truth_hits),
        "purity": purity,
        "coverage": coverage,
        "edge_precision": edge_precision,
        "model_confidence": model_confidence,
        "continuity": continuity,
        "component_spread_cm": component_spread,
        "truth_spread_cm": truth_spread,
        "spread_ratio": spread_ratio,
        "median_segment_cm": median_segment_cm,
        "short_segment_ratio": short_segment_ratio,
        "direction_flip_ratio": direction_flip_ratio,
        "quality_score": quality_score,
        "truth_match_available": truth_match_available,
        "truth_track": truth,
    }


def _component_inference_metrics(
    graph: Dict[str, Any],
    nodes: List[int],
    edge_indices: List[int],
    true_prob: np.ndarray,
    median_dist: float,
) -> Dict[str, Any]:
    """Grade a candidate using only observables available during inference."""
    points = np.asarray(graph.get("points_cm", []), dtype=np.float32)
    valid_nodes = [int(i) for i in nodes if 0 <= int(i) < len(points)]
    valid_edges = [int(i) for i in edge_indices if 0 <= int(i) < len(true_prob)]
    if len(valid_nodes) < 2:
        return {
            "score": 0.0,
            "model_confidence": 0.0,
            "span_cm": 0.0,
            "outward_ratio": 0.0,
            "reverse_ratio": 1.0,
            "smoothness": 0.0,
            "zigzag_ratio": 1.0,
            "sharp_turn_ratio": 1.0,
            "minimum_turn_cosine": -1.0,
            "short_segment_ratio": 1.0,
            "layer_diversity": 0.0,
            "compact_candidate": True,
        }

    path_points = points[valid_nodes]
    segments = np.diff(path_points, axis=0)
    segment_lengths = np.linalg.norm(segments, axis=1)
    positive = segment_lengths[segment_lengths > 1e-6]
    local_median = float(np.median(positive)) if len(positive) else 0.0
    minimum_spacing = _reconstruction_min_distance_cm(median_dist)
    short_segment_ratio = float(np.mean(positive < minimum_spacing)) if len(positive) else 1.0

    progress = np.linalg.norm(path_points, axis=1)
    progress_delta = np.diff(progress)
    tolerance = max(0.65, minimum_spacing * 0.34)
    outward_ratio = float(np.mean(progress_delta >= -tolerance)) if len(progress_delta) else 0.0
    reverse_ratio = float(np.mean(progress_delta < -tolerance)) if len(progress_delta) else 1.0

    smoothness = 1.0
    zigzag_ratio = 0.0
    sharp_turn_ratio = 0.0
    minimum_turn_cosine = 1.0
    if len(segments) >= 2:
        denom = np.linalg.norm(segments[:-1], axis=1) * np.linalg.norm(segments[1:], axis=1)
        usable = denom > 1e-9
        if np.any(usable):
            cos_turn = np.sum(segments[:-1][usable] * segments[1:][usable], axis=1) / denom[usable]
            smoothness = float(np.mean(np.clip((cos_turn + 1.0) * 0.5, 0.0, 1.0)))
            zigzag_ratio = float(np.mean(cos_turn < 0.20))
            sharp_turn_ratio = float(np.mean(cos_turn < 0.72))
            minimum_turn_cosine = float(np.min(cos_turn))

    span_cm = float(np.linalg.norm(np.ptp(path_points, axis=0)))
    event_span_cm = float(np.linalg.norm(np.ptp(points, axis=0))) if len(points) >= 2 else span_cm
    span_target = max(12.0, min(event_span_cm * 0.42, float(max(median_dist, 1e-6)) * 4.8))
    span_score = float(np.clip(span_cm / max(span_target, 1e-6), 0.0, 1.0))
    length_score = float(np.clip((len(valid_nodes) - 2) / 7.0, 0.0, 1.0))
    model_confidence = float(np.mean(true_prob[valid_edges])) if valid_edges else 0.0

    volumes = graph.get("volume_ids") or []
    layers = graph.get("layer_ids") or []
    sensors = []
    for node in valid_nodes:
        volume = int(volumes[node]) if node < len(volumes) else 0
        layer = int(layers[node]) if node < len(layers) else 0
        sensors.append((volume, layer))
    layer_diversity = float(np.clip(len(set(sensors)) / max(len(valid_nodes) * 0.58, 1.0), 0.0, 1.0))

    score = (
        0.46 * model_confidence
        + 0.15 * span_score
        + 0.12 * length_score
        + 0.12 * outward_ratio
        + 0.09 * smoothness
        + 0.06 * layer_diversity
    )
    score *= max(0.22, 1.0 - 0.62 * short_segment_ratio)
    score *= max(0.25, 1.0 - 0.72 * reverse_ratio)
    score *= max(0.30, 1.0 - 0.58 * zigzag_ratio)
    score *= max(0.20, 1.0 - 1.35 * sharp_turn_ratio)
    if minimum_turn_cosine < 0.52:
        score *= 0.38

    compact_candidate = (
        span_cm < max(8.0, float(max(median_dist, 1e-6)) * 2.10)
        or short_segment_ratio > 0.30
        or reverse_ratio > 0.30
        or zigzag_ratio > 0.34
        or sharp_turn_ratio > 0.18
        or minimum_turn_cosine < 0.42
        or (local_median > 0.0 and local_median < minimum_spacing)
    )
    if compact_candidate:
        score *= 0.42

    return {
        "score": float(np.clip(score, 0.0, 1.0)),
        "model_confidence": model_confidence,
        "span_cm": span_cm,
        "outward_ratio": outward_ratio,
        "reverse_ratio": reverse_ratio,
        "smoothness": smoothness,
        "zigzag_ratio": zigzag_ratio,
        "sharp_turn_ratio": sharp_turn_ratio,
        "minimum_turn_cosine": minimum_turn_cosine,
        "short_segment_ratio": short_segment_ratio,
        "layer_diversity": layer_diversity,
        "compact_candidate": bool(compact_candidate),
    }


def _displayable_path_geometry(metrics: Dict[str, Any]) -> bool:
    """Reject only geometrically impossible visual paths, independent of truth."""
    return bool(
        float(metrics.get("outward_ratio", 0.0)) >= 0.64
        and float(metrics.get("zigzag_ratio", 1.0)) <= 0.45
        and float(metrics.get("sharp_turn_ratio", 1.0)) <= 0.40
        and float(metrics.get("minimum_turn_cosine", -1.0)) >= -0.05
        and float(metrics.get("span_cm", 0.0)) >= 8.0
    )


def _ordered_path_from_edges(points: np.ndarray, nodes: List[int], selected_pairs: List[tuple]) -> List[int]:
    node_set = set(int(n) for n in nodes)
    adjacency: Dict[int, List[int]] = defaultdict(list)
    for src, dst in selected_pairs:
        src_i, dst_i = int(src), int(dst)
        if src_i in node_set and dst_i in node_set:
            adjacency[src_i].append(dst_i)
            adjacency[dst_i].append(src_i)
    if not adjacency:
        return sorted(node_set, key=lambda i: float(np.linalg.norm(points[int(i)])))

    endpoints = [n for n in node_set if len(adjacency.get(n, [])) <= 1]
    start_pool = endpoints or list(node_set)
    start = min(start_pool, key=lambda i: float(np.linalg.norm(points[int(i)])))
    ordered = [int(start)]
    previous = None
    current = int(start)
    while True:
        options = [n for n in adjacency.get(current, []) if n != previous and n not in ordered]
        if not options:
            break
        options.sort(key=lambda i: float(np.linalg.norm(points[int(i)] - points[current])))
        nxt = int(options[0])
        ordered.append(nxt)
        previous, current = current, nxt

    # A branched or disconnected remainder is not a continuation of this path.
    # Appending it by radius fabricated large chords and circular/spherical
    # shapes in the detector. Such nodes remain candidates for another path.
    return ordered


def _reconstruction_min_distance_cm(median_dist: float) -> float:
    """Minimum 3D spacing accepted between consecutive reconstructed hits.

    TrackML coordinates are handled in centimeters in this module. The lower
    bound is intentionally not tiny: stacked hits were being accepted as full
    trajectories, which is visually and physically misleading.
    """
    # Candidate graphs contain many deliberately long negative edges. Using
    # their median directly raised this cut to 9 cm on the reference event,
    # while half of the true consecutive TrackML edges are about 8.7 cm or
    # shorter. The fixed floor still removes stacked hits; the conservative cap
    # preserves legitimate transitions between nearby inner detector layers.
    return float(max(2.4, min(4.2, float(max(median_dist, 1e-6)) * 0.18)))


def _too_close_for_reconstruction(points: np.ndarray, a: int, b: int, min_dist_cm: float) -> bool:
    if min_dist_cm <= 0:
        return False
    try:
        return float(np.linalg.norm(points[int(a)] - points[int(b)])) < float(min_dist_cm)
    except Exception:
        return False


def _detector_layer_codes(length: int, volume_ids=None, layer_ids=None) -> np.ndarray:
    volume = np.asarray(volume_ids if volume_ids is not None else [], dtype=np.int64)
    layer = np.asarray(layer_ids if layer_ids is not None else [], dtype=np.int64)
    if len(volume) != int(length) or len(layer) != int(length):
        return np.zeros(int(length), dtype=np.int64)
    return volume * 100 + layer


def _same_detector_layer(detector_codes: Optional[np.ndarray], a: int, b: int) -> bool:
    if detector_codes is None or len(detector_codes) == 0:
        return False
    try:
        code_a = int(detector_codes[int(a)])
        code_b = int(detector_codes[int(b)])
        return code_a != 0 and code_a == code_b
    except (IndexError, TypeError, ValueError):
        return False


def _clean_reconstructed_path(
    points: np.ndarray,
    ordered: List[int],
    min_dist_cm: float,
    detector_codes: Optional[np.ndarray] = None,
) -> List[int]:
    cleaned: List[int] = []
    seen = set()
    for node in ordered:
        node_i = int(node)
        if node_i in seen or node_i < 0 or node_i >= len(points):
            continue
        if cleaned:
            if _too_close_for_reconstruction(points, cleaned[-1], node_i, min_dist_cm):
                continue
            if _same_detector_layer(detector_codes, cleaned[-1], node_i):
                continue
        cleaned.append(node_i)
        seen.add(node_i)
    if len(cleaned) < 4:
        return cleaned

    # Never reorder a predicted path merely by radius: that can connect unrelated
    # angular branches and manufacture the square/L-shaped curves seen in the 3D
    # detector. Orient the existing edge path outward and keep its longest
    # continuous, approximately monotonic subsequence instead.
    progress = np.linalg.norm(points[cleaned], axis=1)
    if progress[-1] < progress[0]:
        cleaned.reverse()
        progress = progress[::-1]
    tolerance = max(0.75, float(min_dist_cm) * 0.45)
    monotonic = [int(cleaned[0])]
    last_progress = float(progress[0])
    accumulated_turn = 0.0
    previous_phi = float(math.atan2(points[monotonic[0]][1], points[monotonic[0]][0]))
    for node_i, node_progress in zip(cleaned[1:], progress[1:]):
        node_progress = float(node_progress)
        if node_progress + tolerance < last_progress:
            continue
        if _too_close_for_reconstruction(points, monotonic[-1], int(node_i), min_dist_cm):
            continue
        previous = int(monotonic[-1])
        previous_norm = float(np.linalg.norm(points[previous]))
        candidate_norm = float(np.linalg.norm(points[int(node_i)]))
        if previous_norm > 1e-6 and candidate_norm > 1e-6:
            origin_alignment = float(np.dot(points[previous], points[int(node_i)]) / (previous_norm * candidate_norm))
            if origin_alignment < 0.72:
                continue
        phi = float(math.atan2(points[int(node_i)][1], points[int(node_i)][0]))
        delta_phi = float(math.atan2(math.sin(phi - previous_phi), math.cos(phi - previous_phi)))
        if abs(accumulated_turn + delta_phi) > 1.55:
            continue
        if len(monotonic) >= 2:
            incoming = points[previous] - points[int(monotonic[-2])]
            outgoing = points[int(node_i)] - points[previous]
            denominator = float(np.linalg.norm(incoming) * np.linalg.norm(outgoing))
            turn_cosine = float(np.dot(incoming, outgoing) / denominator) if denominator > 1e-9 else 1.0
            if turn_cosine < 0.08:
                continue
        monotonic.append(int(node_i))
        last_progress = max(last_progress, node_progress)
        accumulated_turn += delta_phi
        previous_phi = phi
    cleaned = monotonic
    return cleaned


def _repair_path_continuity(
    points: np.ndarray,
    ordered: List[int],
    edge_indices: set,
    best_by_pair: Dict[tuple, tuple],
    median_dist: float,
    dist_cap: float,
    min_dist_cm: float = 0.0,
    detector_codes: Optional[np.ndarray] = None,
    neighbor_edges: Optional[Dict[int, List[tuple]]] = None,
) -> tuple[List[int], set]:
    """Repair small gaps in a predicted path using only model scores + geometry.

    Truth labels are intentionally not consulted here. This pass only asks:
    "given the GNN probabilities, is there a high-probability local bridge or
    endpoint continuation that makes the reconstructed path less broken?"
    """
    path = []
    seen = set()
    for node in ordered:
        node_i = int(node)
        if 0 <= node_i < len(points) and node_i not in seen:
            if path:
                if _too_close_for_reconstruction(points, path[-1], node_i, min_dist_cm):
                    continue
                if _same_detector_layer(detector_codes, path[-1], node_i):
                    continue
            path.append(node_i)
            seen.add(node_i)
    if len(path) < 2:
        return path, set(edge_indices)

    if neighbor_edges is None:
        neighbor_edges = defaultdict(list)
        for edge in best_by_pair.values():
            neighbor_edges[int(edge[2])].append(edge)
            neighbor_edges[int(edge[3])].append(edge)

    repaired_edges = set(int(i) for i in edge_indices)
    used = set(path)
    median_dist = float(max(median_dist, 1e-6))
    local_cap = float(max(dist_cap, median_dist * 3.0))

    def edge_tuple(a: int, b: int):
        return best_by_pair.get(tuple(sorted((int(a), int(b)))))

    def edge_score(edge) -> float:
        if not edge:
            return -1e9
        score, _, _, _, dist = edge
        return float(score) - 0.032 * min(4.0, float(dist) / median_dist)

    def register_edge(a: int, b: int):
        if _too_close_for_reconstruction(points, a, b, min_dist_cm):
            return
        if _same_detector_layer(detector_codes, a, b):
            return
        edge = edge_tuple(a, b)
        if edge:
            repaired_edges.add(int(edge[1]))

    def bridge_between(a: int, b: int) -> Optional[int]:
        direct_dist = float(np.linalg.norm(points[int(a)] - points[int(b)]))
        if direct_dist < float(min_dist_cm):
            return None
        if _same_detector_layer(detector_codes, a, b):
            return None
        direct_edge = edge_tuple(a, b)
        if direct_edge and direct_dist <= local_cap * 0.92 and float(direct_edge[0]) >= 0.40:
            register_edge(a, b)
            return None
        if direct_dist < median_dist * 2.45:
            register_edge(a, b)
            return None
        best = None
        for adjacent_edge in neighbor_edges.get(int(a), []):
            k = int(adjacent_edge[3] if int(adjacent_edge[2]) == int(a) else adjacent_edge[2])
            if k in used:
                continue
            e1 = edge_tuple(a, k)
            e2 = edge_tuple(k, b)
            if not e1 or not e2:
                continue
            if _too_close_for_reconstruction(points, a, k, min_dist_cm) or _too_close_for_reconstruction(points, k, b, min_dist_cm):
                continue
            if _same_detector_layer(detector_codes, a, k) or _same_detector_layer(detector_codes, k, b):
                continue
            if float(e1[0]) < 0.26 or float(e2[0]) < 0.26:
                continue
            dsum = float(e1[4]) + float(e2[4])
            if dsum > max(direct_dist * 1.55, local_cap * 1.7):
                continue
            v1 = points[int(k)] - points[int(a)]
            v2 = points[int(b)] - points[int(k)]
            denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
            smooth = float(np.dot(v1, v2) / denom) if denom > 1e-9 else 0.0
            if smooth < 0.70:
                continue
            score = edge_score(e1) + edge_score(e2) + 0.08 * max(0.0, smooth) - 0.018 * dsum / median_dist
            if best is None or score > best[0]:
                best = (score, int(k), e1, e2)
        if best and best[0] >= 0.46:
            _, k, e1, e2 = best
            repaired_edges.add(int(e1[1]))
            repaired_edges.add(int(e2[1]))
            return int(k)
        register_edge(a, b)
        return None

    bridged = [path[0]]
    for a, b in zip(path, path[1:]):
        insert = bridge_between(a, b)
        if insert is not None:
            used.add(insert)
            bridged.append(insert)
        bridged.append(int(b))
    path = bridged

    def extend(front: bool) -> bool:
        if len(path) < 2:
            return False
        endpoint = path[0] if front else path[-1]
        neighbor = path[1] if front else path[-2]
        base_vec = points[int(neighbor)] - points[int(endpoint)]
        best = None
        for edge in neighbor_edges.get(int(endpoint), []):
            a, b = int(edge[2]), int(edge[3])
            candidate = int(b if int(a) == int(endpoint) else a)
            if candidate in used:
                continue
            if _same_detector_layer(detector_codes, endpoint, candidate):
                continue
            score, _, _, _, dist = edge
            if float(score) < 0.33:
                continue
            if float(dist) < float(min_dist_cm):
                continue
            if float(dist) > local_cap * 1.22 and float(score) < 0.70:
                continue
            cand_vec = points[int(candidate)] - points[int(endpoint)]
            denom = float(np.linalg.norm(base_vec) * np.linalg.norm(cand_vec))
            opposite = float(np.dot(base_vec, cand_vec) / denom) if denom > 1e-9 else 0.0
            if opposite > -0.75:
                continue
            value = edge_score(edge) - 0.04 * max(0.0, opposite)
            if best is None or value > best[0]:
                best = (value, candidate, edge)
        if best and best[0] >= 0.31:
            _, candidate, edge = best
            if front:
                path.insert(0, int(candidate))
            else:
                path.append(int(candidate))
            used.add(int(candidate))
            repaired_edges.add(int(edge[1]))
            return True
        return False

    for _ in range(3):
        changed = False
        changed = extend(True) or changed
        changed = extend(False) or changed
        if not changed:
            break

    for a, b in zip(path, path[1:]):
        register_edge(a, b)
    path = _clean_reconstructed_path(points, path, min_dist_cm, detector_codes)
    # A removed node cannot create a connection the model never evaluated.
    runs = []
    for node in path:
        if not runs or not edge_tuple(runs[-1][-1], node):
            runs.append([node])
        else:
            runs[-1].append(node)
    path = max(runs, key=lambda run: (len(run), sum(edge_score(edge_tuple(a, b)) for a, b in zip(run, run[1:]))), default=[])
    # Metrics and replay must describe exactly the final visible path. Edges
    # attached to nodes removed by spacing/layer cleanup previously survived in
    # ``repaired_edges`` and could overstate precision or show ghost choices.
    final_edges = set()
    for a, b in zip(path, path[1:]):
        edge = edge_tuple(a, b)
        if edge and not _same_detector_layer(detector_codes, a, b):
            final_edges.add(int(edge[1]))
    return path, final_edges


def _radial_path_candidates(
    points: np.ndarray,
    best_by_pair: Dict[tuple, tuple],
    median_dist: float,
    dist_cap: float,
    score_cut: float,
    max_tracks: int,
    detector_codes: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Build extra path candidates that grow outward from the beam line.

    This is a geometry prior, not a truth correction. It helps when the edge
    classifier has good local scores but the connected-component pass merges or
    breaks nearby trajectories.
    """
    if len(points) < 3:
        return []
    progress = np.linalg.norm(points, axis=1)
    median_dist = float(max(median_dist, 1e-6))
    min_link_dist = _reconstruction_min_distance_cm(median_dist)
    local_cap = float(max(dist_cap, median_dist * 3.0))
    min_score = max(0.22, float(score_cut) * 0.66)
    neighbors: Dict[int, List[tuple]] = defaultdict(list)

    def geom_score(edge, prev: Optional[int], current: int, nxt: int) -> float:
        score, _, _, _, dist = edge
        value = float(score) - 0.030 * min(4.0, float(dist) / median_dist)
        current_norm = float(np.linalg.norm(points[int(current)]))
        next_norm = float(np.linalg.norm(points[int(nxt)]))
        if current_norm > 1e-6 and next_norm > 1e-6:
            origin_align = float(np.dot(points[int(current)], points[int(nxt)]) / (current_norm * next_norm))
            if origin_align < 0.72:
                value -= 0.38
            elif origin_align > 0.92:
                value += 0.08
        if prev is not None:
            v_prev = points[int(current)] - points[int(prev)]
            v_next = points[int(nxt)] - points[int(current)]
            denom = float(np.linalg.norm(v_prev) * np.linalg.norm(v_next))
            smooth = float(np.dot(v_prev, v_next) / denom) if denom > 1e-9 else 0.0
            if smooth < -0.25:
                value -= 0.32
            else:
                value += 0.11 * max(0.0, smooth)
        return value

    for pair, edge in best_by_pair.items():
        score, eidx, a, b, dist = edge
        if float(dist) < min_link_dist:
            continue
        if _same_detector_layer(detector_codes, a, b):
            continue
        if float(score) < min_score and float(dist) > local_cap * 0.82:
            continue
        a_i, b_i = int(a), int(b)
        if progress[a_i] <= progress[b_i]:
            inner, outer = a_i, b_i
        else:
            inner, outer = b_i, a_i
        if progress[outer] < progress[inner] - 0.10:
            continue
        if float(dist) > local_cap * 1.35 and float(score) < 0.68:
            continue
        neighbors[inner].append((outer, int(eidx), float(score), float(dist), edge))

    for items in neighbors.values():
        items.sort(key=lambda item: (item[2] - 0.026 * min(4.0, item[3] / median_dist)), reverse=True)

    seeds = [int(i) for i in np.argsort(progress) if i in neighbors]
    candidates: List[Dict[str, Any]] = []
    accepted_node_sets: List[set] = []
    for seed in seeds:
        path = [int(seed)]
        edge_indices: List[int] = []
        used = {int(seed)}
        while len(path) < 46:
            cur = path[-1]
            prev = path[-2] if len(path) > 1 else None
            options = []
            for nxt, eidx, score, dist, edge in neighbors.get(cur, []):
                if nxt in used:
                    continue
                if _same_detector_layer(detector_codes, cur, nxt):
                    continue
                if progress[nxt] < progress[cur] - 0.12:
                    continue
                value = geom_score(edge, prev, cur, nxt)
                if value < 0.18:
                    continue
                options.append((value, nxt, eidx))
            if not options:
                break
            options.sort(reverse=True)
            _, nxt, eidx = options[0]
            path.append(int(nxt))
            edge_indices.append(int(eidx))
            used.add(int(nxt))
        if len(path) < 4:
            continue
        radial_span = float(progress[path[-1]] - progress[path[0]])
        spatial_span = float(np.linalg.norm(np.ptp(points[path], axis=0)))
        # Stronger path attempts should move away from the interaction point in
        # 3D, not only in the transverse radius. Compact local knots are still
        # kept by the component pass as visible failures.
        if radial_span < max(12.0, median_dist * 1.25) or spatial_span < max(12.0, median_dist * 1.25):
            continue
        node_set = set(path)
        too_similar = False
        for old in accepted_node_sets:
            overlap = len(node_set.intersection(old)) / max(min(len(node_set), len(old)), 1)
            if overlap > 0.64:
                too_similar = True
                break
        if too_similar:
            continue
        accepted_node_sets.append(node_set)
        candidates.append({
            "nodes": path,
            "edge_indices": sorted(set(edge_indices)),
            "radial_span_cm": radial_span,
        })
        if len(candidates) >= int(max_tracks) * 3:
            break
    return candidates


def _beam_search_path_candidates(
    points: np.ndarray,
    best_by_pair: Dict[tuple, tuple],
    median_dist: float,
    max_tracks: int,
    beam_width: int = 3,
    volume_ids: Optional[np.ndarray] = None,
    layer_ids: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Decode alternative paths with a real fixed-width beam search.

    Edge probabilities come from the GNN's MLP classifier. Geometry contributes
    only observables available at inference: outward progress, direction from
    the interaction point, segment length and turn continuity.
    """
    if len(points) < 4 or not best_by_pair:
        return []
    median_dist = float(max(median_dist, 1e-6))
    min_link_dist = _reconstruction_min_distance_cm(median_dist)
    progress = np.linalg.norm(points, axis=1)
    unit = points / np.maximum(progress[:, None], 1e-6)
    volume = np.asarray(volume_ids if volume_ids is not None else np.zeros(len(points)), dtype=np.int64)
    layer = np.asarray(layer_ids if layer_ids is not None else np.arange(len(points)), dtype=np.int64)
    if len(volume) != len(points):
        volume = np.zeros(len(points), dtype=np.int64)
    if len(layer) != len(points):
        layer = np.arange(len(points), dtype=np.int64)
    detector_code = volume * 100 + layer
    adjacency: Dict[int, List[tuple]] = defaultdict(list)
    for edge in best_by_pair.values():
        score, eidx, a, b, dist = edge
        if float(dist) < min_link_dist or float(score) < 0.08:
            continue
        adjacency[int(a)].append((int(b), int(eidx), float(score), float(dist)))
        adjacency[int(b)].append((int(a), int(eidx), float(score), float(dist)))
    if not adjacency:
        return []

    seed_limit = float(np.percentile(progress[list(adjacency)], 52))
    seeds = [int(node) for node in sorted(adjacency, key=lambda node: float(progress[node])) if progress[node] <= seed_limit][:96]
    width = max(1, min(8, int(beam_width or 3)))
    accepted_sets: List[set] = []
    candidates: List[Dict[str, Any]] = []

    def state_rank(state: tuple) -> float:
        score, path, _ = state
        return float(score) / max(len(path) - 1, 1) + 0.035 * min(len(path), 14)

    for seed in seeds:
        states = [(0.0, [seed], [])]
        terminal = []
        for _ in range(18):
            expanded = []
            for state_score, path, edge_indices in states:
                current = int(path[-1])
                previous = int(path[-2]) if len(path) > 1 else None
                local_expansions = 0
                for nxt, eidx, edge_score, distance in adjacency.get(current, []):
                    nxt = int(nxt)
                    if nxt in path:
                        continue
                    progress_step = float(progress[nxt] - progress[current])
                    if progress_step < max(0.40, min_link_dist * 0.18):
                        continue
                    if distance > max(70.0, median_dist * 7.0) and edge_score < 0.72:
                        continue
                    origin_alignment = float(np.dot(unit[current], unit[nxt]))
                    if origin_alignment < 0.76:
                        continue
                    if int(detector_code[current]) == int(detector_code[nxt]):
                        continue
                    smoothness = 1.0
                    curvature_consistency = 1.0
                    slope_consistency = 1.0
                    if previous is not None:
                        incoming = points[current] - points[previous]
                        outgoing = points[nxt] - points[current]
                        denominator = float(np.linalg.norm(incoming) * np.linalg.norm(outgoing))
                        smoothness = float(np.dot(incoming, outgoing) / denominator) if denominator > 1e-9 else 0.0
                        if smoothness < 0.68:
                            continue
                        incoming_xy = float(np.linalg.norm(incoming[:2]))
                        outgoing_xy = float(np.linalg.norm(outgoing[:2]))
                        if incoming_xy > 0.35 and outgoing_xy > 0.35:
                            incoming_slope = float(incoming[2] / incoming_xy)
                            outgoing_slope = float(outgoing[2] / outgoing_xy)
                            slope_delta = abs(outgoing_slope - incoming_slope)
                            if slope_delta > 1.35 and edge_score < 0.78:
                                continue
                            slope_consistency = float(math.exp(-0.55 * min(slope_delta, 5.0)))
                        if len(path) >= 3:
                            before_previous = int(path[-3])
                            older = points[previous] - points[before_previous]

                            def signed_turn(first: np.ndarray, second: np.ndarray) -> float:
                                a = np.asarray(first[:2], dtype=np.float64)
                                b = np.asarray(second[:2], dtype=np.float64)
                                if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
                                    return 0.0
                                return float(math.atan2(a[0] * b[1] - a[1] * b[0], np.dot(a, b)))

                            previous_turn = signed_turn(older, incoming)
                            next_turn = signed_turn(incoming, outgoing)
                            if abs(next_turn) > 0.78:
                                continue
                            if abs(previous_turn) > 0.035 and abs(next_turn) > 0.035 and previous_turn * next_turn < 0.0:
                                continue
                            turn_delta = abs(next_turn - previous_turn)
                            if turn_delta > 0.52 and edge_score < 0.82:
                                continue
                            curvature_consistency = float(math.exp(-1.6 * min(turn_delta, 2.0)))
                    increment = (
                        1.65 * edge_score
                        + 0.34 * origin_alignment
                        + 0.42 * max(0.0, smoothness)
                        + 0.28 * curvature_consistency
                        + 0.18 * slope_consistency
                        - 0.030 * min(8.0, distance / median_dist)
                        - 0.018 * abs(progress_step - median_dist) / median_dist
                    )
                    expanded.append((state_score + increment, path + [nxt], edge_indices + [eidx]))
                    local_expansions += 1
                if local_expansions == 0:
                    terminal.append((state_score, path, edge_indices))
            if not expanded:
                break
            expanded.sort(key=state_rank, reverse=True)
            states = expanded[:width]
        terminal.extend(states)
        terminal.sort(key=state_rank, reverse=True)
        for score, path, edge_indices in terminal[:width]:
            path = _clean_reconstructed_path(points, path, min_link_dist, detector_code)
            if len(path) < 4:
                continue
            span = float(np.linalg.norm(np.ptp(points[path], axis=0)))
            if span < max(14.0, median_dist * 1.35):
                continue
            node_set = set(int(node) for node in path)
            if any(len(node_set.intersection(old)) / max(min(len(node_set), len(old)), 1) > 0.62 for old in accepted_sets):
                continue
            accepted_sets.append(node_set)
            candidates.append({
                "nodes": [int(node) for node in path],
                "edge_indices": sorted(set(int(value) for value in edge_indices)),
                "beam_score": float(state_rank((score, path, edge_indices))),
                "attempts_tested": int(width),
            })
            break
        if len(candidates) >= int(max_tracks) * 3:
            break
    return candidates


def _directional_path_candidates(
    points: np.ndarray,
    best_by_pair: Dict[tuple, tuple],
    median_dist: float,
    max_tracks: int,
) -> List[Dict[str, Any]]:
    """Build retry candidates by following a stable direction from the IP.

    This is the reconstruction equivalent of trying alternative paths. It does
    not use truth labels to assemble the trajectory; it only uses the geometry
    of the hit cloud plus the GNN score when an edge candidate exists.
    """
    if len(points) < 4:
        return []
    median_dist = float(max(median_dist, 1e-6))
    min_link_dist = _reconstruction_min_distance_cm(median_dist)
    progress = np.linalg.norm(points, axis=1)
    unit = points / np.maximum(progress[:, None], 1e-6)
    seed_limit = float(np.percentile(progress, 45))
    seeds = [int(i) for i in np.argsort(progress) if progress[int(i)] <= seed_limit]
    candidates: List[Dict[str, Any]] = []
    accepted_node_sets: List[set] = []

    for seed in seeds:
        seed_dir = unit[int(seed)]
        if not np.isfinite(seed_dir).all() or np.linalg.norm(seed_dir) < 1e-6:
            continue
        path = [int(seed)]
        edge_indices: List[int] = []
        used = {int(seed)}
        while len(path) < 34:
            cur = path[-1]
            best = None
            for nxt in range(len(points)):
                nxt_i = int(nxt)
                if nxt_i in used:
                    continue
                step = float(progress[nxt_i] - progress[cur])
                dist = float(np.linalg.norm(points[nxt_i] - points[cur]))
                if step < max(0.45, median_dist * 0.18) or step > max(45.0, median_dist * 5.5):
                    continue
                if dist < min_link_dist:
                    continue
                align_seed = float(np.dot(unit[nxt_i], seed_dir))
                align_cur = float(np.dot(unit[nxt_i], unit[cur]))
                if align_seed < 0.985 or align_cur < 0.982:
                    continue
                pair = tuple(sorted((int(cur), nxt_i)))
                edge = best_by_pair.get(pair)
                edge_score = float(edge[0]) if edge is not None else 0.12
                # Prefer high GNN score, but allow geometry to rescue a path
                # when the local edge classifier is uncertain.
                value = (
                    edge_score * 1.25
                    + max(0.0, align_seed - 0.985) * 12.0
                    + max(0.0, align_cur - 0.982) * 7.5
                    - 0.030 * min(8.0, dist / median_dist)
                    - 0.010 * abs(step - median_dist)
                )
                if edge is None:
                    value -= 0.18
                if best is None or value > best[0]:
                    best = (value, nxt_i, int(edge[1]) if edge is not None else None)
            if best is None or best[0] < 0.22:
                break
            _, nxt_i, eidx = best
            path.append(int(nxt_i))
            used.add(int(nxt_i))
            if eidx is not None:
                edge_indices.append(int(eidx))
        if len(path) < 5:
            continue
        spatial_span = float(np.linalg.norm(np.ptp(points[path], axis=0)))
        progress_span = float(progress[path[-1]] - progress[path[0]])
        if spatial_span < max(18.0, median_dist * 1.8) or progress_span < max(18.0, median_dist * 1.8):
            continue
        node_set = set(path)
        too_similar = False
        for old in accepted_node_sets:
            overlap = len(node_set.intersection(old)) / max(min(len(node_set), len(old)), 1)
            if overlap > 0.58:
                too_similar = True
                break
        if too_similar:
            continue
        accepted_node_sets.append(node_set)
        candidates.append({
            "nodes": path,
            "edge_indices": sorted(set(edge_indices)),
            "directional_span_cm": spatial_span,
        })
        if len(candidates) >= int(max_tracks) * 3:
            break
    return candidates


def _slope_cluster_path_candidates(
    points: np.ndarray,
    best_by_pair: Dict[tuple, tuple],
    median_dist: float,
    max_tracks: int,
) -> List[Dict[str, Any]]:
    """Reconstruct clean path candidates by angular/slope clustering.

    The edge classifier sees a global cloud. In the endcaps, many particles are
    nearly parallel and a greedy component can jump from one particle to the
    next. This pass groups hits by their direction from the interaction point,
    then orders one representative per detector layer. It does not use truth
    labels; truth is still only used later for validation metrics.
    """
    if len(points) < 4:
        return []
    median_dist = float(max(median_dist, 1e-6))
    min_link_dist = _reconstruction_min_distance_cm(median_dist)
    progress = np.linalg.norm(points, axis=1)
    r_xy = np.hypot(points[:, 0], points[:, 1])
    phi = np.arctan2(points[:, 1], points[:, 0])
    z = points[:, 2]
    z_safe = np.where(np.abs(z) < 1e-3, np.sign(z) * 1e-3 + 1e-3, z)
    slopes = np.column_stack([points[:, 0] / z_safe, points[:, 1] / z_safe]).astype(np.float32)
    endcap_like = np.abs(z) > np.maximum(18.0, r_xy * 1.55)

    def pair_edge(a: int, b: int):
        return best_by_pair.get(tuple(sorted((int(a), int(b)))))

    candidates: List[Dict[str, Any]] = []
    accepted_node_sets: List[set] = []
    seeds = [int(i) for i in np.argsort(progress)]
    for seed in seeds:
        if progress[seed] < 1e-6:
            continue
        same_side = np.sign(z) == np.sign(z[seed]) if abs(float(z[seed])) > 2.0 else np.ones(len(points), dtype=bool)
        phi_dist = np.abs((phi - phi[seed] + np.pi) % (2 * np.pi) - np.pi)
        if endcap_like[seed]:
            slope_tol = 0.014
            phi_tol = 0.17
            close = np.linalg.norm(slopes - slopes[seed], axis=1) <= slope_tol
            close &= phi_dist <= phi_tol
            close &= same_side
        else:
            phi_tol = 0.060
            z_over_r = z / np.maximum(r_xy, 1e-3)
            close = phi_dist <= phi_tol
            close &= np.abs(z_over_r - z_over_r[seed]) <= 0.10
        close &= progress >= progress[seed] - min_link_dist * 0.25
        cluster = [int(i) for i in np.where(close)[0].tolist()]
        if len(cluster) < 4:
            continue

        cluster.sort(key=lambda i: float(progress[int(i)]))
        path: List[int] = []
        edge_indices: List[int] = []
        for node in cluster:
            node_i = int(node)
            if path and _too_close_for_reconstruction(points, path[-1], node_i, min_link_dist):
                edge_prev = pair_edge(path[-1], node_i)
                old_score = float(edge_prev[0]) if edge_prev else -1.0
                old_dist = float(np.linalg.norm(points[node_i] - points[path[-1]]))
                # If two candidates sit in the same local layer, keep the one
                # with the stronger nearby GNN support or the cleaner direction.
                if old_score > 0.70 and old_dist > min_link_dist * 0.55:
                    continue
                continue
            if path:
                step = float(progress[node_i] - progress[path[-1]])
                dist = float(np.linalg.norm(points[node_i] - points[path[-1]]))
                if step < max(0.45, min_link_dist * 0.22) or dist < min_link_dist:
                    continue
                if dist > max(45.0, median_dist * 5.5):
                    continue
                if len(path) >= 2:
                    v0 = points[path[-1]] - points[path[-2]]
                    v1 = points[node_i] - points[path[-1]]
                    denom = float(np.linalg.norm(v0) * np.linalg.norm(v1))
                    turn = float(np.dot(v0, v1) / denom) if denom > 1e-9 else 1.0
                    if turn < 0.45:
                        continue
                edge = pair_edge(path[-1], node_i)
                if edge:
                    edge_indices.append(int(edge[1]))
            path.append(node_i)
            if len(path) >= 18:
                break
        path = _clean_reconstructed_path(points, path, min_link_dist)
        if len(path) < 5:
            continue
        spatial_span = float(np.linalg.norm(np.ptp(points[path], axis=0)))
        if spatial_span < max(18.0, median_dist * 1.7):
            continue
        node_set = set(path)
        too_similar = False
        for old in accepted_node_sets:
            overlap = len(node_set.intersection(old)) / max(min(len(node_set), len(old)), 1)
            if overlap > 0.54:
                too_similar = True
                break
        if too_similar:
            continue
        accepted_node_sets.append(node_set)
        candidates.append({
            "nodes": path,
            "edge_indices": sorted(set(edge_indices)),
            "slope_span_cm": spatial_span,
        })
        if len(candidates) >= int(max_tracks) * 4:
            break
    return candidates


def graph_visual_batches(
    graph: Dict[str, Any],
    true_prob: Optional[np.ndarray] = None,
    max_batches: int = 10,
    tracks_per_batch: int = 3,
    max_edges: int = 360,
) -> List[Dict[str, Any]]:
    """Compact visual script for the training panel.

    Each batch shows up to three true TrackML trajectories mixed in the same hit
    cloud. The edge scores come from the GNN when available, while truth is used
    only to grade/explain the attempt to the user.
    """
    points = np.asarray(graph.get("points_cm"), dtype=np.float32)
    tracks = sorted(graph.get("truth_tracks") or [], key=lambda t: t.get("hit_count", 0), reverse=True)
    tracks = [t for t in tracks if len(t.get("hit_indices") or []) >= 3]
    candidate = graph["candidate_edge_index"].T.astype(int).tolist()
    edge_y = np.asarray(graph.get("edge_y", []), dtype=np.int64)
    probs = np.asarray(true_prob, dtype=np.float32) if true_prob is not None else None
    pids = graph.get("particle_ids") or []
    batches: List[Dict[str, Any]] = []

    if any(t.get("source_batch") for t in tracks):
        grouped_tracks: List[List[Dict[str, Any]]] = []
        for source_batch in sorted({int(t.get("source_batch", 0) or 0) for t in tracks if t.get("source_batch")}):
            chunk = [t for t in tracks if int(t.get("source_batch", 0) or 0) == source_batch]
            if chunk:
                grouped_tracks.append(chunk[:int(tracks_per_batch)])
    else:
        grouped_tracks = [
            tracks[batch_idx:batch_idx + int(tracks_per_batch)]
            for batch_idx in range(0, min(len(tracks), int(max_batches) * int(tracks_per_batch)), int(tracks_per_batch))
        ]

    for chunk in grouped_tracks[:int(max_batches)]:
        source_batches = [int(t.get("source_batch", 0) or 0) for t in chunk if t.get("source_batch")]
        batch_number = int(source_batches[0]) if source_batches and len(set(source_batches)) == 1 else int(len(batches) + 1)
        selected_indices: List[int] = []
        track_slot_by_pid: Dict[str, int] = {}
        for slot, track in enumerate(chunk):
            pid = str(track.get("particle_id", ""))
            track_slot_by_pid[pid] = slot
            selected_indices.extend(int(i) for i in (track.get("hit_indices") or []) if 0 <= int(i) < len(points))
        selected_indices = sorted(set(selected_indices))
        selected_set = set(selected_indices)

        hits = []
        for i in selected_indices:
            p = points[int(i)]
            pid = str(pids[int(i)]) if int(i) < len(pids) else ""
            hits.append({
                "index": int(i),
                "x_cm": float(p[0]),
                "y_cm": float(p[1]),
                "z_cm": float(p[2]),
                "r_cm": float(np.hypot(p[0], p[1])),
                "particle_id": pid,
                "track_slot": int(track_slot_by_pid.get(pid, -1)),
            })

        edges = []
        edge_payload_by_index: Dict[int, Dict[str, Any]] = {}
        selected_edges_by_slot: Dict[int, set] = {slot: set() for slot in range(len(chunk))}
        candidate_by_slot: Dict[int, List[tuple]] = {slot: [] for slot in range(len(chunk))}
        for eidx, (src, dst) in enumerate(candidate):
            if src not in selected_set or dst not in selected_set:
                continue
            score = float(probs[eidx]) if probs is not None and eidx < len(probs) else None
            label = int(edge_y[eidx]) if eidx < len(edge_y) else 0
            src_pid = str(pids[src]) if src < len(pids) else ""
            dst_pid = str(pids[dst]) if dst < len(pids) else ""
            slot = int(track_slot_by_pid.get(src_pid, -1)) if src_pid == dst_pid else -1
            if slot >= 0:
                candidate_by_slot.setdefault(slot, []).append((float(score if score is not None else label), int(eidx), int(src), int(dst)))
            grade = confidence_grade(score if score is not None else (1.0 if label else 0.0))
            payload = {
                "edge_index": int(eidx),
                "src": int(src),
                "dst": int(dst),
                "label": label,
                "score": score,
                "grade": grade["key"],
                "grade_label": grade["label"],
                "color": grade["color"] if score is not None else "#ffffff",
                "track_slot": slot,
            }
            edge_payload_by_index[int(eidx)] = payload
            if len(edges) < int(max_edges):
                edges.append(dict(payload))

        track_results = []
        for slot, track in enumerate(chunk):
            degree: Dict[int, int] = defaultdict(int)
            chosen: List[int] = []
            ordered_candidates = sorted(candidate_by_slot.get(slot, []), reverse=True)
            track_nodes = set(int(i) for i in (track.get("hit_indices") or []) if 0 <= int(i) < len(points))
            for _, eidx, src, dst in ordered_candidates:
                if degree[src] >= 2 or degree[dst] >= 2:
                    continue
                if len(chosen) >= max(1, len(track_nodes) - 1):
                    break
                degree[src] += 1
                degree[dst] += 1
                chosen.append(int(eidx))
                selected_edges_by_slot[slot].add(int(eidx))
            valid = [i for i in chosen if i < len(edge_y)]
            edge_precision = float(np.mean(edge_y[valid])) if valid else 0.0
            mean_score = float(np.mean([float(probs[i]) for i in valid if probs is not None and i < len(probs)])) if probs is not None and valid else edge_precision
            coverage = float(min(len(valid) + 1, len(track_nodes)) / max(len(track_nodes), 1))
            quality = 0.22 * mean_score + 0.52 * edge_precision + 0.26 * coverage
            if edge_precision < 0.50:
                quality *= 0.70
            if coverage < 0.45:
                quality *= 0.78
            quality = float(np.clip(quality, 0.0, 1.0))
            grade = confidence_grade(quality)
            track_results.append({
                "batch": batch_number,
                "track_in_batch": int(slot + 1),
                "particle_id": str(track.get("particle_id", "")),
                "hit_count": int(len(track_nodes)),
                "selected_edges": int(len(valid)),
                "confidence": quality,
                "model_confidence": mean_score,
                "edge_precision": edge_precision,
                "coverage": coverage,
                "grade": grade["key"],
                "grade_label": grade["label"],
                "color": grade["color"],
            })

        display_edge_indices = {int(edge.get("edge_index", -1)) for edge in edges}
        for slot_edges in selected_edges_by_slot.values():
            for edge_idx in sorted(slot_edges):
                if edge_idx in display_edge_indices or edge_idx not in edge_payload_by_index:
                    continue
                edges.append(dict(edge_payload_by_index[edge_idx]))
                display_edge_indices.add(int(edge_idx))

        for edge in edges:
            slot = int(edge.get("track_slot", -1))
            edge_idx = int(edge.get("edge_index", -1))
            edge["selected_for_track"] = slot if slot >= 0 and edge_idx in selected_edges_by_slot.get(slot, set()) else -1

        batches.append({
            "batch": batch_number,
            "event_index": int(graph.get("event_index", 0)),
            "event_id": graph.get("event_id"),
            "mode": "geometric_sector_visual_batch",
            "hits": hits,
            "edges": edges,
            "tracks": chunk,
            "track_results": track_results,
            "completed_track_indices": [],
            "active_track_index": -1,
            "legend": CONFIDENCE_GRADES,
        })
    return batches


def _edge_subset_graph(graph: Dict[str, Any], edge_indices: np.ndarray, split_name: str) -> Dict[str, Any]:
    """Create a labelled-edge view while preserving the transductive node graph."""
    indices = np.asarray(edge_indices, dtype=np.int64)
    out = dict(graph)
    out["candidate_edge_index"] = np.asarray(graph["candidate_edge_index"], dtype=np.int64)[:, indices]
    out["edge_attr"] = np.asarray(graph["edge_attr"], dtype=np.float32)[indices]
    out["edge_y"] = np.asarray(graph["edge_y"], dtype=np.int64)[indices]
    # Message passing may see the full unlabelled topology. Labels and loss are
    # strictly disjoint between the two views, which is a transductive holdout.
    out["message_edge_index"] = np.asarray(graph["message_edge_index"], dtype=np.int64)
    out["edge_split"] = str(split_name)
    out["source_edge_count"] = int(len(graph["edge_y"]))
    return out


def _balanced_training_edge_view(
    graph: Dict[str, Any],
    seed: int,
    negative_ratio: float = 8.0,
    hard_scores: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Keep every positive edge and refresh a useful negative sample each epoch."""
    labels = np.asarray(graph.get("edge_y", []), dtype=np.int64)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if len(positive) == 0 or len(negative) == 0:
        return graph if len(labels) else None

    target_negative = min(len(negative), max(32, int(round(len(positive) * float(negative_ratio)))))
    if target_negative >= len(negative):
        selected_negative = negative
    else:
        rng = np.random.default_rng(int(seed))
        # Half of the sampled negatives are deliberately difficult geometric
        # alternatives. Easy random negatives alone inflate accuracy while the
        # false edges that actually break trajectories remain unresolved.
        hard_count = min(target_negative // 2, len(negative))
        edge_attr = np.asarray(graph.get("edge_attr", []), dtype=np.float32)
        if hard_scores is not None and len(hard_scores) == len(labels):
            hard_negative = negative[np.argsort(-np.asarray(hard_scores)[negative], kind="stable")[:hard_count]]
        elif edge_attr.ndim == 2 and edge_attr.shape[0] == len(labels) and edge_attr.shape[1] >= 7:
            # Low distance/dphi and strong origin alignment make false edges
            # plausible, so they are valuable hard negatives for the classifier.
            negative_attr = edge_attr[negative]
            hardness_cost = (
                negative_attr[:, 0]
                + 1.8 * negative_attr[:, 3]
                + 0.9 * (1.0 - negative_attr[:, 6])
                + 0.35 * negative_attr[:, 4]
            )
            hard_negative = negative[np.argsort(hardness_cost, kind="stable")[:hard_count]]
        else:
            hard_negative = rng.choice(negative, size=hard_count, replace=False)
        remaining = np.setdiff1d(negative, hard_negative, assume_unique=False)
        random_count = min(target_negative - len(hard_negative), len(remaining))
        random_negative = (
            rng.choice(remaining, size=random_count, replace=False)
            if random_count > 0
            else np.asarray([], dtype=np.int64)
        )
        selected_negative = np.concatenate([hard_negative, random_negative])

    selected = np.concatenate([positive, selected_negative]).astype(np.int64, copy=False)
    rng = np.random.default_rng(int(seed) + 7919)
    rng.shuffle(selected)
    out = _edge_subset_graph(graph, selected, "train_balanced")
    out["sampled_positive_edges"] = int(len(positive))
    out["sampled_negative_edges"] = int(len(selected_negative))
    return out


def train_gnn_from_global_graphs(graphs, epochs=20, lr=8e-4, max_graphs=48,
                                 save_path="models/trackml_edge_gnn.pt", progress_callback=None, resume=True):
    from ml.continual_training import train
    return train(graphs, epochs, lr, max_graphs, save_path, progress_callback, resume)


def load_model(model_path: str = "models/trackml_edge_gnn.pt", required_task: Optional[str] = None):
    checkpoint = _load_torch_checkpoint(model_path, map_location="cpu")
    if required_task and checkpoint.get("task") != required_task:
        raise ValueError(
            "A memória/modelo salvo não é compatível com a seleção geométrica atual. "
            "Treine a GNN novamente para criar um checkpoint v12 com grupos fixos de partículas."
        )
    model = build_model(
        input_dim=checkpoint.get("input_dim", 14),
        edge_dim=checkpoint.get("edge_dim", GLOBAL_EDGE_DIM),
        hidden_dim=checkpoint.get("hidden_dim", 48),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.decision_threshold = float(np.clip(checkpoint.get("decision_threshold", 0.5), 0.0, 1.0))
    model.ensemble_weight = float(max(0.05, checkpoint.get("best_selection_score", checkpoint.get("best_val_f1", 0.5)) or 0.5))
    model.checkpoint_metadata = {
        "task": checkpoint.get("task"),
        "validation_scope": checkpoint.get("validation_scope"),
        "selection_policy": checkpoint.get("selection_policy"),
        "best_val_f1": checkpoint.get("best_val_f1"),
        "best_selection_score": checkpoint.get("best_selection_score"),
        "random_seed": checkpoint.get("random_seed"),
    }
    model.eval()
    return model


def _global_components_from_edges(
    graph: Dict[str, Any],
    true_prob: np.ndarray,
    threshold: float = 0.52,
    max_tracks: int = 20,
    use_hybrid: bool = True,
    beam_width: int = 3,
    strict_threshold: bool = False,
) -> List[Dict[str, Any]]:
    """Extract path-like reconstructed tracks from predicted edge scores.

    A plain connected-component pass tends to join different particles into one
    giant chain whenever a few false edges are above threshold. Here each node can
    have at most two selected neighbours, cycles are blocked, and every component
    has a maximum size. Truth is used later only to grade the result, not to build
    the predicted paths.
    """
    points = np.asarray(graph.get("points_cm"), dtype=np.float32)
    candidate = graph["candidate_edge_index"].T.astype(int).tolist()
    if len(points) == 0 or not candidate:
        return []
    detector_codes = _detector_layer_codes(
        len(points),
        graph.get("volume_ids"),
        graph.get("layer_ids"),
    )

    graph = {**graph, "_truth_lookup": _truth_track_lookup(graph)}
    best_by_pair: Dict[tuple, tuple] = {}
    dists = []
    for eidx, (src, dst) in enumerate(candidate):
        src_i, dst_i = int(src), int(dst)
        if src_i == dst_i or src_i >= len(points) or dst_i >= len(points):
            continue
        pair = tuple(sorted((src_i, dst_i)))
        score = float(true_prob[eidx]) if eidx < len(true_prob) else 0.0
        dist = float(np.linalg.norm(points[src_i] - points[dst_i]))
        dists.append(dist)
        if strict_threshold and score < float(threshold):
            continue
        old = best_by_pair.get(pair)
        if old is None or score > old[0]:
            best_by_pair[pair] = (score, int(eidx), src_i, dst_i, dist)
    if not best_by_pair:
        return []

    neighbor_edges = defaultdict(list)
    for edge in best_by_pair.values():
        neighbor_edges[int(edge[2])].append(edge)
        neighbor_edges[int(edge[3])].append(edge)

    scores = np.asarray([v[0] for v in best_by_pair.values()], dtype=np.float32)
    dist_arr = np.asarray(dists, dtype=np.float32) if dists else np.asarray([1.0], dtype=np.float32)
    # Long false candidate edges dominate the global median. The lower quintile
    # is a better estimate of a local detector-layer step and prevents the
    # decoder from discarding valid short links or preferring distant jumps.
    median_dist = float(max(np.percentile(dist_arr, 20), 1e-6))
    min_link_dist = _reconstruction_min_distance_cm(median_dist)
    score_cut = float(threshold) if strict_threshold else max(0.29, min(float(threshold), float(np.percentile(scores, 64))))
    dist_cap = float(np.percentile(dist_arr, 80) * 1.95) if dists else 1e9
    max_nodes_per_track = 46

    parent = list(range(len(points)))
    size = [1 for _ in range(len(points))]
    degree = [0 for _ in range(len(points))]
    selected_pairs: List[tuple] = []
    selected_edge_indices: List[int] = []

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]
        return True

    def adjusted_score(edge_tuple: tuple) -> float:
        score, _, _, _, dist = edge_tuple
        dist_penalty = min(3.0, float(dist) / median_dist) * 0.035
        return float(score) - dist_penalty

    def try_select(edge_tuple: tuple, loose: bool = False) -> bool:
        score, eidx, src, dst, dist = edge_tuple
        if degree[src] >= 2 or degree[dst] >= 2:
            return False
        if float(dist) < min_link_dist:
            return False
        if _same_detector_layer(detector_codes, src, dst):
            return False
        if find(src) == find(dst):
            return False
        if size[find(src)] + size[find(dst)] > max_nodes_per_track:
            return False
        if dist > dist_cap and score < (0.76 if not loose else 0.62):
            return False
        union(src, dst)
        degree[src] += 1
        degree[dst] += 1
        selected_pairs.append((src, dst))
        selected_edge_indices.append(int(eidx))
        return True

    sorted_edges = sorted(best_by_pair.values(), key=lambda item: (adjusted_score(item), item[0]), reverse=True)
    for edge_tuple in sorted_edges:
        if edge_tuple[0] < score_cut and adjusted_score(edge_tuple) < score_cut - 0.05:
            continue
        try_select(edge_tuple)

    if not strict_threshold and len(selected_edge_indices) < 6:
        fallback_cut = max(0.20, score_cut * 0.62)
        for edge_tuple in sorted_edges[:min(len(sorted_edges), 260)]:
            if edge_tuple[1] in selected_edge_indices or edge_tuple[0] < fallback_cut:
                continue
            try_select(edge_tuple, loose=True)

    edge_by_pair: Dict[tuple, int] = {}
    for edge_idx in selected_edge_indices:
        src, dst = candidate[int(edge_idx)]
        edge_by_pair[tuple(sorted((int(src), int(dst))))] = int(edge_idx)
    adjacency: Dict[int, List[tuple]] = defaultdict(list)
    for src, dst in selected_pairs:
        pair = tuple(sorted((int(src), int(dst))))
        eidx = edge_by_pair.get(pair)
        adjacency[int(src)].append((int(dst), eidx))
        adjacency[int(dst)].append((int(src), eidx))

    visited = set()
    components = []

    for node in sorted(adjacency):
        if node in visited:
            continue
        q = deque([node])
        visited.add(node)
        nodes = []
        comp_edges = set()
        comp_pairs = set()
        while q:
            cur = q.popleft()
            nodes.append(int(cur))
            for nxt, eidx in adjacency.get(cur, []):
                comp_pairs.add(tuple(sorted((int(cur), int(nxt)))))
                if eidx is not None:
                    comp_edges.add(int(eidx))
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        if len(nodes) < 3:
            continue
        ordered = _ordered_path_from_edges(points, nodes, list(comp_pairs))
        before_edges = len(comp_edges)
        ordered, comp_edges = _repair_path_continuity(
            points, ordered, comp_edges, best_by_pair, median_dist, dist_cap,
            min_link_dist, detector_codes, neighbor_edges,
        )
        metrics = _component_truth_metrics(graph, ordered, sorted(comp_edges), true_prob)
        inference = _component_inference_metrics(graph, ordered, sorted(comp_edges), true_prob, median_dist)
        if not _displayable_path_geometry(inference):
            continue
        is_compact = bool(inference["compact_candidate"])
        if is_compact:
            metrics["quality_score"] = min(float(metrics.get("quality_score", 0.0)), 0.18)
            metrics["compact_candidate"] = True
        components.append({
            "nodes": ordered,
            "edge_indices": sorted(comp_edges),
            "confidence": float(metrics["quality_score"]),
            "model_confidence": float(metrics["model_confidence"]),
            "inference_score": float(inference["score"]),
            "inference_metrics": inference,
            "truth_metrics": metrics,
            "repair_insertions": int(max(0, len(comp_edges) - before_edges)),
            "compact_candidate": bool(is_compact),
            "source": "component",
        })

    # Always try a small geometry-prior pass after the raw GNN components. It is
    # not a truth correction; it only rejects local knots and grows outward paths.
    # When hybrid mode is enabled, the same pass receives a wider beam.
    hybrid_limit = int(max_tracks) * int(max(1, beam_width or 1)) if use_hybrid else max(8, int(max_tracks))
    for radial in _radial_path_candidates(
        points, best_by_pair, median_dist, dist_cap, score_cut, hybrid_limit,
        detector_codes,
    ):
        ordered = [int(i) for i in radial.get("nodes", [])]
        edge_set = set(int(i) for i in radial.get("edge_indices", []))
        ordered, edge_set = _repair_path_continuity(
            points, ordered, edge_set, best_by_pair, median_dist, dist_cap,
            min_link_dist, detector_codes, neighbor_edges,
        )
        if len(ordered) < 3:
            continue
        metrics = _component_truth_metrics(graph, ordered, sorted(edge_set), true_prob)
        inference = _component_inference_metrics(graph, ordered, sorted(edge_set), true_prob, median_dist)
        if not _displayable_path_geometry(inference):
            continue
        is_compact = bool(inference["compact_candidate"])
        if is_compact:
            metrics["quality_score"] = min(float(metrics.get("quality_score", 0.0)), 0.18)
            metrics["compact_candidate"] = True
        components.append({
            "nodes": ordered,
            "edge_indices": sorted(edge_set),
            "confidence": float(metrics["quality_score"]),
            "model_confidence": float(metrics["model_confidence"]),
            "inference_score": float(inference["score"]),
            "inference_metrics": inference,
            "truth_metrics": metrics,
            "repair_insertions": int(max(0, len(edge_set) - len(radial.get("edge_indices", [])))),
            "compact_candidate": bool(is_compact),
            "source": "hybrid_radial" if use_hybrid else "radial_prior",
        })

    if use_hybrid:
        for beam_path in _beam_search_path_candidates(
            points,
            best_by_pair,
            median_dist,
            hybrid_limit,
            beam_width,
            volume_ids=np.asarray(graph.get("volume_ids") or [], dtype=np.int64),
            layer_ids=np.asarray(graph.get("layer_ids") or [], dtype=np.int64),
        ):
            ordered = [int(i) for i in beam_path.get("nodes", [])]
            edge_set = set(int(i) for i in beam_path.get("edge_indices", []))
            ordered, edge_set = _repair_path_continuity(
                points, ordered, edge_set, best_by_pair, median_dist, dist_cap,
                min_link_dist, detector_codes, neighbor_edges,
            )
            if len(ordered) < 3:
                continue
            metrics = _component_truth_metrics(graph, ordered, sorted(edge_set), true_prob)
            inference = _component_inference_metrics(graph, ordered, sorted(edge_set), true_prob, median_dist)
            if not _displayable_path_geometry(inference):
                continue
            is_compact = bool(inference["compact_candidate"])
            if is_compact:
                metrics["quality_score"] = min(float(metrics.get("quality_score", 0.0)), 0.18)
                metrics["compact_candidate"] = True
            components.append({
                "nodes": ordered,
                "edge_indices": sorted(edge_set),
                "confidence": float(metrics["quality_score"]),
                "model_confidence": float(metrics["model_confidence"]),
                "inference_score": float(inference["score"]),
                "inference_metrics": inference,
                "truth_metrics": metrics,
                "repair_insertions": int(max(0, len(edge_set) - len(beam_path.get("edge_indices", [])))),
                "compact_candidate": bool(is_compact),
                "attempts_tested": int(beam_path.get("attempts_tested", beam_width)),
                "beam_score": float(beam_path.get("beam_score", 0.0)),
                "source": "hybrid_mlp_beam_search",
            })


    # Select candidates only with model scores and measured geometry. TrackML
    # truth remains available downstream for validation, never for inference.
    components.sort(
        key=lambda c: (
            c.get("inference_score", 0.0),
            c.get("model_confidence", 0.0),
            len(c["nodes"]),
        ),
        reverse=True,
    )
    unique = []
    unique_sets: List[set] = []
    for comp in components:
        node_set = set(int(i) for i in comp.get("nodes", []))
        if len(node_set) < 3:
            continue
        duplicate = False
        for old in unique_sets:
            overlap = len(node_set.intersection(old)) / max(min(len(node_set), len(old)), 1)
            if overlap > 0.68:
                duplicate = True
                break
        if duplicate:
            continue
        unique.append(comp)
        unique_sets.append(node_set)
        if len(unique) >= int(max_tracks):
            break
    return unique


def predict_global_graphs(
    graphs: List[Dict[str, Any]],
    model_path: Any = "models/trackml_edge_gnn.pt",
    max_tracks: Optional[int] = 20,
    use_hybrid: bool = True,
    beam_width: int = 3,
    preview_limit: Optional[int] = None,
    decoder_variant: Optional[str] = None,
    event_truth: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    torch, _, F = _torch()
    from ml.track_decoder import VARIANTS, deployed_policy, generate_candidates, select_variant, materialize_component
    policy = deployed_policy() if decoder_variant is None else {"variant": decoder_variant, "status": "explicit"}
    decoder_variant = policy["variant"] if use_hybrid else "gnn_only"
    if decoder_variant not in VARIANTS:
        raise ValueError("Variante de reconstrução desconhecida.")
    model_paths = model_path if isinstance(model_path, (list, tuple)) else [model_path]
    model_paths = [str(path) for path in model_paths if path]
    if not model_paths:
        model_paths = ["models/trackml_edge_gnn.pt"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    loaded_paths = []
    for path in model_paths:
        model = load_model(path, required_task=GLOBAL_TASK)
        model.to(device)
        model.eval()
        models.append(model)
        loaded_paths.append(str(path))
    if policy.get("model_sha256"):
        import hashlib
        policy = dict(policy, validation_model_matches=len(loaded_paths) == 1 and
                      hashlib.sha256(Path(loaded_paths[0]).read_bytes()).hexdigest() == policy["model_sha256"])
    model_weights = np.asarray([float(getattr(model, "ensemble_weight", 0.5)) for model in models], dtype=np.float64)
    model_weights = model_weights / max(float(model_weights.sum()), 1e-9)
    decision_threshold = float(np.average(
        np.asarray([float(getattr(model, "decision_threshold", 0.5)) for model in models], dtype=np.float64),
        weights=model_weights,
    ))

    graph_probabilities = []
    with torch.no_grad():
        for graph in graphs:
            tg = arrays_to_torch_graph(graph, device)
            prob_stack = [F.softmax(model([tg])[0], dim=1).cpu().numpy()[:, 1] for model in models]
            graph_probabilities.append(np.average(np.stack(prob_stack), axis=0, weights=model_weights)
                                       if len(prob_stack) > 1 else prob_stack[0])
    candidates = generate_candidates(graphs, graph_probabilities, decision_threshold, VARIANTS[decoder_variant]["pool"])
    chosen, selection_audit = select_variant(candidates, decoder_variant)
    if max_tracks is not None:
        chosen = chosen[:max(1, int(max_tracks))]
    selected_by_graph = defaultdict(list)
    for order, candidate in enumerate(chosen):
        i = candidate["graph_index"]
        component = materialize_component(candidate, graphs[i], graph_probabilities[i])
        component["selection_order"] = order
        selected_by_graph[i].append(component)

    objects: List[Dict[str, Any]] = []
    predictions: List[Dict[str, Any]] = []
    samples = []
    reconstruction_mode = decoder_variant
    unique_edge_scores = {}
    for graph_index, graph in enumerate(graphs):
        true_prob = graph_probabilities[graph_index]
        edge_y = graph["edge_y"].astype(np.int64)
        hit_ids_for_metrics = graph["hit_ids"]
        for ei, (src, dst) in enumerate(graph["candidate_edge_index"].T):
            pair = tuple(sorted((int(hit_ids_for_metrics[src]), int(hit_ids_for_metrics[dst]))))
            key = (str(graph["event_id"]), *pair)
            old = unique_edge_scores.get(key, (0.0, 0, int(edge_y[ei])))
            unique_edge_scores[key] = (old[0] + float(true_prob[ei]), old[1] + 1, old[2])
        edge_pred = (true_prob >= decision_threshold).astype(np.int64)
        edge_acc = float((edge_pred == edge_y).mean()) if len(edge_y) else 0.0
        edge_tp = int(np.sum((edge_pred == 1) & (edge_y == 1)))
        edge_fp = int(np.sum((edge_pred == 1) & (edge_y == 0)))
        edge_fn = int(np.sum((edge_pred == 0) & (edge_y == 1)))
        edge_tn = int(np.sum((edge_pred == 0) & (edge_y == 0)))
        edge_precision_global = float(edge_tp / max(edge_tp + edge_fp, 1))
        edge_recall_global = float(edge_tp / max(edge_tp + edge_fn, 1))
        edge_f1_global = float(2.0 * edge_precision_global * edge_recall_global / max(edge_precision_global + edge_recall_global, 1e-9))
        edge_specificity_global = float(edge_tn / max(edge_tn + edge_fp, 1))
        edge_balanced_accuracy = float(0.5 * (edge_recall_global + edge_specificity_global))
        components = selected_by_graph[graph_index]
        points = np.asarray(graph.get("points_cm"), dtype=np.float32)
        pids = graph.get("particle_ids") or []
        graph_hit_ids = graph.get("hit_ids") or []
        graph_volume_ids = graph.get("volume_ids") or []
        graph_layer_ids = graph.get("layer_ids") or []
        all_candidate_edges = graph["candidate_edge_index"].T.astype(int)
        ranked_edge_indices = np.argsort(-true_prob, kind="stable").tolist()
        incident_preview = defaultdict(list)
        for edge_index in ranked_edge_indices:
            for node in all_candidate_edges[edge_index]:
                incident_preview[int(node)].append(edge_index)
        for comp_index, comp in enumerate(components):
            nodes = [int(i) for i in comp["nodes"] if int(i) < len(points)]
            if len(nodes) < 3:
                continue
            reco_traj = points[nodes].astype(float).tolist()
            metrics = comp.get("truth_metrics") or _component_truth_metrics(graph, nodes, comp.get("edge_indices", []), true_prob)
            truth_track = metrics.get("truth_track") or {}
            truth_traj = truth_track.get("trajectory") or []
            graph_truth_available = bool(graph.get("truth_available", graph.get("truth_tracks")))
            truth_match_available = bool(metrics.get("truth_match_available") and truth_traj)
            conf = float(
                metrics.get("quality_score", comp.get("confidence", 0.0))
                if graph_truth_available
                else comp.get("inference_score", comp.get("confidence", 0.0))
            )
            if graph_truth_available and not truth_match_available:
                conf = min(conf, 0.19)
            score_kind = (
                "post_hoc_trackml_validation"
                if truth_match_available
                else ("post_hoc_trackml_unmatched" if graph_truth_available else "inference_only")
            )
            grade = confidence_grade(conf)
            dominant_pid = str(metrics.get("dominant_pid") or f"gnn-{graph_index}-{comp_index}")
            reconstructed_hit_ids = [int(graph_hit_ids[node]) for node in nodes if 0 <= node < len(graph_hit_ids)]
            reconstructed_volume_ids = [int(graph_volume_ids[node]) for node in nodes if 0 <= node < len(graph_volume_ids)]
            reconstructed_layer_ids = [int(graph_layer_ids[node]) for node in nodes if 0 <= node < len(graph_layer_ids)]
            incident = set(e for node in nodes for e in incident_preview[node])
            candidate_preview_indices = sorted(incident, key=lambda e: float(true_prob[e]), reverse=True)[:260]
            if len(candidate_preview_indices) < 260:
                candidate_preview_indices += [e for e in ranked_edge_indices[:260] if e not in incident][:260 - len(candidate_preview_indices)]
            candidate_preview = [all_candidate_edges[index].tolist() for index in candidate_preview_indices]
            obj = {
                "type": "gnn_global_" + grade["key"],
                "color": grade["color"],
                "trajectory": reco_traj,
                "reco": {
                    "particle_id": dominant_pid,
                    "source_batch": int(truth_track.get("source_batch", 0) or 0),
                    "tracker_hits": int(len(reco_traj)),
                    "truth_tracker_hits": int(len(truth_traj)),
                    "gnn_hits": int(len(nodes)),
                    "volume_ids": reconstructed_volume_ids,
                    "layer_ids": reconstructed_layer_ids,
                    "source": "GNN em setor geométrico eta-phi",
                    "event_index": int(graph.get("event_index", graph_index)),
                    "event_id": graph.get("event_id"),
                    "source_graph_index": int(graph_index),
                    "confidence_grade": grade["label"],
                    "quality_score": conf,
                    "quality_score_kind": score_kind,
                    "validation_available": graph_truth_available,
                    "truth_match_available": truth_match_available,
                    "inference_score": float(comp.get("inference_score", 0.0)),
                    "reconstruction_source": comp.get("source", "component"),
                    "reconstruction_mode": reconstruction_mode,
                    "hybrid_enabled": bool(use_hybrid),
                    "beam_width": int(max(1, beam_width or 1)),
                    "edge_decision_threshold": decision_threshold,
                    "trajectory_fit": comp["trajectory_fit"],
                    "purity": float(metrics.get("purity", 0.0)),
                    "coverage": float(metrics.get("coverage", 0.0)),
                    "edge_precision": float(metrics.get("edge_precision", 0.0)),
                    "model_confidence": float(metrics.get("model_confidence", comp.get("model_confidence", 0.0))),
                    "inference_span_cm": float((comp.get("inference_metrics") or {}).get("span_cm", 0.0)),
                    "inference_outward_ratio": float((comp.get("inference_metrics") or {}).get("outward_ratio", 0.0)),
                    "inference_smoothness": float((comp.get("inference_metrics") or {}).get("smoothness", 0.0)),
                    "inference_layer_diversity": float((comp.get("inference_metrics") or {}).get("layer_diversity", 0.0)),
                    "spread_ratio": float(metrics.get("spread_ratio", 0.0)),
                    "median_segment_cm": float(metrics.get("median_segment_cm", 0.0)),
                    "short_segment_ratio": float(metrics.get("short_segment_ratio", 0.0)),
                    "direction_flip_ratio": float(metrics.get("direction_flip_ratio", 0.0)),
                    "component_spread_cm": float(metrics.get("component_spread_cm", 0.0)),
                    "truth_spread_cm": float(metrics.get("truth_spread_cm", 0.0)),
                    "repair_insertions": int(comp.get("repair_insertions", 0)),
                    "compact_candidate": bool(comp.get("compact_candidate") or metrics.get("compact_candidate")),
                    "attempts_tested": int(comp.get("attempts_tested", 1)),
                    "global_graph_hits": int(graph.get("selected_hit_count", len(points))),
                    "raw_event_hits": int(graph.get("raw_hit_count", len(points))),
                    "sector_rank": int(graph.get("sector_rank", graph_index)),
                    "candidate_recall": float(graph.get("candidate_recall", 0.0)),
                },
            }
            pred = {
                "object_index": len(objects),
                "selection_order": comp["selection_order"],
                "event_index": int(graph.get("event_index", graph_index)),
                "event_id": graph.get("event_id"),
                "sector_rank": int(graph.get("sector_rank", graph_index)),
                "source_graph_index": int(graph_index),
                "task": "trackml_geometric_sector_edge_classification",
                "predicted_particle": "gnn_global_" + grade["key"],
                "predicted_label": grade["key"],
                "confidence": conf,
                "confidence_kind": score_kind,
                "validation_available": graph_truth_available,
                "truth_match_available": truth_match_available,
                "model_confidence": float(metrics.get("model_confidence", comp.get("model_confidence", 0.0))),
                "inference_score": float(comp.get("inference_score", 0.0)),
                "inference_span_cm": float((comp.get("inference_metrics") or {}).get("span_cm", 0.0)),
                "inference_outward_ratio": float((comp.get("inference_metrics") or {}).get("outward_ratio", 0.0)),
                "inference_smoothness": float((comp.get("inference_metrics") or {}).get("smoothness", 0.0)),
                "inference_layer_diversity": float((comp.get("inference_metrics") or {}).get("layer_diversity", 0.0)),
                "reconstruction_source": comp.get("source", "component"),
                "reconstruction_mode": reconstruction_mode,
                "hybrid_enabled": bool(use_hybrid),
                "beam_width": int(max(1, beam_width or 1)),
                "edge_decision_threshold": decision_threshold,
                "trajectory_fit": comp["trajectory_fit"],
                "purity": float(metrics.get("purity", 0.0)),
                "coverage": float(metrics.get("coverage", 0.0)),
                "edge_precision": float(metrics.get("edge_precision", 0.0)),
                "spread_ratio": float(metrics.get("spread_ratio", 0.0)),
                "median_segment_cm": float(metrics.get("median_segment_cm", 0.0)),
                "short_segment_ratio": float(metrics.get("short_segment_ratio", 0.0)),
                "direction_flip_ratio": float(metrics.get("direction_flip_ratio", 0.0)),
                "component_spread_cm": float(metrics.get("component_spread_cm", 0.0)),
                "truth_spread_cm": float(metrics.get("truth_spread_cm", 0.0)),
                "repair_insertions": int(comp.get("repair_insertions", 0)),
                "compact_candidate": bool(comp.get("compact_candidate") or metrics.get("compact_candidate")),
                "attempts_tested": int(comp.get("attempts_tested", 1)),
                "confidence_grade": grade["label"],
                "confidence_color": grade["color"],
                "edge_accuracy": edge_acc,
                "edge_f1": edge_f1_global,
                "edge_balanced_accuracy": edge_balanced_accuracy,
                "edge_classifier_precision": edge_precision_global,
                "edge_classifier_recall": edge_recall_global,
                "probabilities": {
                    "excelente_80_100": 1.0 if grade["key"] == "excelente" else 0.0,
                    "boa_60_79": 1.0 if grade["key"] == "boa" else 0.0,
                    "aceitavel_40_59": 1.0 if grade["key"] == "aceitavel" else 0.0,
                    "instavel_20_39": 1.0 if grade["key"] == "instavel" else 0.0,
                    "falha_0_19": 1.0 if grade["key"] == "falha" else 0.0,
                },
                "edge_scores": [float(true_prob[i]) for i in comp.get("edge_indices", [])[:240]],
                "edge_labels": [int(edge_y[i]) for i in comp.get("edge_indices", [])[:240] if i < len(edge_y)],
                "candidate_edge_count": int(len(all_candidate_edges)),
                "candidate_edges": candidate_preview,
                "reconstructed_trajectory": reco_traj,
                "truth_trajectory": truth_traj,
                "truth_hit_ids": [int(value) for value in (truth_track.get("truth_hit_ids") or [])],
                "path_indices": nodes,
                "reconstructed_hit_ids": reconstructed_hit_ids,
                "reconstructed_volume_ids": reconstructed_volume_ids,
                "reconstructed_layer_ids": reconstructed_layer_ids,
                "selected_edge_indices": [int(i) for i in comp.get("edge_indices", [])],
                "truth_particle_id_majority": dominant_pid,
            }
            obj["ml_prediction"] = pred
            objects.append(obj)
            predictions.append(pred)
        if len(samples) < 4:
            samples.append(graph_training_sample(graph, true_prob, complete=True))

    # Restore the truth-independent selection order used by the benchmark.
    selected_pairs = sorted(zip(objects, predictions), key=lambda pair: pair[1]["selection_order"])
    objects = [pair[0] for pair in selected_pairs]
    predictions = [pair[1] for pair in selected_pairs]
    for index, pred in enumerate(predictions):
        pred["object_index"] = index

    from ml.reconstruction_metrics import reconstruction_metrics
    event_totals = {str(g["event_id"]): int(g.get("eligible_particle_count", 0)) for g in graphs}
    track_metrics = reconstruction_metrics(predictions, graphs, {"eligible_particles": sum(event_totals.values())})
    track_metrics["scope"] = "all_decoded_tracks_before_display_filter"
    from ml.trackml_scoring import evaluate_events
    official_metrics = evaluate_events(event_truth or {}, predictions)
    reconstructed_track_count = len(predictions)
    if preview_limit is not None:
        objects, predictions = objects[:max(1, int(preview_limit))], predictions[:max(1, int(preview_limit))]

    from ml.training_protocol import metrics as aggregate_edge_metrics
    edge_rows = list(unique_edge_scores.values())
    edge_metrics = aggregate_edge_metrics(
        [row[0] / row[1] for row in edge_rows], [row[2] for row in edge_rows], decision_threshold
    ) if edge_rows else None

    return {
        "objects": objects,
        "predictions": predictions,
        "samples": samples,
        "confidence_grades": CONFIDENCE_GRADES,
        "memory_paths_used": loaded_paths,
        "reconstruction_mode": reconstruction_mode,
        "hybrid_enabled": bool(use_hybrid),
        "beam_width": int(max(1, beam_width or 1)),
        "decision_threshold": decision_threshold,
        "ensemble_weights": [float(value) for value in model_weights.tolist()],
        "edge_metrics": edge_metrics,
        "reconstruction_metrics": track_metrics,
        "trackml_metrics": official_metrics,
        "decoder_policy": policy,
        "trajectory_selection": selection_audit,
        "reconstructed_track_count": reconstructed_track_count,
        "displayed_track_count": len(predictions),
        "edge_metrics_scope": "Todas as arestas candidatas dos setores processados, sem duplicar pares de hits; não é o evento inteiro.",
    }


