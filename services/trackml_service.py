from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.trackml_reader import read_event, scan_trackml_events, particle_kinematics, cell_sums

MM_TO_CM = 0.1
COLORS = ["#00d9ff", "#20f58b", "#ffd21f", "#d95cff", "#ff3b64", "#ff8a24"]
TYPE_ORDER = ["track_quality", "track_central", "track_forward", "track_lowpt", "track_sparse", "track_noise"]
ETA_PHI_BINS = (128, 96)
ETA_PHI_RANGE = ((-3.0, 3.0), (-np.pi, np.pi))
TYPE_TO_LABEL = {
    "track_quality": "Trajetória de alta qualidade",
    "track_central": "Trajetória central",
    "track_forward": "Trajetória avançada |η| alto",
    "track_lowpt": "Trajetória de baixo pT",
    "track_sparse": "Trajetória com poucos hits",
    "track_noise": "Ruído / sem partícula",
}


def _wrap_phi(phi: float) -> float:
    return float((float(phi) + np.pi) % (2*np.pi) - np.pi)


def _eta_from_xyz(x, y, z):
    pt = float(np.hypot(x, y))
    theta = float(np.arctan2(pt, z if abs(z) > 1e-12 else 1e-12))
    return float(-np.log(np.tan(max(theta, 1e-9)/2.0))) if pt > 0 else 0.0


def _track_type(nhits: int, pt: float, eta: float = 0.0) -> str:
    """Classificação didática de candidatos de trajetória TrackML.

    O objetivo aqui não é PID (elétron/múon/fóton), e sim separar padrões
    de reconstrução que existem nos arquivos TrackML: qualidade por número
    de hits, região em pseudorapidez e baixo pT. A prioridade de baixo pT
    vem antes do número de hits para evitar que quase tudo vire uma única
    classe azul quando as tracks têm muitos hits.
    """
    if nhits <= 2:
        return "track_sparse"
    if pt < 0.5:
        return "track_lowpt"
    if abs(float(eta)) >= 2.5:
        return "track_forward"
    if nhits >= 14:
        return "track_quality"
    if nhits >= 8:
        return "track_central"
    return "track_sparse"


def _empty_heatmap_bucket() -> dict:
    return {
        "eta": [],
        "phi": [],
        "weight": [],
        "raw_hit_count": 0,
        "plotted_hit_count": 0,
        "aggregated": True,
        "aggregation": "eta_phi_weighted_histogram",
        "bin_counts": {"eta": ETA_PHI_BINS[0], "phi": ETA_PHI_BINS[1]},
        "eta_range": list(ETA_PHI_RANGE[0]),
        "phi_range": [float(ETA_PHI_RANGE[1][0]), float(ETA_PHI_RANGE[1][1])],
        "weight_definition": "ocupacao_por_hit_mais_log1p_sinal_das_celulas",
    }


def _aggregate_eta_phi_hits(hits: pd.DataFrame, cell_map: Dict[int, float]) -> dict:
    """Aggregate all selected hits without shipping one JSON triple per hit."""
    bucket = _empty_heatmap_bucket()
    bucket["raw_hit_count"] = int(len(hits))
    if hits.empty:
        return bucket

    x = hits["x"].to_numpy(dtype=np.float64, copy=False) * MM_TO_CM
    y = hits["y"].to_numpy(dtype=np.float64, copy=False) * MM_TO_CM
    z = hits["z"].to_numpy(dtype=np.float64, copy=False) * MM_TO_CM
    radius = np.hypot(x, y)
    theta = np.arctan2(radius, z)
    theta = np.clip(theta, 1e-9, np.pi - 1e-9)
    eta = -np.log(np.tan(theta / 2.0))
    phi = np.arctan2(y, x)

    if cell_map:
        signal = hits["hit_id"].map(cell_map).fillna(0.0).to_numpy(dtype=np.float64, copy=False)
        # Every hit contributes occupancy 1; the cell signal only increases its weight.
        weights = 1.0 + np.log1p(np.maximum(signal, 0.0))
    else:
        weights = np.ones(len(hits), dtype=np.float64)

    valid = (
        np.isfinite(eta)
        & np.isfinite(phi)
        & np.isfinite(weights)
        & (eta >= ETA_PHI_RANGE[0][0])
        & (eta <= ETA_PHI_RANGE[0][1])
    )
    bucket["plotted_hit_count"] = int(valid.sum())
    if not np.any(valid):
        return bucket

    histogram, eta_edges, phi_edges = np.histogram2d(
        eta[valid],
        phi[valid],
        bins=ETA_PHI_BINS,
        range=ETA_PHI_RANGE,
        weights=weights[valid],
    )
    eta_indices, phi_indices = np.nonzero(histogram > 0)
    eta_centers = (eta_edges[:-1] + eta_edges[1:]) * 0.5
    phi_centers = (phi_edges[:-1] + phi_edges[1:]) * 0.5
    bucket["eta"] = eta_centers[eta_indices].astype(float).tolist()
    bucket["phi"] = phi_centers[phi_indices].astype(float).tolist()
    bucket["weight"] = histogram[eta_indices, phi_indices].astype(float).tolist()
    return bucket


def _sort_hits_for_particle(df: pd.DataFrame, kin: dict) -> pd.DataFrame:
    if df.empty:
        return df
    vx = float(kin.get("vx", 0.0)); vy = float(kin.get("vy", 0.0)); vz = float(kin.get("vz", 0.0))
    # TrackML está em mm. Ordenamos pela distância ao vértice de produção para manter a trajetória física.
    d = np.sqrt((df["tx"].astype(float)-vx)**2 + (df["ty"].astype(float)-vy)**2 + (df["tz"].astype(float)-vz)**2)
    return df.assign(_dist=d).sort_values("_dist")


def build_trackml_simulation(upload_folder: str, start_event: int = 0, n_events: int = 1, max_tracks: int = 90, event_read_limit: Optional[int] = 3) -> dict:
    events = scan_trackml_events(upload_folder)
    if not events:
        raise FileNotFoundError("Nenhum conjunto TrackML ativo encontrado em uploads.")
    if start_event < 0:
        start_event = 0
    if start_event >= len(events):
        start_event = max(0, len(events) - 1)
    remaining_events = max(1, len(events) - start_event)
    read_limit = remaining_events if event_read_limit is None else max(1, int(event_read_limit))
    n_events = max(1, min(int(n_events), read_limit, remaining_events))
    selected_indices = list(range(start_event, min(start_event+n_events, len(events))))
    all_objects = []
    summaries = []
    heatmap_points = {"pixel": _empty_heatmap_bucket(), "strip": _empty_heatmap_bucket()}
    for event_index in selected_indices:
        data = read_event(upload_folder, event_index)
        event_id = data["event"]["event_id"]
        hits = data["hits"]
        truth = data["truth"]
        particles = data["particles"]
        cells = data["cells"]
        kin_map = particle_kinematics(particles)
        cell_map = cell_sums(cells)
        merged = truth.merge(hits, on="hit_id", how="left", suffixes=("", "_hit"))
        # Volumes 7, 8 e 9 formam o pixel TrackML; os demais volumes rastreadores
        # entram como strip. O histograma usa todos os hits e preserva contagens
        # exatas, mas envia apenas células ocupadas para manter a interface leve.
        pixel_mask = hits["volume_id"].astype(np.int64).isin((7, 8, 9))
        for bucket_name, subset in (("pixel", hits[pixel_mask]), ("strip", hits[~pixel_mask])):
            aggregated = _aggregate_eta_phi_hits(subset, cell_map)
            target = heatmap_points[bucket_name]
            target["eta"].extend(aggregated["eta"])
            target["phi"].extend(aggregated["phi"])
            target["weight"].extend(aggregated["weight"])
            target["raw_hit_count"] += int(aggregated["raw_hit_count"])
            target["plotted_hit_count"] += int(aggregated["plotted_hit_count"])
        real = merged[merged["particle_id"].astype(np.int64) != 0].copy()
        # Escolhe trajetórias reais do TrackML, mas preservando diversidade visual por classe.
        # Se pegarmos apenas as tracks com mais hits, quase tudo vira "alta qualidade" (azul),
        # o que é correto para as primeiras tracks, mas ruim para inspeção visual e treino didático.
        candidates = []
        for pid, group in real.groupby("particle_id"):
            pid = int(pid)
            kin = kin_map.get(pid, {})
            nh = int(len(group))
            pt = float(kin.get("pt", 0.0))
            eta = float(kin.get("eta", 0.0))
            if nh < 2:
                continue
            ttype = _track_type(nh, pt, eta)
            score = (nh, pt)
            candidates.append((pid, nh, pt, eta, ttype, score))

        buckets = {key: [] for key in TYPE_ORDER}
        for row in candidates:
            buckets.setdefault(row[4], []).append(row)
        for key in buckets:
            buckets[key].sort(key=lambda x: x[5], reverse=True)

        selected = []
        max_tracks = int(max_tracks)
        quota = max(1, max_tracks // max(len(TYPE_ORDER), 1))
        used = set()
        for key in TYPE_ORDER:
            for row in buckets.get(key, [])[:quota]:
                if row[0] not in used and len(selected) < max_tracks:
                    selected.append(row)
                    used.add(row[0])
        remaining = sorted(candidates, key=lambda x: x[5], reverse=True)
        for row in remaining:
            if len(selected) >= max_tracks:
                break
            if row[0] not in used:
                selected.append(row)
                used.add(row[0])

        track_rows = selected
        for obj_idx, (pid, nh, pt, eta, pretype, _score) in enumerate(track_rows):
            kin = kin_map.get(pid, {"pt": pt, "eta": eta, "phi": 0.0, "charge": 0, "nhits": nh})
            group = _sort_hits_for_particle(real[real["particle_id"].astype(np.int64) == pid].copy(), kin)
            trajectory = [(float(r.tx)*MM_TO_CM, float(r.ty)*MM_TO_CM, float(r.tz)*MM_TO_CM) for r in group.itertuples(index=False)]
            if len(trajectory) < 2:
                continue
            ttype = pretype
            color = COLORS[TYPE_ORDER.index(ttype)]
            avg_cell = float(np.mean([cell_map.get(int(h), 0.0) for h in group["hit_id"].values])) if cell_map else 0.0
            reco = {
                "particle_id": str(pid),
                "track_label": f"Trajetória {obj_idx + 1}",
                "track_class": TYPE_TO_LABEL[ttype],
                "pt_gev": {"nominal": float(kin.get("pt", 0.0))},
                "p": float(kin.get("p", 0.0)),
                "px": float(kin.get("px", 0.0)),
                "py": float(kin.get("py", 0.0)),
                "pz": float(kin.get("pz", 0.0)),
                "eta": float(kin.get("eta", _eta_from_xyz(*trajectory[-1]))),
                "phi": _wrap_phi(float(kin.get("phi", math.atan2(trajectory[-1][1], trajectory[-1][0])))),
                "charge": int(kin.get("charge", 0)),
                "vx": float(kin.get("vx", 0.0)) * MM_TO_CM,
                "vy": float(kin.get("vy", 0.0)) * MM_TO_CM,
                "vz": float(kin.get("vz", 0.0)) * MM_TO_CM,
                "tracker_hits": int(nh),
                "tracker_hits_available": True,
                "spacepoints": int(nh),
                "avg_cell_value": avg_cell,
                "first_hit_id": int(group["hit_id"].iloc[0]) if "hit_id" in group.columns and len(group) else None,
                "last_hit_id": int(group["hit_id"].iloc[-1]) if "hit_id" in group.columns and len(group) else None,
                "source": "TrackML hits/truth/particles/cells",
            }
            all_objects.append({
                "type": ttype,
                "trajectory": trajectory,
                "color": color,
                "stop_reason": "fim_dos_hits_trackml",
                "reco": reco,
                "event_index": int(event_index),
                "event_id": event_id,
                "object_index": len(all_objects),
            })
        noise_hits = int((merged["particle_id"].astype(np.int64) == 0).sum())
        summaries.append({
            "event_index": int(event_index),
            "event_id": event_id,
            "n_hits": int(len(hits)),
            "n_truth_rows": int(len(truth)),
            "n_particles": int(len(particles)) if particles is not None else 0,
            "n_cells": int(len(cells)) if cells is not None else 0,
            "n_noise_hits": noise_hits,
            "n_tracks_drawn": int(len(track_rows)),
            "delta_met_gev": 0.0,
        })
    return {
        "start_event": int(start_event),
        "n_events": len(selected_indices),
        "total_events": len(events),
        "profile": {"name": "TrackML", "source": "TrackML CSV", "pt_scale_to_gev": 1.0},
        "tree_key": "TrackML CSV",
        "objects": all_objects,
        "event_summaries": summaries,
        "heatmap_points": heatmap_points if selected_indices else {"pixel": _empty_heatmap_bucket(), "strip": _empty_heatmap_bucket()},
    }
