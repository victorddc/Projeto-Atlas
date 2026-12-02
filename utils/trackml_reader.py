from __future__ import annotations

import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

TRACKML_SUFFIXES = ("hits", "cells", "particles", "truth")


def event_id_from_name(name: str) -> Optional[str]:
    m = re.search(r"event(\d+)-(hits|cells|particles|truth)\.csv$", name, flags=re.I)
    return m.group(1) if m else None


def suffix_from_name(name: str) -> Optional[str]:
    m = re.search(r"event\d+-(hits|cells|particles|truth)\.csv$", name, flags=re.I)
    return m.group(1).lower() if m else None


def scan_trackml_events(folder: str) -> List[dict]:
    root = Path(folder)
    events: Dict[str, dict] = {}
    if not root.exists():
        return []
    for path in root.glob("event*-*.csv"):
        eid = event_id_from_name(path.name)
        suffix = suffix_from_name(path.name)
        if not eid or not suffix:
            continue
        events.setdefault(eid, {"event_id": eid, "files": {}})["files"][suffix] = str(path)
    out = []
    for eid, item in events.items():
        files = item["files"]
        if "hits" in files and "truth" in files:
            out.append({
                "event_id": eid,
                "files": files,
                "complete": all(s in files for s in TRACKML_SUFFIXES),
            })
    out.sort(key=lambda x: x["event_id"])
    return out


def get_event_by_index(folder: str, index: int = 0) -> dict:
    events = scan_trackml_events(folder)
    if not events:
        raise FileNotFoundError(
            "Nenhum evento TrackML encontrado. Envie pelo menos os CSVs event*-hits.csv e event*-truth.csv; "
            "para treino completo, inclua também event*-particles.csv e event*-cells.csv."
        )
    if index < 0 or index >= len(events):
        raise IndexError(f"Evento {index} fora do intervalo. Eventos disponíveis: 0 até {len(events)-1}.")
    return events[index]


def read_event(folder: str, index: int = 0, max_hits: Optional[int] = None) -> dict:
    event = get_event_by_index(folder, index)
    files = event["files"]
    hits = pd.read_csv(files["hits"])
    truth = pd.read_csv(files["truth"])
    particles = pd.read_csv(files["particles"]) if "particles" in files else pd.DataFrame()
    cells = pd.read_csv(files["cells"]) if "cells" in files else pd.DataFrame()
    if max_hits is not None and len(hits) > max_hits:
        # Mantém hits com truth primeiro para preservar trajetórias; fallback só se necessário.
        hits = hits.head(int(max_hits)).copy()
        truth = truth[truth["hit_id"].isin(set(hits["hit_id"].values))].copy()
        if not cells.empty:
            cells = cells[cells["hit_id"].isin(set(hits["hit_id"].values))].copy()
    return {"event": event, "hits": hits, "truth": truth, "particles": particles, "cells": cells}


def particle_kinematics(particles: pd.DataFrame) -> Dict[int, dict]:
    if particles is None or particles.empty:
        return {}
    out = {}
    for row in particles.itertuples(index=False):
        pid = int(getattr(row, "particle_id"))
        px = float(getattr(row, "px", 0.0)); py = float(getattr(row, "py", 0.0)); pz = float(getattr(row, "pz", 0.0))
        pt = float(np.hypot(px, py))
        p = float(np.sqrt(px*px + py*py + pz*pz))
        theta = float(np.arctan2(pt, pz if abs(pz) > 1e-12 else 1e-12))
        eta = float(-np.log(np.tan(max(theta, 1e-9)/2.0))) if pt > 0 else 0.0
        phi = float(np.arctan2(py, px))
        out[pid] = {
            "particle_id": pid,
            "vx": float(getattr(row, "vx", 0.0)),
            "vy": float(getattr(row, "vy", 0.0)),
            "vz": float(getattr(row, "vz", 0.0)),
            "px": px, "py": py, "pz": pz, "pt": pt, "p": p, "eta": eta, "phi": phi,
            "charge": int(getattr(row, "q", 0)),
            "nhits": int(getattr(row, "nhits", 0)),
        }
    return out


def cell_sums(cells: pd.DataFrame) -> Dict[int, float]:
    if cells is None or cells.empty or "hit_id" not in cells.columns or "value" not in cells.columns:
        return {}
    s = cells.groupby("hit_id")["value"].sum()
    return {int(k): float(v) for k, v in s.items()}
