from __future__ import annotations

import os
import re
import zipfile
import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

TRACKML_SUFFIXES = ("hits", "cells", "particles", "truth")


@lru_cache(maxsize=256)
def _file_sha256_cached(path: str, size: int, mtime_ns: int) -> str:
    """Hash one concrete file version without re-reading it on every request."""
    del size, mtime_ns
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: str) -> str:
    try:
        absolute = os.path.abspath(path)
        stat = os.stat(absolute)
        return _file_sha256_cached(absolute, int(stat.st_size), int(stat.st_mtime_ns))
    except (OSError, ValueError):
        return ""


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


def trackml_dataset_manifest(folder: str, event_indices: Optional[List[int]] = None) -> dict:
    """Return an auditable description of the dataset and the events used.

    Filenames and hashes are persisted in experiment history; absolute paths and
    raw detector rows are intentionally omitted.
    """
    events = scan_trackml_events(folder)
    if event_indices is None:
        selected_pairs = list(enumerate(events))
    else:
        selected_pairs = []
        seen = set()
        for raw_index in event_indices:
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                continue
            if index in seen or index < 0 or index >= len(events):
                continue
            seen.add(index)
            selected_pairs.append((index, events[index]))

    # Hash only files actually used by this experiment, not the entire library.
    # Ordering retains the existing key for a single-event upload.
    hashes, all_file_parts = {}, []
    for _, event in sorted(selected_pairs):
        for suffix, path in sorted(event["files"].items()):
            digest = file_sha256(path)
            if not digest:
                raise OSError(f"Não foi possível auditar o arquivo {os.path.basename(path)}.")
            hashes[path] = digest
            all_file_parts.append(f"{event['event_id']}:{suffix}:{digest}")
    dataset_key = hashlib.sha256("|".join(all_file_parts).encode("utf-8")).hexdigest()[:20] if all_file_parts else "trackml-local"

    event_rows = []
    for index, event in selected_pairs:
        files = event.get("files") or {}
        file_rows = []
        for suffix in TRACKML_SUFFIXES:
            path = files.get(suffix)
            if not path:
                continue
            try:
                size_bytes = int(os.path.getsize(path))
            except OSError:
                size_bytes = 0
            file_rows.append({
                "kind": suffix,
                "name": os.path.basename(path),
                "size_bytes": size_bytes,
                "sha256": hashes.get(path) or file_sha256(path),
            })
        event_rows.append({
            "event_index": int(index),
            "event_id": str(event.get("event_id", index)),
            "complete": bool(event.get("complete")),
            "files": file_rows,
        })

    event_ids = [row["event_id"] for row in event_rows]
    if not event_ids:
        label = "TrackML sem evento selecionado"
    elif len(event_ids) == 1:
        label = f"TrackML event{event_ids[0]}"
    else:
        preview = ", ".join(f"event{value}" for value in event_ids[:3])
        suffix = f" +{len(event_ids) - 3}" if len(event_ids) > 3 else ""
        label = f"TrackML {preview}{suffix}"
    return {
        "dataset_key": dataset_key,
        "identity_scope": "selected_event_contents",
        "label": label,
        "event_ids": event_ids,
        "selected_event_count": len(event_rows),
        "dataset_event_count": len(events),
        "file_count": sum(len(row["files"]) for row in event_rows),
        "events": event_rows,
    }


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
    raw_counts = {
        "hits": int(len(hits)),
        "truth": int(len(truth)),
        "particles": int(len(particles)),
        "cells": int(len(cells)),
    }
    truncated = False
    if max_hits is not None and len(hits) > int(max_hits):
        # Preserve complete truth trajectories. Taking the first N CSV rows can
        # cut a particle in half and silently teach/reconstruct a false path.
        limit = max(1, int(max_hits))
        available_hit_ids = set(int(value) for value in hits["hit_id"].values)
        linked_truth = truth[truth["hit_id"].isin(available_hit_ids)].copy()
        selected_ids = []
        selected_set = set()
        real_truth = linked_truth[linked_truth["particle_id"].astype(np.int64) != 0]
        groups = []
        for particle_id, group in real_truth.groupby("particle_id", sort=False):
            ids = [int(value) for value in group["hit_id"].values]
            groups.append((int(particle_id), ids))
        groups.sort(key=lambda item: (-len(item[1]), item[0]))
        for _, ids in groups:
            unique_ids = [value for value in ids if value not in selected_set]
            if len(selected_ids) + len(unique_ids) > limit:
                continue
            selected_ids.extend(unique_ids)
            selected_set.update(unique_ids)

        if len(selected_ids) < limit:
            # Fill the remaining budget with noise/unassociated hits only; do
            # not append a partial real trajectory after preserving groups.
            noise_ids = linked_truth[linked_truth["particle_id"].astype(np.int64) == 0]["hit_id"].tolist()
            for raw_hit_id in noise_ids:
                hit_id = int(raw_hit_id)
                if hit_id in selected_set:
                    continue
                selected_ids.append(hit_id)
                selected_set.add(hit_id)
                if len(selected_ids) >= limit:
                    break

        if not selected_ids:
            selected_ids = [int(value) for value in hits["hit_id"].head(limit).values]
            selected_set = set(selected_ids)
        hits = hits[hits["hit_id"].isin(selected_set)].copy().sort_values("hit_id")
        truth = truth[truth["hit_id"].isin(selected_set)].copy()
        if not cells.empty:
            cells = cells[cells["hit_id"].isin(selected_set)].copy()
        truncated = True
    return {
        "event": event,
        "hits": hits,
        "truth": truth,
        "particles": particles,
        "cells": cells,
        "read_metadata": {
            "raw_counts": raw_counts,
            "selected_counts": {
                "hits": int(len(hits)),
                "truth": int(len(truth)),
                "particles": int(len(particles)),
                "cells": int(len(cells)),
            },
            "max_hits": int(max_hits) if max_hits is not None else None,
            "truncated": bool(truncated),
            "selection_policy": "complete_truth_trajectories_then_noise" if truncated else "all_rows",
        },
    }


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
