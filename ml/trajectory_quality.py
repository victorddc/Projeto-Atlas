"""Whole-trajectory geometry and truth-independent conflict resolution."""
import math
import numpy as np


def fit_quality(points):
    """Fit a line or a local helix; return residual relative to hit spacing.

    This is a geometric consistency test, not a Kalman fit or material model.
    Observed coordinates are never replaced with fitted coordinates.
    """
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3 or not np.isfinite(xyz).all():
        return dict(relative_residual=float("inf"), residual_cm=float("inf"), kind="invalid")
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    spacing = max(float(np.median(step)), 1e-6)
    centered = xyz - xyz.mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    line_residual = centered - np.outer(centered @ vectors[0], vectors[0])
    residual = float(np.sqrt(np.mean(np.sum(line_residual**2, axis=1))))
    kind = "line"
    # Center/scaling avoid an ill-conditioned circle solve for distant endcaps.
    xy = centered[:, :2] / spacing
    design = np.column_stack((2*xy, np.ones(len(xy))))
    circle, _, rank, singular = np.linalg.lstsq(design, (xy**2).sum(axis=1), rcond=None)
    if rank == 3 and singular[-1] > singular[0]*1e-8:
        radial = xy - circle[:2]
        radii = np.linalg.norm(radial, axis=1)
        radius = float(np.mean(radii))
        angles = np.unwrap(np.arctan2(radial[:, 1], radial[:, 0]))
        turns = np.diff(angles)
        if np.all(turns >= -1e-5) or np.all(turns <= 1e-5):
            arc = (angles - angles[0]) * radius * spacing
            line_z = np.column_stack((arc, np.ones(len(arc))))
            z_fit = line_z @ np.linalg.lstsq(line_z, xyz[:, 2], rcond=None)[0]
            helix_residual = float(np.sqrt(np.mean(((radii-radius)*spacing)**2 + (xyz[:, 2]-z_fit)**2)))
            if helix_residual < residual:
                residual, kind = helix_residual, "helix"
    return dict(relative_residual=residual/spacing, residual_cm=residual, kind=kind)


def select_trajectories(candidates, residual_limit=None, disjoint=False, min_hits=3, preserve_order=False,
                        split_conflicts=False):
    """Choose whole hypotheses; no truth fields are read and no hits are invented.

    Disjoint selection is a deterministic greedy weighted set packing heuristic.
    Its diagnostic counts distinguish quality rejection and shared-hit rejection.
    """
    accepted, rejected_quality = [], 0
    for index, candidate in enumerate(candidates):
        points, hits = candidate["points"], candidate["hit_ids"]
        if len(hits) < min_hits or len(set(hits)) != len(hits):
            rejected_quality += 1
            continue
        fit = candidate.get("fit") or fit_quality(points)
        residual = fit["relative_residual"]
        if not math.isfinite(residual) or (residual_limit is not None and residual > residual_limit):
            rejected_quality += 1
            continue
        confidence = max(0., min(float(candidate.get("model_confidence", .5)), 1.))
        if residual_limit is None:
            priority = float(candidate.get("inference_score", confidence))
        else:
            priority = math.log1p(len(hits)-2) * confidence * math.exp(-residual/max(residual_limit, 1e-6))
        accepted.append(dict(candidate, fit=fit, selection_priority=priority, _order=index))
    if not preserve_order:
        accepted.sort(key=lambda c: (-c["selection_priority"], -len(c["hit_ids"]), c["_order"]))
    chosen, claimed, duplicate_sets = [], set(), []
    rejected_conflict, recovered_fragments = 0, 0
    for candidate in accepted:
        event = str(candidate["event_id"])
        hit_set = {(event, int(h)) for h in candidate["hit_ids"]}
        if disjoint:
            conflict = bool(claimed & hit_set)
        else:
            conflict = any(len(hit_set & old) / max(1, min(len(hit_set), len(old))) > .68 for old in duplicate_sets)
        if conflict:
            rejected_conflict += 1
            if split_conflicts and disjoint:
                # Keep contiguous unclaimed pieces only. Never bridge a removed hit.
                segments, segment = [], []
                for i, hit in enumerate(candidate["hit_ids"]):
                    if (event, int(hit)) in claimed:
                        if segment:
                            segments.append(segment)
                        segment = []
                    else:
                        segment.append(i)
                if segment:
                    segments.append(segment)
                for indices in segments:
                    if len(indices) < min_hits:
                        continue
                    fragment = dict(candidate, hit_ids=[candidate["hit_ids"][i] for i in indices],
                                    points=[candidate["points"][i] for i in indices], fragment_indices=indices)
                    fragment["fit"] = fit_quality(fragment["points"])
                    if residual_limit is not None and fragment["fit"]["relative_residual"] > residual_limit:
                        continue
                    chosen.append(fragment)
                    claimed.update((event, int(h)) for h in fragment["hit_ids"])
                    recovered_fragments += 1
            continue
        chosen.append(candidate)
        claimed.update(hit_set)
        duplicate_sets.append(hit_set)
    return chosen, dict(proposed=len(candidates), accepted=len(chosen), rejected_quality=rejected_quality,
                        rejected_conflict=rejected_conflict, unique_hits=len(claimed),
                        disjoint=disjoint, residual_limit=residual_limit, min_hits=min_hits,
                        recovered_fragments=recovered_fragments, split_conflicts=split_conflicts)
