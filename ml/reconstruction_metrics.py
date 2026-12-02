"""Track-level efficiency metrics using the full eligible-particle count."""

from __future__ import annotations


def reconstruction_metrics(predictions, graphs, coverage):
    eligible = set()
    graph_eligible = set()
    graph_denominator = 0
    event_denominators = {}
    for graph in graphs or []:
        event_id = str(graph.get("event_id", ""))
        tracks = graph.get("truth_tracks") or []
        for track in tracks:
            try:
                pid = str(int(track.get("particle_id")))
                hits = int(track.get("hit_count", track.get("selected_hit_count", 0)) or 0)
            except (TypeError, ValueError, OverflowError):
                continue
            if pid and pid != "0" and hits >= 3:
                key = (event_id, pid)
                eligible.add(key)
                graph_eligible.add(key)
        event_denominators[event_id] = max(event_denominators.get(event_id, 0), int(graph.get("eligible_particle_count", 0) or 0))

    coverage = coverage if isinstance(coverage, dict) else {}
    graph_denominator = len(graph_eligible)
    event_denominator = int(coverage.get("eligible_particles", 0) or 0) or sum(event_denominators.values()) or len(eligible)
    matched = set()
    accepted_predictions = 0
    duplicate_matches = 0
    false_tracks = 0
    for prediction in predictions or []:
        if not isinstance(prediction, dict):
            continue
        try:
            pid = str(int(prediction.get("truth_particle_id_majority", prediction.get("particle_id", 0)) or 0))
            purity = float(prediction.get("purity", 0.0) or 0.0)
            fraction = float(prediction.get("coverage", prediction.get("truth_coverage", 0.0)) or 0.0)
        except (TypeError, ValueError, OverflowError):
            false_tracks += 1
            continue
        event_id = str(prediction.get("event_id", ""))
        key = (event_id, pid)
        if pid != "0" and purity >= 0.5 and fraction >= 0.5 and (key in eligible or not event_id and any(x[1] == pid for x in eligible)):
            if key not in matched:
                matched.add(key)
                accepted_predictions += 1
            else:
                duplicate_matches += 1
        else:
            false_tracks += 1

    matched_count = len(matched)
    event_efficiency = matched_count / max(event_denominator, 1)
    graph_efficiency = len(matched.intersection(graph_eligible)) / max(graph_denominator, 1)
    precision = accepted_predictions / max(accepted_predictions + false_tracks + duplicate_matches, 1)
    f1 = 2.0 * precision * event_efficiency / max(precision + event_efficiency, 1e-12)
    total_tracks = len(predictions or [])
    return {
        "eligible_particles": int(event_denominator),
        "graph_eligible_particles": int(graph_denominator),
        "matched_particles": int(matched_count),
        "efficiency_event": float(event_efficiency),
        "efficiency_graph": float(graph_efficiency),
        "track_precision": float(precision),
        "track_f1": float(f1),
        "false_trajectories": int(false_tracks),
        "duplicate_matches": int(duplicate_matches),
        "duplicate_rate": float(duplicate_matches / max(total_tracks, 1)),
        "false_trajectory_rate": float((false_tracks + duplicate_matches) / max(total_tracks, 1)),
        "scope": "all_decoded_tracks_before_display_filter",
    }
