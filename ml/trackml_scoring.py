"""Full-event hit assignment and TrackML weighted double-majority scoring.

Metric definition: https://github.com/LAL/trackml-library/blob/master/trackml/score.py
Our vectorized implementation uses the same strict (> 50%) two majorities and
normalizes weights by the full event, never by the selected graph or preview.
"""
import numpy as np
import pandas as pd


def assign_hits(truth, tracks):
    """One assignment per hit. Conflicts use inference order, never truth labels.

    Unclaimed hits receive distinct singleton IDs in a valid complete submission.
    This avoids accidentally turning all unclaimed hits into a reconstructed track.
    """
    hits = truth["hit_id"].to_numpy(dtype=np.int64)
    if len(np.unique(hits)) != len(hits):
        raise ValueError("Truth contém hit_id duplicado.")
    owner = {}
    valid = set(hits.tolist())
    conflicts = 0
    for index, track in enumerate(tracks, 1):
        for hit in set(int(h) for h in track.get("hit_ids", track.get("reconstructed_hit_ids", []))):
            if hit not in valid:
                raise ValueError(f"Trajetória contém hit {hit} inexistente no evento.")
            if hit in owner:
                conflicts += 1
            else:
                owner[hit] = index
    assignment = np.arange(len(tracks) + 1, len(tracks) + len(hits) + 1, dtype=np.int64)
    for row, hit in enumerate(hits):
        if int(hit) in owner:
            assignment[row] = owner[int(hit)]
    return pd.DataFrame({"hit_id": hits, "track_id": assignment}), dict(
        claimed_hits=len(owner), conflicting_claims=conflicts, unclaimed_hits=len(hits)-len(owner))


def score_submission(truth, submission):
    """Score a concrete, complete one-to-one submission against full-event truth."""
    if not {"hit_id", "particle_id", "weight"}.issubset(truth.columns):
        raise ValueError("O score TrackML exige hit_id, particle_id e weight.")
    if len(submission) != len(truth) or set(submission.hit_id) != set(truth.hit_id):
        raise ValueError("A submissão precisa conter exatamente os hits do evento.")
    rows = truth[["hit_id", "particle_id", "weight"]].merge(submission, on="hit_id", validate="one_to_one")
    if rows.track_id.isna().any() or (rows.track_id < 0).any() or (rows.track_id != np.floor(rows.track_id)).any():
        raise ValueError("track_id deve ser inteiro não negativo para todo hit.")
    weights = rows.weight.to_numpy(float)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Pesos TrackML inválidos ou soma nula.")
    counts = rows.groupby("particle_id").size()
    pair = rows.groupby(["track_id", "particle_id"], sort=True).agg(n=("hit_id", "size"), weight=("weight", "sum")).reset_index()
    major = pair.sort_values(["track_id", "n", "particle_id"], ascending=[True, False, True]).drop_duplicates("track_id")
    major["track_hits"] = major.track_id.map(rows.groupby("track_id").size())
    major["particle_hits"] = major.particle_id.map(counts)
    major["good"] = (2 * major.n > major.track_hits) & (2 * major.n > major.particle_hits)
    return float(major.loc[major.good, "weight"].sum() / weights.sum()), major, counts


def evaluate_tracks(truth, tracks):
    submission, assignment_audit = assign_hits(truth, tracks)
    weighted, major, particle_counts = score_submission(truth, submission)
    # Reconstruction counts exclude the singleton placeholders of missed hits.
    reco = major[(major.track_id <= len(tracks)) & (major.track_hits >= 3)]
    eligible = particle_counts[(particle_counts.index != 0) & (particle_counts >= 3)]
    good = reco[reco.good & reco.particle_id.isin(eligible.index)]
    matched = int(good.particle_id.nunique())
    total = len(reco)
    precision = matched / total if total else 0.
    efficiency = matched / len(eligible) if len(eligible) else 0.
    return dict(protocol="full_event_hit_assignment_strict_majority_v1", trackml_score=weighted,
                reconstructed_tracks=total, proposed_tracks=len(tracks), matched_particles=matched,
                eligible_particles=len(eligible), efficiency_event=efficiency, track_precision=precision,
                track_f1=2*precision*efficiency/max(precision+efficiency, 1e-12),
                fake_rate=1-len(good)/total if total else 0.,
                duplicate_rate=(len(good)-matched)/total if total else 0.,
                **assignment_audit,
                definition="Score ponderado TrackML: maioria estrita nos hits da trajetória e da partícula. Denominador: evento inteiro. Hits sem hipótese recebem IDs singleton; sua contribuição ao score segue a mesma regra oficial.")


def evaluate_events(event_truth, predictions):
    """Macro TrackML score, micro count metrics, before any preview filtering."""
    events = []
    for event_id, truth in event_truth.items():
        tracks = [p for p in predictions if str(p["event_id"]) == str(event_id)]
        events.append(dict(event_id=str(event_id), **evaluate_tracks(truth, tracks)))
    if not events:
        return None
    result = {key: sum(e[key] for e in events) for key in
              ("matched_particles", "eligible_particles", "reconstructed_tracks", "proposed_tracks",
               "claimed_hits", "conflicting_claims", "unclaimed_hits")}
    precision = result["matched_particles"] / max(result["reconstructed_tracks"], 1)
    efficiency = result["matched_particles"] / max(result["eligible_particles"], 1)
    result.update(protocol=events[0]["protocol"], scope="all_decoded_tracks_before_display_filter",
                  trackml_score=float(np.mean([e["trackml_score"] for e in events])),
                  track_precision=precision, efficiency_event=efficiency,
                  track_f1=2*precision*efficiency/max(precision+efficiency, 1e-12),
                  fake_rate=1-precision if result["reconstructed_tracks"] else 0.,
                  duplicate_rate=0., events=events, definition=events[0]["definition"],
                  aggregation="Mean event TrackML score; particle/track counts pooled across events")
    return result
