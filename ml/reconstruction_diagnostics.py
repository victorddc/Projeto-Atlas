"""Truth-assisted attribution of losses in offline reconstruction studies.

This module is for validation reports only.  Its oracle and truth-connected
branches must never be used as inference inputs or production predictions.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ml.training_protocol import metrics as edge_metrics
from ml.trackml_scoring import assign_hits, evaluate_tracks, score_submission


def _recoverable(sizes, totals):
    return sum(1 for pid, n in sizes.items() if int(totals.get(pid, 0)) >= 3 and int(n) >= 3 and 2 * int(n) > int(totals[pid]))


def _component_sizes(particles, edges):
    particles = [int(v) for v in particles]
    parent = list(range(len(particles)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edge_array = np.asarray(edges, dtype=np.int64)
    if edge_array.size:
        edge_array = edge_array.reshape(2, -1)
        for a, b in edge_array.T:
            if 0 <= a < len(parent) and 0 <= b < len(parent):
                ra, rb = find(int(a)), find(int(b))
                if ra != rb:
                    parent[rb] = ra
    counts = defaultdict(Counter)
    for index, pid in enumerate(particles):
        if pid:
            counts[find(index)][pid] += 1
    best = Counter()
    for component in counts.values():
        for pid, n in component.items():
            best[pid] = max(best[pid], int(n))
    return dict(best)


def _pool_matches(candidates, lookup, totals):
    matched = set()
    for candidate in candidates or []:
        hits = list(dict.fromkeys(int(h) for h in (candidate.get("hit_ids") or candidate.get("reconstructed_hit_ids") or [])))
        if len(hits) < 3:
            continue
        counts = Counter(int(lookup[h]) for h in hits if h in lookup and int(lookup[h]) != 0)
        if not counts:
            continue
        pid, n = counts.most_common(1)[0]
        if 2 * n > len(hits) and 2 * n > int(totals.get(pid, 0)):
            matched.add(pid)
    return matched


def diagnose_event(truth, graphs, probabilities, threshold, candidates, selected, residual_limit=0.1):
    if truth is None or not hasattr(truth, "columns") or not graphs or len(probabilities) != len(graphs):
        raise ValueError("Grafos/probabilidades ou limiar inválidos.")
    if not np.isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("Grafos/probabilidades ou limiar inválidos.")
    if truth["hit_id"].duplicated().any():
        raise ValueError("Truth contém hits duplicados.")
    hit_particle = {int(row.hit_id): int(row.particle_id) for row in truth[["hit_id", "particle_id"]].itertuples(index=False)}
    totals = Counter(pid for pid in hit_particle.values() if pid != 0)
    eligible = {pid for pid, n in totals.items() if n >= 3}
    truth_hits = set(hit_particle)
    all_selected, per_graph, unique_edges = set(), [], {}
    strict_sizes, pure_sizes, structural_sizes = {}, {}, {}
    candidate_true_pairs = set()
    all_true_pairs = set()
    same_particle_negative = 0

    for graph, raw_prob in zip(graphs, probabilities):
        ids = [int(v) for v in graph.get("hit_ids", [])]
        if len(ids) != len(set(ids)) or any(h not in hit_particle for h in ids):
            raise ValueError("Grafo contém hits duplicados ou inexistentes.")
        all_selected.update(ids)
        edges = np.asarray(graph.get("candidate_edge_index", []), dtype=np.int64)
        labels = np.asarray(graph.get("edge_y", []), dtype=np.int64).reshape(-1)
        prob = np.asarray(raw_prob, dtype=np.float64).reshape(-1)
        if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] != len(labels) or len(prob) != len(labels) or not np.isfinite(prob).all():
            raise ValueError("Probabilidades/arestas inválidas.")
        if len(edges.T) and (edges.min() < 0 or edges.max() >= len(ids)):
            raise ValueError("Índice de aresta fora do grafo.")
        particles = [hit_particle[h] for h in ids]
        per_graph.append((ids, particles))
        strict_edges, pure_edges, structural_edges = [], [], []
        attr = np.asarray(graph.get("edge_attr", []), dtype=np.float64)
        points = np.asarray(graph.get("points_cm", []), dtype=np.float64)
        volumes = np.asarray(graph.get("volume_ids", []), dtype=np.int64)
        layers = np.asarray(graph.get("layer_ids", []), dtype=np.int64)
        for i, (a, b) in enumerate(edges.T):
            a, b = int(a), int(b)
            pair = tuple(sorted((ids[a], ids[b])))
            pid_a, pid_b = particles[a], particles[b]
            if pid_a != 0 and pid_a == pid_b:
                all_true_pairs.add(pair)
                if int(labels[i]) == 0:
                    same_particle_negative += 1
                else:
                    candidate_true_pairs.add(pair)
            edge_key = (str(graph.get("event_id", "")), pair)
            if edge_key not in unique_edges:
                unique_edges[edge_key] = (float(prob[i]), int(labels[i]))
            if int(labels[i]) == 1:
                pure_edges.append((a, b))
            if prob[i] >= float(threshold):
                strict_edges.append((a, b))
            # A conservative, truth-blind geometric envelope for attribution.
            valid = True
            if len(points) == len(ids):
                distance = float(np.linalg.norm(points[b] - points[a]))
                minimum = float(np.linalg.norm(points[a]))
                if distance > max(2.4, 0.18 * max(minimum, 1.0)):
                    valid = False
            if len(volumes) == len(ids) and len(layers) == len(ids):
                if volumes[a] == volumes[b] and abs(int(layers[a]) - int(layers[b])) > 1:
                    valid = False
            if attr.ndim == 2 and attr.shape[0] == len(labels) and attr.shape[1] > 6:
                if attr[i, 0] > 4.2 or attr[i, 6] < 0.18:
                    valid = False
            if valid:
                structural_edges.append((a, b))
        for destination, values in ((strict_sizes, strict_edges), (pure_sizes, pure_edges), (structural_sizes, structural_edges)):
            part = _component_sizes(particles, values)
            for pid, size in part.items():
                destination[pid] = max(destination.get(pid, 0), size)

    unknown = all_selected - truth_hits
    if unknown:
        raise ValueError("Hits selecionados não existem na truth do evento.")
    union = Counter(hit_particle[h] for h in all_selected if hit_particle[h] != 0)
    raw_matches = {pid for pid, n in union.items() if pid in eligible and 2 * n > totals[pid]}
    single_sector_potential = max((_recoverable(Counter({hit_particle[h]: sum(1 for v in ids if hit_particle[v] == hit_particle[h]) for h in set(ids) if hit_particle[h] != 0}), totals) for ids, _ in per_graph), default=0)
    pure_connectivity = len({pid for pid, n in pure_sizes.items() if pid in eligible and 2 * n > totals[pid]})
    strict_connectivity = len({pid for pid, n in strict_sizes.items() if pid in eligible and 2 * n > totals[pid]})
    structural_connectivity = len({pid for pid, n in structural_sizes.items() if pid in eligible and 2 * n > totals[pid]})

    pool_matches = _pool_matches(candidates, hit_particle, totals) & eligible
    fit_candidates = []
    for candidate in candidates or []:
        fit = candidate.get("fit") if isinstance(candidate, dict) else None
        residual = fit.get("relative_residual") if isinstance(fit, dict) else None
        if residual is not None and np.isfinite(float(residual)) and float(residual) <= float(residual_limit):
            fit_candidates.append(candidate)
    fit_pool_matches = _pool_matches(fit_candidates, hit_particle, totals) & eligible

    selected = [dict(item) for item in (selected or []) if isinstance(item, dict)]
    submission, assignment = assign_hits(truth, selected)
    score, major, particle_counts = score_submission(truth, submission)
    final = evaluate_tracks(truth, selected)
    final_matches = int(final["matched_particles"])
    final_pids = set(int(v) for v in major.loc[major["good"], "particle_id"].tolist() if int(v) in eligible)

    edge_probs = [value[0] for value in unique_edges.values()]
    edge_labels = [value[1] for value in unique_edges.values()]
    edge_summary = edge_metrics(edge_probs, edge_labels, float(threshold)) if edge_probs else None
    selected_unique_hits = len(all_selected)
    hit_union_potential = len(raw_matches)
    losses = {
        "insufficient_selected_hits": max(0, len(eligible) - hit_union_potential),
        "split_between_sectors": max(0, hit_union_potential - single_sector_potential),
        "disconnected_in_candidate_graph": max(0, single_sector_potential - pure_connectivity),
        "strict_neural_branch": max(0, pure_connectivity - strict_connectivity),
        "structural_cuts": max(0, strict_connectivity - structural_connectivity),
        "pool_matches_rejected_by_fit": max(0, len(pool_matches) - len(fit_pool_matches)),
        "fit_pool_matches_missing_after_conflicts": max(0, len(fit_pool_matches) - len(final_pids)),
    }
    return {
        "event_hits": int(len(truth_hits)),
        "selected_unique_hits": int(selected_unique_hits),
        "hit_coverage": float(selected_unique_hits / max(len(truth_hits), 1)),
        "eligible_particles": int(len(eligible)),
        "hit_union_potential": int(hit_union_potential),
        "single_sector_potential": int(single_sector_potential),
        "pure_graph_connectivity_potential": int(pure_connectivity),
        "strict_neural_connectivity_potential": int(strict_connectivity),
        "structural_connectivity_potential": int(structural_connectivity),
        "losses": losses,
        "pool_particles_with_double_majority": int(len(pool_matches)),
        "fit_pool_particles_with_double_majority": int(len(fit_pool_matches)),
        "final": {**final, "trackml_score": float(score), "matched_particles": final_matches},
        "unique_edge_metrics": edge_summary,
        "same_particle_edges_labelled_negative": int(same_particle_negative),
        "candidate_pair_recall_sector_weighted": float(len(candidate_true_pairs) / max(len(all_true_pairs), 1)),
        "semantics": "Oracle puro usa truth apenas no diagnóstico. Potenciais não são desempenho real. Ramos neural estrito e cortes estruturais são separados; o híbrido usa conexões abaixo do limiar. Hipóteses do pool podem compartilhar hits; a saída final recebe uma associação por hit.",
    }
