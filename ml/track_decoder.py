"""Auditable reconstruction variants with one common hit budget and evaluator."""
import numpy as np
import json
from pathlib import Path

from ml.trajectory_quality import fit_quality, select_trajectories


VARIANTS = {
    "legacy": dict(pool="legacy", preserve_order=True),
    "legacy_exclusive": dict(pool="legacy", disjoint=True),
    "gnn_only": dict(pool="gnn_only", disjoint=True),
    "geometry": dict(pool="geometry", disjoint=True),
    "strict_hybrid": dict(pool="strict", disjoint=True),
}
for pool in ("legacy", "strict"):
    for tolerance in (.02, .05, .10):
        VARIANTS[f"{pool}_fit_{tolerance:.2f}"] = dict(pool=pool, residual_limit=tolerance, disjoint=True)
for tolerance in (.05, .10):
    VARIANTS[f"legacy_fit_{tolerance:.2f}_split"] = dict(pool="legacy", residual_limit=tolerance,
                                                        disjoint=True, split_conflicts=True)


def _greedy_edge_paths(graph, probabilities, threshold, geometry=False):
    points = np.asarray(graph["points_cm"], dtype=float)
    edges = np.asarray(graph["candidate_edge_index"], dtype=int)
    radius = np.linalg.norm(points, axis=1)
    unit = points / np.maximum(radius[:, None], 1e-6)
    volume, layer = np.asarray(graph["volume_ids"]), np.asarray(graph["layer_ids"])
    src, dst = edges.copy()
    swap = radius[src] > radius[dst]
    src[swap], dst[swap] = dst[swap], src[swap].copy()
    distance = np.linalg.norm(points[dst] - points[src], axis=1)
    alignment = np.sum(unit[src] * unit[dst], axis=1)
    if geometry:
        score = np.exp(-1000*np.maximum(1-alignment, 0) - distance/100.)
        threshold = .05
    else:
        score = np.asarray(probabilities, dtype=float)
    valid = (score >= threshold) & (radius[dst] > radius[src] + .1) & (distance > .1)
    valid &= (volume[src] != volume[dst]) | (layer[src] != layer[dst])
    outgoing, incoming = {}, set()
    for e in np.argsort(-score, kind="stable"):
        if not valid[e]:
            continue
        a, b = int(src[e]), int(dst[e])
        if a in outgoing or b in incoming:
            continue
        outgoing[a] = (b, int(e))
        incoming.add(b)
    paths = []
    for root in sorted(set(outgoing)-incoming, key=lambda i: (radius[i], i)):
        nodes, links = [root], []
        while nodes[-1] in outgoing:
            node, e = outgoing[nodes[-1]]
            nodes.append(node)
            links.append(e)
        if len(nodes) >= 3:
            paths.append(dict(nodes=nodes, edge_indices=links,
                              model_confidence=float(np.mean(score[links])),
                              inference_score=float(np.mean(score[links]))))
    return paths


def generate_candidates(graphs, probabilities, threshold, pool, progress_callback=None):
    from ml.gnn_particle_classifier import _global_components_from_edges
    by_graph = []
    for index, (graph, prob) in enumerate(zip(graphs, probabilities)):
        if pool in {"geometry", "gnn_only"}:
            paths = _greedy_edge_paths(graph, prob, threshold, geometry=pool == "geometry")
        elif pool in {"legacy", "strict"}:
            paths = _global_components_from_edges(graph, prob, threshold=threshold,
                max_tracks=max(8, len(graph["hit_ids"])//3), use_hybrid=True, beam_width=3,
                strict_threshold=pool == "strict")
        else:
            raise ValueError("Decodificador desconhecido.")
        items = []
        for path in paths:
            nodes = path["nodes"]
            points = np.asarray(graph["points_cm"])[nodes].astype(float).tolist()
            items.append(dict(event_id=str(graph["event_id"]), graph_index=index,
                nodes=nodes, edge_indices=path["edge_indices"],
                hit_ids=[int(graph["hit_ids"][i]) for i in nodes], points=points,
                model_confidence=float(path.get("model_confidence", 0)),
                inference_score=float(path.get("inference_score", 0)), fit=fit_quality(points),
                source=pool, component=path))
        by_graph.append(items)
        if progress_callback:
            progress_callback(index+1, len(graphs))
    return [items[depth] for depth in range(max(map(len, by_graph), default=0))
            for items in by_graph if depth < len(items)]


def select_variant(candidates, variant):
    config = dict(VARIANTS[variant])
    config.pop("pool")
    return select_trajectories(candidates, **config)


def materialize_component(candidate, graph, probabilities):
    """Update graph indices and scores after cutting a contested path."""
    from ml.gnn_particle_classifier import _component_truth_metrics
    component = dict(candidate["component"], trajectory_fit=candidate["fit"])
    if "fragment_indices" not in candidate:
        return component
    nodes = [candidate["nodes"][i] for i in candidate["fragment_indices"]]
    node_set = set(nodes)
    edges = [e for e in component["edge_indices"]
             if all(int(n) in node_set for n in graph["candidate_edge_index"][:, e])]
    component.update(nodes=nodes, edge_indices=edges, source="conflict_free_fragment",
                     truth_metrics=_component_truth_metrics(graph, nodes, edges, probabilities),
                     model_confidence=float(np.mean(np.asarray(probabilities)[edges])) if edges else 0.,
                     inference_metrics={}, repair_insertions=0)
    return component


def deployed_policy():
    path = Path(__file__).resolve().parents[1] / "models/reconstruction_policy.json"
    if not path.exists():
        return {"variant": "legacy", "status": "no_validation_policy"}
    policy = json.loads(path.read_text(encoding="utf-8"))
    if policy.get("variant") not in VARIANTS:
        raise ValueError("Política de reconstrução desconhecida; revise reconstruction_policy.json.")
    return policy
