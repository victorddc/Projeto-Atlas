"""Controlled reconstruction ablations on frozen weights and event partitions."""
import argparse
import ctypes
import hashlib
import json
import os
import pickle
import sys
import time
import platform
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from core.app import create_app
from services.training_library import ensure_library
from services.ml_service import _graph_coverage_summary
from utils.trackml_reader import read_event, scan_trackml_events, trackml_dataset_manifest, file_sha256
from ml.gnn_particle_classifier import _torch, load_model, arrays_to_torch_graph, trackml_event_to_global_edge_graph
from ml.track_decoder import VARIANTS, generate_candidates, select_variant
from ml.trackml_scoring import evaluate_tracks

CACHE_VERSION = "reconstruction_ablation_1"
PLAN = ROOT / "reports/reconstruction_campaign_plan.json"
CACHE = ROOT / "data/experiment_cache"


def code_hashes():
    return {name:file_sha256(str(ROOT / name)) for name in
            ("ml/gnn_particle_classifier.py", "ml/track_decoder.py", "ml/trajectory_quality.py",
             "ml/trackml_scoring.py", "utils/trackml_reader.py")}


def paired_intervals(events, variant, baseline="legacy", repetitions=10000):
    rng = np.random.default_rng(20260912)
    indices = rng.integers(0, len(events), size=(repetitions, len(events)))
    result = {}
    for metric in ("trackml_score", "efficiency_event", "fake_rate", "track_f1", "track_precision"):
        differences = np.asarray([e["variants"][variant][metric]-e["variants"][baseline][metric] for e in events])
        ci = np.quantile(differences[indices].mean(axis=1), [.025, .975])
        result[metric] = dict(mean_difference=float(differences.mean()), bootstrap_95_ci=ci.tolist())
    return result


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def prepare_plan(state):
    if PLAN.exists():
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        if plan["split_id"] != state["split_id"]:
            raise ValueError("A campanha pertence a outra divisão de eventos.")
        return plan
    previously_tested = set()
    for report in (ROOT / "reports").glob("library_test_*.json"):
        previous = json.loads(report.read_text(encoding="utf-8"))
        previously_tested.update(str(row["event_id"]) for row in previous["events"])
    plan = dict(split_id=state["split_id"], excluded_previous_test_events=sorted(previously_tested),
                partitions={role: sorted(e for e, r in state["roles"].items()
                                       if r == role and (role != "test" or e not in previously_tested))
                            for role in ("calibration", "validation", "test")},
                variants=VARIANTS, selection_metric="mean full-event TrackML score on validation",
                test_policy="Only evaluate after freezing the decoder and weights. Do not tune on final test results.")
    save_json(PLAN, plan)
    return plan


def peak_memory_mb():
    if os.name != "nt":
        return None
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in
                    ("peak", "working", "paged_peak", "paged", "nonpaged_peak", "nonpaged", "pagefile", "pagefile_peak")]
    counter = Counters()
    counter.cb = ctypes.sizeof(counter)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
    memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    memory_info.restype = wintypes.BOOL
    result = memory_info(process(), ctypes.byref(counter), counter.cb)
    return float(counter.peak / 1024**2) if result else None


def cached_event(state, eid, sectors, model, model_hash, force=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    identity = json.dumps([CACHE_VERSION, state["split_id"], eid, sectors, model_hash, state["file_versions"][eid]])
    key = hashlib.sha256(identity.encode()).hexdigest()[:24]
    path = CACHE / (key + ".pkl")
    if path.exists() and not force:
        # Private, generated cache: never used for uploaded pickle files.
        with path.open("rb") as stream:
            return pickle.load(stream), path
    index = next(i for i, e in enumerate(scan_trackml_events(state["folder"])) if e["event_id"] == eid)
    start = time.perf_counter()
    raw = read_event(state["folder"], index, max_hits=None)
    graphs = []
    for sector in range(sectors):
        g = trackml_event_to_global_edge_graph(raw, event_index=index, max_hits=640, sector_index=sector)
        if g is not None:
            graphs.append(g)
    graph_seconds = time.perf_counter()-start
    torch, _, F = _torch()
    start = time.perf_counter()
    with torch.no_grad():
        probabilities = [F.softmax(model([arrays_to_torch_graph(g, "cpu")])[0], dim=1)[:, 1].numpy() for g in graphs]
    data = dict(graphs=graphs, probabilities=probabilities, truth=raw["truth"][["hit_id", "particle_id", "weight"]],
                graph_seconds=graph_seconds, neural_seconds=time.perf_counter()-start, pools={}, pool_seconds={})
    with path.open("wb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return data, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", choices=("calibration", "validation", "test"), default="calibration")
    parser.add_argument("--events", type=int, default=2)
    parser.add_argument("--sectors", type=int, default=4)
    parser.add_argument("--model", default="models/session/trackml_edge_gnn_session.pt")
    parser.add_argument("--variants", default="all")
    parser.add_argument("--fresh-cache", action="store_true")
    args = parser.parse_args()
    if args.events < 1 or not 1 <= args.sectors <= 392:
        parser.error("Número de eventos/setores inválido.")
    variants = list(VARIANTS) if args.variants == "all" else args.variants.split(",")
    if set(variants)-set(VARIANTS):
        parser.error("Variante desconhecida.")
    with create_app().app_context():
        state, _ = ensure_library()
        plan = prepare_plan(state)
        chosen = plan["partitions"][args.partition][:args.events]
        model_path = ROOT / args.model
        digest = file_sha256(str(model_path))
        policy_path = ROOT / "models/reconstruction_policy.json"
        if args.partition == "test":
            if not policy_path.exists():
                raise ValueError("Congele primeiro a escolha do decodificador em reconstruction_policy.json.")
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            if policy["model_sha256"] != digest:
                raise ValueError("Os pesos diferem da versão congelada para teste.")
            if policy["code_sha256"] != code_hashes() or policy["split_id"] != state["split_id"]:
                raise ValueError("O código ou a divisão diferem da configuração congelada para teste.")
            if set(variants) - {"geometry", "gnn_only", "legacy", policy["variant"]}:
                raise ValueError("O teste admite apenas referências e a variante já escolhida.")
        model = load_model(str(model_path)).eval()
        report = dict(protocol=CACHE_VERSION, split_id=state["split_id"], partition=args.partition,
                      started_at=datetime.now(timezone.utc).isoformat(), code_sha256=code_hashes(),
                      platform=platform.platform(), device="cpu", torch_threads=4,
                      model_sha256=digest, threshold=model.decision_threshold, variants={v:VARIANTS[v] for v in variants},
                      sectors_per_event=args.sectors, events=[], python=sys.version,
                      memory_scope="peak working set of the whole benchmark process, including graphs and caches")
        output = ROOT / "reports" / f"reconstruction_{args.partition}_{digest[:12]}_{args.sectors}sectors.json"
        for eid in chosen:
            print(json.dumps(dict(stage="event", partition=args.partition, event_id=eid)), flush=True)
            data, cache_path = cached_event(state, eid, args.sectors, model, digest, args.fresh_cache)
            row = dict(event_id=eid, coverage=_graph_coverage_summary(data["graphs"]),
                       graph_seconds=data["graph_seconds"], neural_seconds=data["neural_seconds"], variants={})
            for pool in dict.fromkeys(VARIANTS[v]["pool"] for v in variants):
                if pool in data["pools"]:
                    continue
                start = time.perf_counter()
                data["pools"][pool] = generate_candidates(data["graphs"], data["probabilities"], model.decision_threshold, pool)
                data["pool_seconds"][pool] = time.perf_counter()-start
                with cache_path.open("wb") as stream:
                    pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
                print(json.dumps(dict(stage="candidates", event_id=eid, pool=pool, count=len(data["pools"][pool]))), flush=True)
            for variant in variants:
                start = time.perf_counter()
                selected, audit = select_variant(data["pools"][VARIANTS[variant]["pool"]], variant)
                selection_seconds = time.perf_counter()-start
                metric = evaluate_tracks(data["truth"], selected)
                metric.update(selection_audit=audit, decoder_seconds=data["pool_seconds"][VARIANTS[variant]["pool"]]+selection_seconds)
                row["variants"][variant] = metric
            row["process_peak_memory_mb"] = peak_memory_mb()
            report["events"].append(row)
            save_json(output, report)
            print(json.dumps(dict(stage="metrics", event_id=eid,
                variants={v:{k:row["variants"][v][k] for k in ("trackml_score", "matched_particles", "fake_rate", "decoder_seconds")} for v in variants})), flush=True)
        report["summary"] = {variant:{metric:float(np.mean([r["variants"][variant][metric] for r in report["events"]]))
                                      for metric in ("trackml_score", "efficiency_event", "fake_rate", "track_f1", "track_precision", "decoder_seconds")}
                             for variant in variants}
        if "legacy" in variants:
            report["paired_comparisons_to_legacy"] = {v:paired_intervals(report["events"], v) for v in variants if v != "legacy"}
            report["uncertainty"] = "Paired bootstrap over events, 10000 samples, seed 20260912. Descriptive intervals; no correction for multiple variant selection."
        if file_sha256(str(model_path)) != digest:
            raise RuntimeError("Os pesos mudaram durante a avaliação.")
        indices = {e["event_id"]: i for i,e in enumerate(scan_trackml_events(state["folder"]))}
        report["manifest"] = trackml_dataset_manifest(state["folder"], [indices[e] for e in chosen])
        report["complete"] = True
        save_json(output, report)
        print(json.dumps(dict(report=str(output), summary=report["summary"])), flush=True)


if __name__ == "__main__":
    main()
