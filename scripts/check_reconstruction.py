"""Verify production predictions match the frozen validation experiment."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_reconstruction import cached_event, save_json
from ml.track_decoder import deployed_policy, select_variant
from ml.gnn_particle_classifier import load_model, predict_global_graphs
from ml.trackml_scoring import evaluate_tracks
from services.training_library import ensure_library
from core.app import create_app


def main():
    with create_app().app_context():
        state, _ = ensure_library()
        policy = deployed_policy()
        model_path = str(ROOT / "models/session/trackml_edge_gnn_session.pt")
        model = load_model(model_path).eval()
        eid = policy["validation_events"][0]
        data, _ = cached_event(state, eid, 4, model, policy["model_sha256"])
        expected, _ = select_variant(data["pools"][policy["configuration"]["pool"]], policy["variant"])
        expected_metric = evaluate_tracks(data["truth"], expected)
        full = predict_global_graphs(data["graphs"], model_path, max_tracks=None, event_truth={eid:data["truth"]})
        assert [c["hit_ids"] for c in expected] == [p["reconstructed_hit_ids"] for p in full["predictions"]]
        assert abs(full["trackml_metrics"]["trackml_score"]-expected_metric["trackml_score"]) < 1e-12
        assert full["trackml_metrics"]["conflicting_claims"] == 0
        assert full["decoder_policy"]["validation_model_matches"]
        for pred in full["predictions"]:
            graph = data["graphs"][pred["source_graph_index"]]
            assert pred["reconstructed_hit_ids"] == [int(graph["hit_ids"][i]) for i in pred["path_indices"]]
            assert len(pred["reconstructed_trajectory"]) == len(pred["reconstructed_hit_ids"])
            for e in pred["selected_edge_indices"]:
                assert set(graph["candidate_edge_index"][:,e]).issubset(pred["path_indices"])
        preview = predict_global_graphs(data["graphs"], model_path, max_tracks=None, preview_limit=1,
                                        event_truth={eid:data["truth"]})
        assert preview["trackml_metrics"] == full["trackml_metrics"]
        assert len(preview["predictions"]) == 1
        report = dict(event_id=eid, model_sha256=policy["model_sha256"], variant=policy["variant"],
                      metrics=full["trackml_metrics"], selection=full["trajectory_selection"],
                      benchmark_and_production_identical=True, preview_independent=True,
                      hit_indices_and_coordinates_consistent=True)
        save_json(ROOT / "reports/reconstruction_integration.json", report)
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
