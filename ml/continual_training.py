"""Continual edge training with fixed calibration/validation holdouts.

This implementation deliberately keeps the serving model separate from the
latest learner state: each run can learn, while promotion requires improved
validation F1 without a precision or recall regression.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import numpy as np

from ml.training_protocol import (
    EVENT_PROTOCOL, PROTOCOL, calibrate_threshold, can_promote, graph_key, metrics,
    pack_replay, restore_replay, split_event_graphs, split_graphs,
)


def train(graphs, epochs=20, lr=8e-4, max_graphs=48,
          save_path="models/trackml_edge_gnn.pt", progress_callback=None, resume=True):
    from ml import gnn_particle_classifier as gnn

    torch, nn, F = gnn._torch()
    epochs = int(epochs)
    lr = float(lr)
    if not 1 <= epochs <= 500 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Informe 1 a 500 épocas e taxa de aprendizagem positiva e finita.")
    graphs = list(graphs or [])[:max(1, int(max_graphs))]
    graphs = [g for g in graphs if isinstance(g, dict) and len(np.asarray(g.get("edge_y", [])).reshape(-1))]
    if not graphs:
        raise ValueError("Nenhum grafo TrackML válido disponível para treino.")
    if any(bool(g.get("truth_candidates_forced")) for g in graphs):
        raise ValueError("Treino de produção não aceita arestas candidatas inseridas pela truth.")

    event_holdout = any(g.get("event_split") is not None for g in graphs)
    protocol = EVENT_PROTOCOL if event_holdout else PROTOCOL
    partitions, audit = split_event_graphs(graphs) if event_holdout else split_graphs(graphs)
    train_graphs = list(partitions.get("train") or [])
    calibration_graphs = list(partitions.get("calibration") or [])
    validation_graphs = list(partitions.get("validation") or [])
    if not train_graphs or not calibration_graphs or not validation_graphs:
        raise ValueError("A divisão fixa exige grafos de treino, calibração e validação.")
    for name, items in (("calibração", calibration_graphs), ("validação", validation_graphs)):
        labels = np.concatenate([np.asarray(g["edge_y"], dtype=np.int64) for g in items])
        if len(np.unique(labels)) != 2:
            raise ValueError(f"A divisão de {name} não contém as duas classes de aresta.")

    destination = Path(save_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    history_path = destination.with_name(destination.stem + "_training_history.json")
    memory_path = destination.with_name(destination.stem + "_memory.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = None
    resumed = False
    if resume and destination.is_file():
        try:
            checkpoint = gnn._load_torch_checkpoint(str(destination), map_location="cpu")
        except Exception:
            checkpoint = None
    compatible = bool(checkpoint and checkpoint.get("task") == gnn.GLOBAL_TASK)
    if compatible and checkpoint.get("training_protocol") not in (None, protocol):
        compatible = False
    library_split_ids = {str(g.get("library_split_id")) for g in graphs if g.get("library_split_id")}
    if compatible and event_holdout and checkpoint.get("library_split_id") not in (None, next(iter(library_split_ids), None)):
        raise ValueError("A memória pertence a outra divisão de eventos; calibração e validação não serão misturadas.")
    if compatible and event_holdout:
        seen = set(checkpoint.get("seen_training_event_ids") or [])
        reserved = {str(g.get("event_id")) for g in graphs if g.get("event_split") != "train"}
        if seen & reserved:
            raise ValueError("Um evento reservado já participou desta memória. A separação não será alterada silenciosamente.")

    if checkpoint and not compatible:
        checkpoint = None
    input_dim = int(graphs[0]["x"].shape[1])
    edge_dim = int(graphs[0]["edge_attr"].shape[1])
    hidden_dim = int((checkpoint or {}).get("hidden_dim", 48))
    model = gnn.build_model(input_dim=input_dim, edge_dim=edge_dim, hidden_dim=hidden_dim).to(device)
    if compatible and checkpoint:
        try:
            model.load_state_dict(checkpoint["learner_state_dict" if checkpoint.get("learner_state_dict") else "model_state_dict"])
            resumed = True
        except Exception:
            checkpoint = None
            compatible = False
            model = gnn.build_model(input_dim=input_dim, edge_dim=edge_dim, hidden_dim=hidden_dim).to(device)

    seed = 20260910 + 1009 * int((checkpoint or {}).get("training_runs", 0)) + 97 * int((checkpoint or {}).get("epochs_processed_total", 0))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2 ** 32 - 1))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if compatible and checkpoint and checkpoint.get("learner_optimizer_state_dict"):
        try:
            optimizer.load_state_dict(checkpoint["learner_optimizer_state_dict"])
            for group in optimizer.param_groups:
                group["lr"] = min(float(group.get("lr", lr)), lr)
        except (ValueError, KeyError):
            pass
    prior_lr = min((float(g.get("lr", lr)) for g in optimizer.param_groups), default=lr)
    training_event_ids = sorted({str(g.get("event_id")) for g in train_graphs if g.get("event_id") is not None})
    seen_before = set((checkpoint or {}).get("seen_training_event_ids") or [])
    novel_events = sorted(set(training_event_ids) - seen_before)
    restart_learning_rate = bool(resumed and novel_events and prior_lr < 0.0002)
    if restart_learning_rate:
        for group in optimizer.param_groups:
            group["lr"] = min(lr, 0.0002)

    prior_replay = restore_replay(checkpoint or {}) if compatible else []
    replay_used = min(len(prior_replay), 16)
    if prior_replay:
        train_graphs = train_graphs + prior_replay[:16]
    positive_edges = sum(int(np.count_nonzero(np.asarray(g["edge_y"]) == 1)) for g in train_graphs)
    negative_edges = sum(int(np.count_nonzero(np.asarray(g["edge_y"]) == 0)) for g in train_graphs)
    if positive_edges <= 0 or negative_edges <= 0:
        raise ValueError("Treino precisa de arestas positivas e negativas.")
    pos_weight = float(np.clip(negative_edges / max(positive_edges, 1), 1.0, 12.0))
    split_id = next(iter(library_split_ids), None)

    def loss_fn(logits, labels):
        per_edge = F.cross_entropy(logits, labels, weight=torch.tensor([1.0, pos_weight], device=device), reduction="none")
        probability = F.softmax(logits, dim=1).gather(1, labels.view(-1, 1)).squeeze(1).clamp_min(1e-4)
        return ((1.0 - probability).pow(1.5) * per_edge).mean()

    def predict(items):
        probabilities, labels, weighted_loss, count = [], [], 0.0, 0
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for graph in items:
                tg = gnn.arrays_to_torch_graph(graph, device)
                logits = model([tg])[0]
                y = tg["edge_y"]
                if len(y) == 0:
                    continue
                weighted_loss += float(loss_fn(logits, y).item()) * len(y)
                count += len(y)
                probabilities.append(F.softmax(logits, dim=1)[:, 1].cpu().numpy())
                labels.append(y.cpu().numpy())
        if was_training:
            model.train()
        if not labels:
            return np.asarray([], dtype=float), np.asarray([], dtype=np.int64), float("inf")
        return np.concatenate(probabilities), np.concatenate(labels), weighted_loss / max(count, 1)

    def evaluate():
        cp, cy, _ = predict(calibration_graphs)
        vp, vy, val_loss = predict(validation_graphs)
        threshold, calibration = calibrate_threshold(cp, cy, minimum_recall=0.0)
        return threshold, calibration, metrics(vp, vy, threshold), val_loss

    baseline_threshold, baseline_calibration, baseline_metrics, baseline_loss = evaluate()
    champion_metrics = (checkpoint or {}).get("saved_metrics") or (checkpoint or {}).get("baseline_metrics")
    if not isinstance(champion_metrics, dict) and compatible and checkpoint:
        champion_metrics = {
            "f1": float(checkpoint.get("best_val_f1", 0.0)),
            "precision": float(checkpoint.get("best_val_precision", 0.0)),
            "recall": float(checkpoint.get("best_val_recall", 0.0)),
        }
    if not compatible:
        champion_metrics = None
    best_metrics = copy.deepcopy(champion_metrics)
    best_threshold = float((checkpoint or {}).get("decision_threshold", baseline_threshold))
    best_loss = float((checkpoint or {}).get("best_val_loss", baseline_loss))
    best_epoch = int((checkpoint or {}).get("best_epoch", 0))
    best_weights = copy.deepcopy((checkpoint or {}).get("model_state_dict", model.state_dict()))
    best_optimizer = copy.deepcopy((checkpoint or {}).get("optimizer_state_dict", optimizer.state_dict()))
    history = list((checkpoint or {}).get("history") or [])[-200:]
    hard_cache = {}
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-5)
    if compatible and checkpoint and checkpoint.get("scheduler_state_dict"):
        try:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        except Exception:
            pass
    stale, patience, promoted = 0, 12, False

    def emit(payload):
        if progress_callback:
            progress_callback(payload)

    emit({
        "type": "training_start", "num_graphs": len(train_graphs), "epochs": epochs,
        "num_edges_trainable": positive_edges + negative_edges, "memory_status": "resumed" if resumed else "new",
        "validation_scope": protocol, "split_audit": audit,
        "baseline_metrics": baseline_metrics,
        "sample": gnn.graph_training_sample(train_graphs[0], complete=False),
    })
    epochs_run = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses, correct, total = [], 0, 0
        order = np.random.default_rng(seed + epoch).permutation(len(train_graphs))
        for index in order:
            graph = train_graphs[int(index)]
            key = graph_key(graph)
            hard_scores = hard_cache.get(key)
            sampled = gnn._balanced_training_edge_view(graph, seed + epoch * 7919 + int(index), 8.0, hard_scores)
            if sampled is None:
                continue
            batch = gnn.arrays_to_torch_graph(sampled, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model([batch])[0]
            labels = batch["edge_y"]
            loss = loss_fn(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss não finita; o checkpoint anterior foi preservado.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.5, error_if_nonfinite=True)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))
            correct += int((logits.detach().argmax(dim=1) == labels).sum().item())
            total += int(len(labels))
            if (int(index) + 1) % 10 == 0:
                hard_cache[key] = gnn._edge_true_probs(model, graph, device)
        threshold, calibration, candidate, val_loss = evaluate()
        accepted = can_promote(candidate, best_metrics, baseline_metrics, resumed)
        if accepted:
            best_metrics = dict(candidate)
            best_threshold = float(threshold)
            best_loss = float(val_loss)
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            best_optimizer = copy.deepcopy(optimizer.state_dict())
            promoted = True
            stale = 0
        else:
            stale += 1
        scheduler.step(float(candidate.get("f1", 0.0)))
        row = {
            "epoch": int(epoch), "run_epoch": int(epoch),
            "train_loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            "train_accuracy": float(correct / max(total, 1)), "val_loss": float(val_loss),
            "decision_threshold": float(threshold), "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "checkpoint_accepted": bool(accepted), "best_val_f1": float((best_metrics or {}).get("f1", 0.0)),
            "calibration_f1": float(calibration.get("f1", 0.0)), "selection_score": float(candidate.get("selection_score", candidate.get("f1", 0.0))),
        }
        history.append(row)
        epochs_run = epoch
        emit({"type": "epoch", "epoch": epoch, "epochs": epochs, "row": row,
              "best_val_f1": row["best_val_f1"], "best_val_accuracy": float(candidate.get("accuracy", 0.0))})
        if stale >= patience:
            break

    learner_weights = copy.deepcopy(model.state_dict())
    learner_optimizer = copy.deepcopy(optimizer.state_dict())
    model.load_state_dict(best_weights)
    saved_metrics = dict(best_metrics or baseline_metrics)
    replay_graphs = pack_replay(train_graphs, torch, limit=16)
    seen_training_ids = sorted(seen_before | set(training_event_ids))
    epochs_processed = int((checkpoint or {}).get("epochs_processed_total", 0)) + epochs_run
    epochs_trained = int((checkpoint or {}).get("epochs_trained_total", 0)) + epochs_run
    training_runs = int((checkpoint or {}).get("training_runs", 0)) + 1
    checkpoint_data = {
        "task": gnn.GLOBAL_TASK, "training_protocol": protocol,
        "model_state_dict": best_weights, "optimizer_state_dict": best_optimizer,
        "learner_state_dict": learner_weights, "learner_optimizer_state_dict": learner_optimizer,
        "scheduler_state_dict": scheduler.state_dict(), "input_dim": input_dim, "edge_dim": edge_dim,
        "hidden_dim": hidden_dim, "decision_threshold": float(best_threshold),
        "best_val_f1": float(saved_metrics.get("f1", 0.0)),
        "best_val_precision": float(saved_metrics.get("precision", 0.0)),
        "best_val_recall": float(saved_metrics.get("recall", 0.0)),
        "best_val_accuracy": float(saved_metrics.get("accuracy", 0.0)),
        "best_val_balanced_accuracy": float(saved_metrics.get("balanced_accuracy", 0.0)),
        "best_selection_score": float(saved_metrics.get("selection_score", saved_metrics.get("f1", 0.0))),
        "best_val_loss": float(best_loss), "baseline_val_loss": float(baseline_loss),
        "baseline_metrics": baseline_metrics, "saved_metrics": saved_metrics,
        "baseline_calibration_metrics": baseline_calibration, "history": history[-200:],
        "best_epoch": int(best_epoch), "epochs_processed_total": epochs_processed,
        "epochs_trained_total": epochs_trained, "training_runs": training_runs,
        "random_seed": int(seed), "seen_training_event_ids": seen_training_ids,
        "library_split_id": split_id, "validation_scope": protocol, "split_audit": audit,
        "replay_graphs": replay_graphs,
    }
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(checkpoint_data, temporary)
    os.replace(temporary, destination)
    history_payload = {"task": gnn.GLOBAL_TASK, "protocol": protocol, "history": history[-200:],
                      "best_epoch": int(best_epoch), "saved_metrics": saved_metrics, "split_audit": audit}
    history_temp = history_path.with_name(history_path.name + ".tmp")
    history_temp.write_text(json.dumps(history_payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(history_temp, history_path)
    memory_payload = {
        "task": gnn.GLOBAL_TASK, "protocol": protocol, "epochs_processed_total": epochs_processed,
        "epochs_trained_total": epochs_trained, "training_runs": training_runs,
        "seen_training_event_ids": seen_training_ids, "replay_graphs_stored": len(replay_graphs),
        "library_split_id": split_id, "last_training_event_ids": training_event_ids,
    }
    memory_temp = memory_path.with_name(memory_path.name + ".tmp")
    memory_temp.write_text(json.dumps(memory_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(memory_temp, memory_path)

    status = "promoted" if promoted else "retained"
    note = "O modelo foi promovido após melhora em validação sem regressão de precisão/recall." if promoted else "O aprendiz foi salvo, mas o modelo em uso foi preservado pela regra de promoção."
    emit({"type": "training_complete", "status": status, "best_val_f1": saved_metrics.get("f1", 0.0)})
    return {
        "status": "ok", "task_key": gnn.GLOBAL_TASK, "task": "EdgeGNN + MLP com aprendizagem contínua",
        "model_path": str(destination), "history_path": str(history_path), "memory_path": str(memory_path),
        "history": history[-200:], "best_epoch": int(best_epoch), "epochs_requested": epochs,
        "epochs_run": epochs_run, "epochs_before_run": int((checkpoint or {}).get("epochs_processed_total", 0)),
        "epochs_processed_total": epochs_processed, "epochs_trained_total": epochs_trained,
        "training_runs": training_runs, "resumed": resumed, "memory_status": "resumed" if resumed else "new",
        "memory_loaded": resumed, "best_val_f1": float(saved_metrics.get("f1", 0.0)),
        "best_val_accuracy": float(saved_metrics.get("accuracy", 0.0)),
        "best_val_balanced_accuracy": float(saved_metrics.get("balanced_accuracy", 0.0)),
        "best_val_loss": float(best_loss), "baseline_val_loss": float(baseline_loss),
        "baseline_metrics": baseline_metrics, "saved_metrics": saved_metrics,
        "baseline_calibration_metrics": baseline_calibration, "learner_resumed": resumed,
        "metric_delta": {k: float(saved_metrics.get(k, 0.0)) - float((champion_metrics or baseline_metrics).get(k, 0.0)) for k in ("f1", "precision", "recall", "average_precision")},
        "model_promoted": promoted, "promotion_status": status, "improved": promoted, "retained": not promoted,
        "early_stopped": epochs_run < epochs, "learning_rate_final": float(optimizer.param_groups[0]["lr"]),
        "learning_rate_restarted": restart_learning_rate, "novel_training_event_ids": novel_events,
        "validation_is_independent_event": False,
        "validation_scope": "held-out-events-internal" if event_holdout else "particle-holdout-transductive",
        "validation_note": "A validação interna seleciona o modelo; o teste de pesquisa permanece reservado.",
        "note": note, "replay_graphs_used": replay_used, "replay_graphs_stored": len(replay_graphs),
        "num_graphs": len(graphs), "num_training_graphs": len(train_graphs),
        "num_calibration_graphs": len(calibration_graphs), "num_validation_graphs": len(validation_graphs),
        "num_edges_trainable": int(positive_edges + negative_edges),
        "true_edges": int(positive_edges), "negative_sampling_ratio": 8.0,
        "positive_class_weight": pos_weight, "false_edges": int(negative_edges),
        "visual_batches": gnn.graph_visual_batches(train_graphs[0], true_prob=gnn._edge_true_probs(model, train_graphs[0], device), max_batches=10),
        "sample_prediction": gnn.graph_training_sample(train_graphs[0], true_prob=gnn._edge_true_probs(model, train_graphs[0], device), complete=True),
        "split_audit": audit,
    }
