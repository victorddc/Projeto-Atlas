from flask import Blueprint
from controllers.ml_controller import train_gnn, train_gnn_stream, classify_gnn, status_gnn, preview_gnn

ml_bp = Blueprint("ml", __name__, url_prefix="/ml")

@ml_bp.post("/train")
def train():
    return train_gnn()

@ml_bp.get("/train/stream")
def train_stream():
    return train_gnn_stream()

@ml_bp.post("/classify")
def classify():
    return classify_gnn()

@ml_bp.get("/status")
def status():
    return status_gnn()

@ml_bp.get("/preview")
def preview():
    return preview_gnn()
