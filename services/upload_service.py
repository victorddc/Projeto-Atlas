from __future__ import annotations

from flask import current_app, request
import os
import zipfile
from pathlib import Path
from werkzeug.utils import secure_filename

from utils.trackml_reader import scan_trackml_events


def _clear_upload_folder(upload_folder):
    removed = []
    root = Path(upload_folder)
    if not root.exists():
        return removed
    for path in root.iterdir():
        if path.is_file():
            try:
                path.unlink()
                removed.append(path.name)
            except OSError:
                pass
    return removed


def _save_zip(file, upload_folder):
    filename = secure_filename(file.filename)
    temp_path = os.path.join(upload_folder, filename)
    file.save(temp_path)
    extracted = []
    with zipfile.ZipFile(temp_path) as zf:
        for member in zf.namelist():
            name = os.path.basename(member)
            if not name.lower().endswith(".csv"):
                continue
            if not name.lower().startswith("event"):
                continue
            target = os.path.join(upload_folder, secure_filename(name))
            with zf.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted.append(os.path.basename(target))
    try:
        os.remove(temp_path)
    except OSError:
        pass
    return extracted


def process_root_upload():
    """Recebe arquivos TrackML.

    Mantive o nome da função para não quebrar as rotas antigas, mas agora ela aceita:
    - vários CSVs TrackML no mesmo upload; ou
    - um ZIP contendo event*-hits.csv, event*-truth.csv, event*-particles.csv e event*-cells.csv.
    """
    files = request.files.getlist("file")
    if not files:
        return {"error": "nenhum arquivo TrackML enviado"}, 400
    files = [f for f in files if f and f.filename]
    if not files:
        return {"error": "nome de arquivo vazio"}, 400

    upload_folder = current_app.config["UPLOAD_FOLDER"]
    os.makedirs(upload_folder, exist_ok=True)
    removed_previous = _clear_upload_folder(upload_folder)

    saved = []
    for file in files:
        name = secure_filename(file.filename)
        if name.lower().endswith(".zip"):
            saved.extend(_save_zip(file, upload_folder))
            continue
        if not name.lower().endswith(".csv"):
            continue
        filepath = os.path.join(upload_folder, name)
        file.save(filepath)
        saved.append(name)

    events = scan_trackml_events(upload_folder)
    if not events:
        return {
            "error": "Arquivos enviados, mas nenhum evento TrackML completo foi encontrado. Envie pelo menos hits.csv e truth.csv do mesmo evento.",
            "saved": saved,
        }, 400

    current_app.config["TRACKML_UPLOAD_FOLDER"] = upload_folder
    current_app.config["ROOT_FILE_PATH"] = None  # compatibilidade: não usamos mais ROOT

    return {
        "status": "ok",
        "dataset_type": "trackml",
        "active_filename": f"TrackML: {events[0]['event_id']}",
        "saved": saved,
        "removed_previous": removed_previous,
        "total_events": len(events),
        "events": events,
    }


def list_uploaded_files():
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    os.makedirs(upload_folder, exist_ok=True)
    events = scan_trackml_events(upload_folder)
    return {
        "dataset_type": "trackml",
        "files": events,
        "active_filename": f"TrackML: {events[0]['event_id']}" if events else None,
    }


def select_active_root():
    # TrackML usa conjunto de arquivos no diretório; não precisa selecionar ROOT único.
    events = scan_trackml_events(current_app.config["UPLOAD_FOLDER"])
    if not events:
        return {"error": "nenhum dataset TrackML ativo"}, 404
    return {"status": "ok", "active_filename": f"TrackML: {events[0]['event_id']}"}


def get_active_root():
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    events = scan_trackml_events(upload_folder)
    if not events:
        return {"active_filename": None, "path": None, "folder": upload_folder, "dataset_type": "trackml"}
    return {"active_filename": f"TrackML: {events[0]['event_id']}", "path": upload_folder, "folder": upload_folder, "dataset_type": "trackml"}


def clear_uploaded_files():
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    os.makedirs(upload_folder, exist_ok=True)
    removed = _clear_upload_folder(upload_folder)
    current_app.config["ROOT_FILE_PATH"] = None
    return {"status": "ok", "removed": removed}


def get_active_root_stats():
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    events = scan_trackml_events(upload_folder)
    if not events:
        return {"error": "Nenhum dataset TrackML ativo no momento."}, 404
    return {
        "status": "ok",
        "dataset_type": "trackml",
        "active_filename": f"TrackML: {events[0]['event_id']}",
        "total_events": len(events),
        "tree_key": "TrackML CSV",
        "profile": {"name": "TrackML", "source": "hits/truth/particles/cells CSV"},
        "events": events,
    }
