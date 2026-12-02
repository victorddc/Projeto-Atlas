from __future__ import annotations

from flask import current_app, request
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from werkzeug.utils import secure_filename

from utils.trackml_reader import TRACKML_SUFFIXES, event_id_from_name, scan_trackml_events, suffix_from_name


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
    invalid = []
    with zipfile.ZipFile(temp_path) as zf:
        for member in zf.namelist():
            name = os.path.basename(member)
            if not name:
                continue
            if not name.lower().endswith(".csv"):
                invalid.append(name)
                continue
            if not event_id_from_name(name) or not suffix_from_name(name):
                invalid.append(name)
                continue
            target = os.path.join(upload_folder, secure_filename(name))
            with zf.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted.append(os.path.basename(target))
    try:
        os.remove(temp_path)
    except OSError:
        pass
    return extracted, invalid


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
    parent = str(Path(upload_folder).resolve().parent)
    removed_previous = []
    with tempfile.TemporaryDirectory(prefix="trackml-stage-", dir=parent) as staging_folder:
        saved = []
        invalid_names = []
        for file in files:
            name = secure_filename(file.filename)
            if name.lower().endswith(".zip"):
                extracted, invalid = _save_zip(file, staging_folder)
                saved.extend(extracted)
                invalid_names.extend(invalid)
                continue
            if not name.lower().endswith(".csv"):
                invalid_names.append(name)
                continue
            if not event_id_from_name(name) or not suffix_from_name(name):
                invalid_names.append(name)
                continue
            filepath = os.path.join(staging_folder, name)
            file.save(filepath)
            saved.append(name)

        if invalid_names:
            return {
                "error": "Arquivo fora do padrão TrackML. Use nomes como event000001000-hits.csv, event000001000-truth.csv, event000001000-particles.csv e event000001000-cells.csv.",
                "invalid_files": invalid_names,
                "validated_files": saved,
                "active_dataset_preserved": True,
            }, 400

        groups = {}
        for name in saved:
            eid = event_id_from_name(name)
            suffix = suffix_from_name(name)
            if eid and suffix:
                groups.setdefault(eid, set()).add(suffix)
        incomplete = {
            eid: sorted(set(TRACKML_SUFFIXES) - suffixes)
            for eid, suffixes in groups.items()
            if set(TRACKML_SUFFIXES) - suffixes
        }
        if incomplete:
            return {
                "error": "Grupo TrackML incompleto ou misturado. Envie hits, truth, particles e cells do mesmo event_id para cada evento.",
                "missing_by_event": incomplete,
                "validated_files": saved,
                "active_dataset_preserved": True,
            }, 400

        staged_events = scan_trackml_events(staging_folder)
        if not staged_events:
            return {
                "error": "Arquivos enviados, mas nenhum evento TrackML completo foi encontrado. Envie hits, truth, particles e cells do mesmo event_id.",
                "validated_files": saved,
                "active_dataset_preserved": True,
            }, 400

        removed_previous = _clear_upload_folder(upload_folder)
        for staged_path in Path(staging_folder).iterdir():
            if staged_path.is_file():
                shutil.move(str(staged_path), str(Path(upload_folder) / staged_path.name))

    events = scan_trackml_events(upload_folder)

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
