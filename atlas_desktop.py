from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from werkzeug.serving import make_server


APP_TITLE = "Simulador de Colisoes P-P"
HOST = "127.0.0.1"
DEFAULT_PORT = 5000


PROJECT_DIR = Path(__file__).resolve().parent
LOG_FILE = PROJECT_DIR / "atlas_desktop.log"
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from core.app import create_app  # noqa: E402


def write_log(message: str) -> None:
    try:
        with LOG_FILE.open("a", encoding="utf-8") as log:
            log.write(message.rstrip() + "\n")
    except Exception:
        pass


def show_error_dialog(title: str, message: str) -> None:
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
    except Exception:
        print(f"{title}: {message}")


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((host, port)) != 0


def is_atlas_server(host: str, port: int) -> bool:
    """Identify an already-running copy before starting another Flask server."""
    try:
        request = Request(
            f"http://{host}:{port}/ml/status",
            headers={"Accept": "application/json"},
        )
        with urlopen(request, timeout=4.0) as response:
            payload = response.read(4096).decode("utf-8", errors="replace")
        return '"required_task"' in payload and '"model_path"' in payload
    except (HTTPError, URLError, OSError, TimeoutError):
        return False


class FlaskDesktopServer(threading.Thread):
    def __init__(self, host: str, port: int) -> None:
        super().__init__(daemon=True)
        self.host = host
        self.port = port
        self.app = create_app()
        self._server = make_server(host, port, self.app, threaded=True)
        self._context = self.app.app_context()
        self._context.push()

    def run(self) -> None:
        self._server.serve_forever()

    def shutdown(self) -> None:
        try:
            self._server.shutdown()
        finally:
            try:
                self._context.pop()
            except Exception:
                pass


class ExistingAtlasServer:
    """No-op handle used when this launcher reuses an existing local server."""

    def __init__(self, port: int) -> None:
        self.port = port

    def shutdown(self) -> None:
        return None


def wait_until_ready(url_host: str, port: int, timeout: float = 8.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((url_host, port), timeout=0.4):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def find_edge_executable() -> Path | None:
    candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Edge/Application/msedge.exe",
    ]
    return next((path for path in candidates if path.is_file()), None)


def detect_qt_engine() -> str | None:
    try:
        import PySide6  # noqa: F401
        import PySide6.QtWebEngineWidgets  # noqa: F401
        return "pyside6"
    except Exception:
        pass
    try:
        import webview  # noqa: F401
        return "pywebview"
    except Exception:
        return None


def detect_desktop_engine() -> str | None:
    # Edge app mode has Chromium's own GPU-process recovery. It avoids the
    # recurring QtWebEngine/D3D11 device-loss loop seen on this machine while
    # still opening as a standalone desktop window without an address bar.
    if find_edge_executable():
        return "edge-app"
    return detect_qt_engine()


def configure_qt_engine(render_mode: str = "hybrid") -> None:
    if render_mode == "software":
        flags = (
            "--enable-webgl --ignore-gpu-blocklist --use-gl=angle "
            "--use-angle=swiftshader-webgl --enable-unsafe-swiftshader "
            "--disable-gpu-rasterization --disable-oop-rasterization "
            "--disable-zero-copy --disable-gpu-vsync --disable-dev-shm-usage "
            "--max-active-webgl-contexts=4 "
            "--disable-features=CanvasOopRasterization,UseSkiaRenderer"
        )
        # Keep Chromium's UI compositor away from the unstable D3D/Skia path,
        # while ANGLE exposes WebGL2 through SwiftShader for the detector canvas.
        os.environ["QT_OPENGL"] = "software"
    elif render_mode == "hardware":
        flags = (
            "--enable-webgl --ignore-gpu-blocklist --use-angle=d3d11 --enable-gpu-rasterization "
            "--disable-dev-shm-usage --max-active-webgl-contexts=4 "
            "--disable-features=CanvasOopRasterization"
        )
        os.environ.pop("QT_OPENGL", None)
    else:
        # Default profile: use the real GPU. The detector renderer now merges
        # repeated/static meshes, so this path no longer floods D3D with
        # thousands of draw calls per frame.
        flags = (
            "--enable-webgl --ignore-gpu-blocklist --use-angle=d3d11 "
            "--enable-gpu-rasterization --disable-zero-copy "
            "--disable-dev-shm-usage --max-active-webgl-contexts=4 "
            "--disable-features=CanvasOopRasterization"
        )
        os.environ.pop("QT_OPENGL", None)
    # Do not keep flags inherited from an older launcher process: combinations
    # such as SwiftShader + --disable-gpu make Chromium report WebGL2 as absent.
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = flags
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")


def run_qt_window(
    url: str,
    server: FlaskDesktopServer,
    fullscreen: bool = False,
    render_mode: str = "hybrid",
) -> int:
    configure_qt_engine(render_mode)

    from PySide6.QtCore import QTimer, QUrl, Qt
    from PySide6.QtCore import QProcess
    from PySide6.QtGui import QKeySequence, QShortcut
    from PySide6.QtWebEngineCore import QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication, QMainWindow

    class AtlasDesktopWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle(APP_TITLE)
            self.resize(1440, 900)
            self.web = QWebEngineView(self)
            self.recovery_started = False
            settings = self.web.settings()
            for attr in (
                QWebEngineSettings.JavascriptEnabled,
                QWebEngineSettings.LocalStorageEnabled,
                QWebEngineSettings.WebGLEnabled,
            ):
                settings.setAttribute(attr, True)
            # SwiftShader still uses Chromium's GPU process to expose WebGL. Disabling
            # the accelerated canvas here also disables WebGL2 on some Qt builds.
            settings.setAttribute(QWebEngineSettings.Accelerated2dCanvasEnabled, True)
            self.web.setUrl(QUrl(url))
            self.setCentralWidget(self.web)
            try:
                self.web.page().renderProcessTerminated.connect(self.handle_render_process_terminated)
            except Exception:
                pass
            QShortcut(QKeySequence("F5"), self, self.web.reload)
            QShortcut(QKeySequence("Ctrl+R"), self, self.web.reload)
            QShortcut(QKeySequence("F8"), self, self.web.reload)
            QShortcut(QKeySequence("Ctrl+Alt+R"), self, self.web.reload)
            QShortcut(QKeySequence("F11"), self, self.toggle_fullscreen)
            QShortcut(QKeySequence("Esc"), self, self.exit_fullscreen)

        def toggle_fullscreen(self) -> None:
            if self.isFullScreen():
                self.showMaximized()
            else:
                self.showFullScreen()

        def exit_fullscreen(self) -> None:
            if self.isFullScreen():
                self.showMaximized()

        def handle_render_process_terminated(self, status, exit_code: int) -> None:
            write_log(
                "QtWebEngine render process terminated. "
                f"status={status} exit_code={exit_code}"
            )
            if render_mode != "software" and not self.recovery_started:
                self.recovery_started = True
                write_log("Reiniciando automaticamente com renderizacao segura por software.")
                server.shutdown()
                QProcess.startDetached(
                    sys.executable,
                    [
                        str(PROJECT_DIR / "atlas_desktop.py"),
                        "--software-rendering",
                        "--port",
                        str(server.port),
                    ],
                    str(PROJECT_DIR),
                )
                QTimer.singleShot(150, QApplication.instance().quit)
                return
            QTimer.singleShot(800, self.web.reload)

        def closeEvent(self, event) -> None:  # noqa: N802
            server.shutdown()
            event.accept()

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName(APP_TITLE)
    window = AtlasDesktopWindow()
    if fullscreen:
        window.showFullScreen()
    else:
        window.showMaximized()
    return qt_app.exec()


def run_webview_window(url: str, server: FlaskDesktopServer, fullscreen: bool = False) -> int:
    import webview

    window = webview.create_window(
        APP_TITLE,
        url,
        width=1440,
        height=900,
        fullscreen=fullscreen,
        background_color="#050914",
    )
    try:
        webview.start()
        return 0
    finally:
        server.shutdown()


def run_edge_app_window(url: str, server: FlaskDesktopServer, fullscreen: bool = False) -> int:
    edge = find_edge_executable()
    if not edge:
        raise RuntimeError("Microsoft Edge nao foi encontrado para abrir o aplicativo.")

    profile_root = Path(os.environ.get("LOCALAPPDATA", PROJECT_DIR)) / "AtlasCollisionApp" / "EdgeProfile"
    profile_root.mkdir(parents=True, exist_ok=True)
    args = [
        str(edge),
        f"--app={url}",
        f"--user-data-dir={profile_root}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-sync",
        "--disable-extensions",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--start-maximized",
    ]
    if fullscreen:
        args.extend(["--kiosk", "--edge-kiosk-type=fullscreen"])

    process = subprocess.Popen(args, cwd=str(PROJECT_DIR))
    try:
        return int(process.wait() or 0)
    finally:
        server.shutdown()


def run_browser_fallback(url: str, server: FlaskDesktopServer) -> int:
    print("Nenhum runtime desktop foi encontrado.")
    print("Para janela nativa, instale uma das opcoes:")
    print("  pip install PySide6")
    print("  ou")
    print("  pip install pywebview")
    print("")
    print("Abrindo fallback no navegador externo para nao bloquear o uso.")
    print(f"URL: {url}")
    webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()
        return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launcher desktop nativo para o Simulador de Colisoes P-P.",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Porta inicial do servidor local.")
    parser.add_argument("--fullscreen", action="store_true", help="Abrir em tela cheia.")
    parser.add_argument("--browser", action="store_true", help="Forcar abertura no navegador externo.")
    parser.add_argument("--qt", action="store_true", help="Forcar a janela Qt legada em vez do Edge app mode.")
    parser.add_argument("--check", action="store_true", help="Validar dependencias e sair sem abrir janela.")
    parser.add_argument(
        "--software-rendering",
        action="store_true",
        help="Usar renderizacao totalmente por software como modo de recuperacao.",
    )
    parser.add_argument(
        "--hardware-rendering",
        action="store_true",
        help="Forcar GPU/D3D. Use apenas se o driver estiver estavel.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.software_rendering:
        render_mode = "software"
    elif args.hardware_rendering:
        render_mode = "hardware"
    else:
        render_mode = "hybrid"
    if not args.browser and (args.qt or args.software_rendering or args.hardware_rendering):
        configure_qt_engine(render_mode)
    engine = detect_qt_engine() if (args.qt or args.software_rendering or args.hardware_rendering) else detect_desktop_engine()
    if args.check:
        print(f"Projeto: {PROJECT_DIR}")
        print(f"Engine desktop: {engine or 'indisponivel'}")
        print(f"Flask local: ok")
        return 0

    port = int(args.port)
    reuse_existing = not port_is_free(HOST, port)
    if reuse_existing and not is_atlas_server(HOST, port):
        raise RuntimeError(
            f"A porta {port} está ocupada por outro programa. "
            "Feche esse programa ou escolha outra porta com --port."
        )
    url = f"http://{HOST}:{port}/"
    if reuse_existing:
        server = ExistingAtlasServer(port)
    else:
        server = FlaskDesktopServer(HOST, port)
        server.start()
        if not wait_until_ready(HOST, port):
            server.shutdown()
            raise RuntimeError("O servidor local nao respondeu a tempo.")

    banner = (
        "==========================================================\n"
        f"{APP_TITLE} iniciado como aplicativo desktop.\n"
        f"Servidor: {'instância já aberta reutilizada' if reuse_existing else 'nova instância interna'}\n"
        f"Servidor interno: {url}\n"
        "Feche a janela para encerrar.\n"
        "=========================================================="
    )
    print(banner)
    write_log(banner)

    if args.browser:
        return run_browser_fallback(url, server)
    if engine == "edge-app":
        return run_edge_app_window(url, server, fullscreen=args.fullscreen)
    if engine == "pyside6":
        return run_qt_window(
            url,
            server,
            fullscreen=args.fullscreen,
            render_mode=render_mode,
        )
    if engine == "pywebview":
        return run_webview_window(url, server, fullscreen=args.fullscreen)
    return run_browser_fallback(url, server)


def run_safely() -> int:
    try:
        return main()
    except Exception as exc:
        details = traceback.format_exc()
        write_log(details)
        show_error_dialog(
            APP_TITLE,
            "O aplicativo desktop nao conseguiu iniciar.\n\n"
            f"Erro: {exc}\n\n"
            f"Veja o log em:\n{LOG_FILE}",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(run_safely())
