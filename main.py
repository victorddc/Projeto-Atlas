import socket
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HOST = "127.0.0.1"
PORT = 5000


def _port_is_in_use(host=HOST, port=PORT):
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except OSError:
        return False


def _is_existing_atlas_server(host=HOST, port=PORT):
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


if __name__ == '__main__' and _port_is_in_use():
    if _is_existing_atlas_server():
        print(f"O Simulador de Colisões P-P já está ativo em http://{HOST}:{PORT}/")
        raise SystemExit(0)
    print(f"A porta {PORT} está ocupada por outro programa. Feche-o antes de iniciar o simulador.")
    raise SystemExit(1)


from core.app import create_app

app = create_app()

# --- Ponto de entrada ---
if __name__ == '__main__':
    print("==========================================================")
    print("Iniciando servidor Flask...")
    print("Para ver a aplicação, abra este link no seu NAVEGADOR:")
    print(f"   >>> http://{HOST}:{PORT} <<<")
    print("==========================================================")
    app.run(host=HOST, debug=False, port=PORT, threaded=True, use_reloader=False)
