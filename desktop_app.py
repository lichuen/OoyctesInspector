from __future__ import annotations

import logging
import multiprocessing
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path


def _resolve_log_dir() -> Path:
    env_dir = os.environ.get("OOCYTELAB_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "data"
    return Path(__file__).resolve().parent / "data"


def _bootstrap_stdio_and_logging() -> Path:
    """In PyInstaller windowed mode (console=False), sys.stdout and sys.stderr are None.
    Redirect them to a single shared log file handle BEFORE importing uvicorn/torch/cellpose
    so isatty() & print() never crash and duplicate file handles are avoided.
    """
    data_root = _resolve_log_dir()
    data_root.mkdir(parents=True, exist_ok=True)
    log_path = data_root / "oocytelab_desktop.log"

    handlers: list[logging.Handler] = []
    if sys.stdout is None or sys.stderr is None:
        log_fh = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_fh  # type: ignore[assignment]
        if sys.stderr is None:
            sys.stderr = log_fh  # type: ignore[assignment]
        handlers.append(logging.StreamHandler(log_fh))
    else:
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
        if not getattr(sys, "frozen", False):
            handlers.append(logging.StreamHandler(sys.stdout))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
        force=True,
    )
    return log_path


def _bind_free_socket(preferred: int = 8000) -> tuple[socket.socket, int]:
    """Bind and keep a localhost TCP socket open to prevent port-binding TOCTOU races."""
    for port in (preferred, 8765, 0):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            sock.listen(128)
            bound_port = int(sock.getsockname()[1])
            return sock, bound_port
        except OSError:
            sock.close()
            continue
    raise RuntimeError("Could not bind a free localhost port")


def _wait_for_server(url: str, server_thread: threading.Thread, timeout: float = 45.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not server_thread.is_alive():
            logging.error("Backend server thread exited unexpectedly during startup")
            return False
        try:
            with opener.open(f"{url}/api/status", timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def main() -> int:
    multiprocessing.freeze_support()
    _bootstrap_stdio_and_logging()
    smoke_test = "--smoke-test" in sys.argv
    sock: socket.socket | None = None

    try:
        import uvicorn
        from backend.main import app, shutdown_worker
        from backend.paths import get_user_data_root, is_frozen

        preferred_port = int(os.environ.get("OOCYTELAB_PORT", os.environ.get("PORT", "8000")))
        sock, port = _bind_free_socket(preferred=preferred_port)
        base_url = f"http://127.0.0.1:{port}"
        logging.info(
            "Starting OocyteLab desktop backend on %s (frozen=%s, data=%s)",
            base_url,
            is_frozen(),
            get_user_data_root(),
        )

        # log_config=None avoids uvicorn calling sys.stderr.isatty() in windowed mode
        config = uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=port,
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(config)

        server_thread = threading.Thread(
            target=lambda: server.run(sockets=[sock]),
            daemon=True,
        )
        server_thread.start()

        if not _wait_for_server(base_url, server_thread, timeout=45.0):
            logging.error("Backend server did not become ready within 45s")
            server.should_exit = True
            return 1

        logging.info("Backend ready at %s", base_url)

        def _graceful_shutdown() -> None:
            logging.info("Shutting down worker queue and backend server...")
            try:
                shutdown_worker(timeout_sec=3.0)
            except Exception:
                logging.exception("Worker shutdown error")
            server.should_exit = True
            server_thread.join(timeout=4.0)
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
            logging.shutdown()

        if smoke_test:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{base_url}/", timeout=5.0) as r:
                html = r.read().decode("utf-8", errors="ignore")
                assert r.status == 200 and "OocyteLab" in html, "Frontend HTML check failed"
            with opener.open(f"{base_url}/api/status", timeout=5.0) as r:
                assert r.status == 200
            import torch
            import torchvision
            boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], dtype=torch.float32)
            scores = torch.tensor([0.9, 0.8], dtype=torch.float32)
            keep = torchvision.ops.nms(boxes, scores, 0.5)
            assert keep.numel() >= 1, "torchvision::nms check failed"
            logging.info("SMOKE_TEST_OK url=%s data_dir=%s", base_url, get_user_data_root())
            print(f"SMOKE_TEST_OK url={base_url} data_dir={get_user_data_root()}", flush=True)
            _graceful_shutdown()
            return 0

        import webview

        # Allow native file downloads (CSV, Excel, Annotated Overlay PNG) in Edge WebView2
        webview.settings["ALLOW_DOWNLOADS"] = True

        webview.create_window(
            title="OocyteLab — H&E Egg Segmentation & Morphometry",
            url=base_url,
            width=1440,
            height=900,
            min_size=(1100, 700),
            resizable=True,
        )

        try:
            webview.start(gui="edgechromium")
        except Exception:
            logging.exception("edgechromium failed, falling back to default webview backend")
            webview.start()
        finally:
            _graceful_shutdown()
            if server_thread.is_alive():
                os._exit(0)
        return 0
    except Exception:
        logging.error("Fatal error in OocyteLab desktop app:\n%s", traceback.format_exc())
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        if smoke_test:
            os._exit(1)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
