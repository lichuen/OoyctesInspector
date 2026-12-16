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


def _bootstrap_stdio_and_logging() -> Path:
    """In PyInstaller windowed mode (console=False), sys.stdout and sys.stderr are None.
    Redirect them to a log file BEFORE importing uvicorn/torch/cellpose so isatty() & print() never crash.
    """
    if getattr(sys, "frozen", False):
        data_root = Path(sys.executable).resolve().parent / "data"
    else:
        data_root = Path(__file__).resolve().parent / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    log_path = data_root / "oocytelab_desktop.log"

    if sys.stdout is None or sys.stderr is None:
        log_fh = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_fh  # type: ignore[assignment]
        if sys.stderr is None:
            sys.stderr = log_fh  # type: ignore[assignment]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            *([] if getattr(sys, "frozen", False) else [logging.StreamHandler(sys.stdout)]),
        ],
        force=True,
    )
    return log_path


def _find_free_port(preferred: int = 8000) -> int:
    for port in (preferred, 8765, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("Could not bind a free localhost port")


def _wait_for_server(url: str, timeout: float = 45.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with opener.open(f"{url}/api/status", timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def main() -> int:
    multiprocessing.freeze_support()
    log_path = _bootstrap_stdio_and_logging()
    smoke_test = "--smoke-test" in sys.argv

    try:
        import uvicorn
        from backend.main import app
        from backend.paths import get_user_data_root, is_frozen

        preferred_port = int(os.environ.get("OOCYTELAB_PORT", os.environ.get("PORT", "8000")))
        port = _find_free_port(preferred=preferred_port)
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

        server_thread = threading.Thread(target=server.run, daemon=True)
        server_thread.start()

        if not _wait_for_server(base_url, timeout=45.0):
            logging.error("Backend server did not start within 45s")
            return 1

        logging.info("Backend ready at %s", base_url)

        if smoke_test:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{base_url}/", timeout=5.0) as r:
                html = r.read().decode("utf-8", errors="ignore")
                assert r.status == 200 and "OocyteLab" in html, "Frontend HTML check failed"
            with opener.open(f"{base_url}/api/status", timeout=5.0) as r:
                assert r.status == 200
            logging.info("SMOKE_TEST_OK url=%s data_dir=%s", base_url, get_user_data_root())
            print(f"SMOKE_TEST_OK url={base_url} data_dir={get_user_data_root()}", flush=True)
            server.should_exit = True
            os._exit(0)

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
            logging.info("Desktop window closed; shutting down backend server")
            server.should_exit = True
            os._exit(0)
        return 0
    except Exception:
        logging.error("Fatal error in OocyteLab desktop app:\n%s", traceback.format_exc())
        if smoke_test:
            os._exit(1)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
