"""Start TechRAG locally and open the browser once the app is ready."""

import argparse
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from contextlib import ExitStack
from pathlib import Path

import httpx
import uvicorn

from techrag.demo import prepare_demo
from techrag.storage import DB
from techrag.web.api import create_app

PORT = 8770
URL = f"http://127.0.0.1:{PORT}"


def occupied(port):
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def running():
    return occupied(PORT)


def ready(url):
    try:
        r = httpx.get(url + "/health", timeout=1, trust_env=False)
        return r.is_success and r.json().get("service") == "TechRAG"
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def open_when_ready(url):
    for _ in range(120):
        if ready(url):
            webbrowser.open(url)
            return
        time.sleep(0.5)


def run(*args):
    subprocess.run([sys.executable, *args], cwd=DB.parent.parent, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--demo", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-llm", action="store_true", help="Не загружать Qwen")
    args = parser.parse_args()
    if running():
        if not ready(URL):
            raise SystemExit("Порт 8770 занят. Проверьте уже запущенное приложение.")
        print("TechRAG уже запущен", URL)
        if not args.no_browser:
            webbrowser.open(URL)
        raise SystemExit(0)
    with ExitStack() as stack:
        if args.demo:
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            app = create_app(prepare_demo(folder), demo=True)
        else:
            if not DB.exists():
                run("-m", "techrag.ingest.corpus")
            run("-m", "techrag.search.index")
            app = create_app(enable_llm=not args.no_llm)
        if not args.no_browser:
            threading.Thread(target=open_when_ready, args=(URL,), daemon=True).start()
        uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False)
