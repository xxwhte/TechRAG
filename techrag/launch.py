"""Start TechRAG locally and open the browser once the app is ready."""

import argparse
import logging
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
REFERENCE_PORT = 8771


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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument("--docs", action="store_true", help=argparse.SUPPRESS)
    if "--docs" in sys.argv:
        parser.add_argument("--refresh", action="store_true", help="Заново загрузить документацию")
        parser.add_argument(
            "--build-only", action="store_true", help="Собрать справочник без запуска сервера"
        )
        speeds = parser.add_mutually_exclusive_group()
        speeds.add_argument("--gpu", action="store_true", help="Построить индекс E5 через DirectML")
        speeds.add_argument("--lexical", action="store_true", help="Поиск по словам без E5 и MiniLM")
    parser.add_argument("--no-llm", action="store_true", help="Не загружать Qwen")
    args = parser.parse_args()
    port = REFERENCE_PORT if args.docs else PORT
    url = f"http://127.0.0.1:{port}"
    if occupied(port):
        if not ready(url) or (args.docs and (args.refresh or args.build_only)):
            raise SystemExit(f"Порт {port} занят. Остановите приложение перед повторным запуском.")
        print("TechRAG уже запущен", url)
        if not args.no_browser:
            webbrowser.open(url)
        raise SystemExit(0)
    with ExitStack() as stack:
        if args.demo:
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            app = create_app(prepare_demo(folder), demo=True)
        elif args.docs:
            from techrag.ingest.reference import log, prepare_reference

            logging.basicConfig(format="%(message)s")
            log.setLevel(logging.INFO)

            try:
                path = prepare_reference(refresh=args.refresh, gpu=args.gpu, lexical=args.lexical)
            except (httpx.HTTPError, ValueError, OSError, RuntimeError) as exc:
                raise SystemExit(f"Ошибка подготовки документации: {exc}") from exc
            if args.build_only:
                log.info("Справочник готов %s", path)
                raise SystemExit(0)
            app = create_app(path, reference=True, lexical=args.lexical, enable_llm=not args.no_llm)
        else:
            if not DB.exists():
                run("-m", "techrag.ingest.corpus")
            run("-m", "techrag.search.index")
            app = create_app(enable_llm=not args.no_llm)
        if not args.no_browser:
            threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
        uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)
