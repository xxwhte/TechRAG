"""Import the HTML documents listed in an official Sphinx inventory."""

import gzip
import hashlib
import logging
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urljoin
from urllib.robotparser import RobotFileParser
from zipfile import ZIP_DEFLATED, ZipFile

import httpx

from techrag.manuals import BASE, MANUALS

log = logging.getLogger(__name__)
AGENT = "TechRAG/1.7"
SITES = tuple(s for s, m in MANUALS.items() if m.pages)
MIRRORS = {
    "torch": ("pytorch/docs", "2.16"),
    "statsmodels": ("statsmodels/statsmodels.github.io", "stable"),
    "matplotlib": ("matplotlib/matplotlib.github.com", "3.11.2"),
}


def inventory_url(source):
    return urljoin(BASE[source], "../objects.inv" if source == "pyarrow" else "objects.inv")


def inventory(data, source):
    header = data.split(b"\n", 4)
    if len(header) != 5 or header[0].strip() != b"# Sphinx inventory version 2":
        raise ValueError(f"{source}: не удалось прочитать указатель Sphinx")
    inflater = zlib.decompressobj()
    try:
        text = inflater.decompress(header[4], 64 * 1024**2)
    except zlib.error as exc:
        raise ValueError(f"{source}: повреждённый указатель Sphinx") from exc
    if not inflater.eof:
        raise ValueError(f"{source}: неполный или слишком большой указатель")
    pages = set()
    for row in text.decode().splitlines():
        match = re.match(r".+? std:doc -?\d+ (\S+)", row)
        if not match:
            continue
        path = match[1]
        if source == "plotly":
            # The inventory still uses the former graph_objs namespace.
            path = path.replace("plotly.graph_objs.", "plotly.graph_objects.").replace(
                "generated/generated/", "generated/"
            )
            # These methods are anchors on the class page.
            if re.fullmatch(
                r"generated/plotly\.graph_objects\.Figure\.(add_traces|show|update_layout|update_traces)\.html",
                path,
            ):
                path = "generated/plotly.graph_objects.Figure.html"
        if source == "skimage" and path == "release_notes/release_0.26.0.html":
            path = "release_notes/release_0.26.html"
        if source == "pyarrow":
            if not path.startswith("python/"):
                continue
            path = path[7:]
        if (
            not re.fullmatch(r"[\w./%+-]+\.html", path)
            or path.startswith("/")
            or re.search(r"%(?!2[089Bb])|\.\.", path)
        ):
            raise ValueError(f"{source}: недопустимый адрес {path}")
        pages.add(path)
    if not pages or len(pages) > 15000:
        raise ValueError(f"{source}: неожиданный размер указателя {len(pages)}")
    return sorted(pages), header[2].decode().removeprefix("# Version:").strip()


def read_url(client, url, *, limit=32 * 1024**2):
    with client.stream("GET", url) as response:
        response.raise_for_status()
        if response.url.scheme != "https" or (
            response.url.host != httpx.URL(url).host and not url.endswith("/robots.txt")
        ):
            raise ValueError(f"Недопустимый адрес {response.url}")
        if url.endswith("/robots.txt") and "text/html" in response.headers.get("content-type", ""):
            return b""
        data = bytearray()
        for block in response.iter_bytes(65536):
            data.extend(block)
            if len(data) > limit:
                raise ValueError(f"Слишком большой файл {url}")
        return bytes(data)


def crawl(source, client, pages, cache, *, refresh=False):
    base = BASE[source]
    rules = RobotFileParser()
    try:
        robots = read_url(client, urljoin(base, "/robots.txt"), limit=1024**2)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 404:
            raise
        robots = b""
    rules.parse(robots.decode(errors="replace").splitlines())
    delay = max(0.20, rules.crawl_delay(AGENT) or 0)
    lock = threading.Lock()
    next_request = 0

    def fetch(page, *, retry=False):
        nonlocal next_request
        url = base + page
        path = cache / (hashlib.sha256(url.encode()).hexdigest() + ".gz")
        if not refresh and not retry and path.is_file():
            return page, path
        if not rules.can_fetch(AGENT, url):
            raise ValueError(f"Обход запрещён сайтом: {url}")
        for attempt in range(3):
            with lock:
                time.sleep(max(0, next_request - time.monotonic()))
                next_request = time.monotonic() + delay
            try:
                data = read_url(client, url)
                if b"<html" not in data[:8192].lower() and b"<!doctype html" not in data[:8192].lower():
                    raise ValueError(f"Нет HTML на странице {url}")
                temp = path.with_suffix(".partial")
                temp.write_bytes(gzip.compress(data, compresslevel=2))
                temp.replace(path)
                return page, path
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (404, 410):
                    log.warning("Страница из указателя недоступна: %s", url)
                    return page, None
                if exc.response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise
                retry = exc.response.headers.get("Retry-After", "")
                with lock:
                    next_request = max(
                        next_request,
                        time.monotonic() + (int(retry) if retry.isdecimal() else 5 * (attempt + 1)),
                    )
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (page, path) in enumerate(pool.map(fetch, pages), 1):
            if i % 250 == 0:
                log.info("%s: %d / %d", source, i, len(pages))
            if path is None:
                continue
            try:
                html = gzip.decompress(path.read_bytes())
                if not html:
                    raise gzip.BadGzipFile("empty cached file")
            except (gzip.BadGzipFile, EOFError, zlib.error):
                log.warning("Повреждён кеш страницы %s. Загружаем заново.", page)
                _, path = fetch(page, retry=True)
                if path is None:
                    continue
                html = gzip.decompress(path.read_bytes())
            yield page, html


def mirror_pages(source, pages):
    """Fetch just the published HTML tree from a known official repository."""
    project, subdir = MIRRORS[source]
    with tempfile.TemporaryDirectory() as tmp:

        def git(*args):
            subprocess.run(["git", "-C", tmp, *args], check=True, timeout=300)

        git(
            "clone",
            "-q",
            "--filter=blob:none",
            "--no-checkout",
            "--single-branch",
            "--depth=1",
            "--no-tags",
            f"https://github.com/{project}.git",
            ".",
        )
        git("sparse-checkout", "set", "--no-cone", "/*.html", "/**/*.html")
        git("read-tree", "-mu", f"HEAD:{subdir}")
        for page in pages:
            path = Path(tmp) / unquote(page)
            if not path.resolve().is_relative_to(Path(tmp).resolve()) or not path.is_file():
                raise ValueError(f"{source}: страница отсутствует в репозитории {page}")
            yield page, path.read_bytes()


def pack(source, folder, *, refresh=False):
    target = folder / f"{source}-sphinx.zip"
    if target.is_file() and not refresh:
        return target
    with httpx.Client(timeout=40, follow_redirects=True, headers={"User-Agent": AGENT}) as client:
        data = read_url(client, inventory_url(source))
        pages, version = inventory(data, source)
        log.info("%s %s: %d страниц", source, version, len(pages))
        cache = folder / "pages" / source / hashlib.sha256(data).hexdigest()[:16]
        cache.mkdir(parents=True, exist_ok=True)

        def documents():
            remaining = set(pages)
            if source in MIRRORS and shutil.which("git"):
                try:
                    for page, html in mirror_pages(source, pages):
                        remaining.remove(page)
                        yield page, html
                except (subprocess.SubprocessError, OSError, ValueError) as exc:
                    log.warning(
                        "%s: пакетная загрузка недоступна (%s). Читаем страницы с сайта.", source, exc
                    )
            if remaining:
                yield from crawl(source, client, sorted(remaining), cache, refresh=refresh)

        with tempfile.NamedTemporaryFile(dir=folder, suffix=".partial", delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            with ZipFile(staged, "w", ZIP_DEFLATED, compresslevel=3) as archive:
                archive.writestr("objects.inv", data)
                for page, html in documents():
                    archive.writestr(page, html)
                if len(archive.namelist()) - 1 != len(pages):
                    raise ValueError(
                        f"{source}: загружено {len(archive.namelist()) - 1} из {len(pages)} страниц. Повторите запуск позже."
                    )
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
    return target


def full_archives(folder, refresh):
    folder.mkdir(parents=True, exist_ok=True)

    def run(source):
        return pack(source, folder, refresh=refresh)

    ordered = sorted(SITES, key=lambda s: s not in MIRRORS and s not in {"networkx", "polars", "pyarrow"})
    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(zip(ordered, pool.map(run, ordered), strict=True))
