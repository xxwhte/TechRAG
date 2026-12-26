"""Import complete Sphinx HTML distributions without unpacking files on disk."""

import hashlib
import json
import logging
import re
import sqlite3
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from itertools import islice
from pathlib import Path
from urllib.parse import urljoin
from zipfile import BadZipFile, ZipFile

import httpx
from bs4 import BeautifulSoup

from techrag.ingest.full import full_archives, inventory
from techrag.ingest.manuals import cache_name, fetch_selected
from techrag.manuals import BASE, CORE, MANUALS
from techrag.models import ROOT
from techrag.search.chunking import TOKENIZER
from techrag.search.retrieval import index_vectors
from techrag.storage import DB, build_index, insert_unique, prepare_catalog

log = logging.getLogger(__name__)
REFERENCE = DB.parent / "reference" / "manuals.sqlite"
ML_REFERENCE = REFERENCE.with_name("ml.sqlite")
FULL_REFERENCE = REFERENCE.with_name("full.sqlite")
PYTHON = BASE["python"] + "library/"
PANDAS = BASE["pandas"] + "reference/api/"
CATEGORIES = {
    "library": "Стандартная библиотека",
    "user_guide": "Руководство пользователя",
    "tutorial": "Учебник",
    "reference": "Справочник",
    "c-api": "C API",
    "whatsnew": "История изменений",
    "howto": "Практические руководства",
    "getting_started": "Начало работы",
    "development": "Разработка pandas",
    "faq": "Частые вопросы",
    "using": "Запуск Python",
    "extending": "Расширения",
    "distutils": "Сборка пакетов",
    "install": "Установка",
    "installing": "Установка",
    "distributing": "Публикация пакетов",
}


def clean(tag):
    return " ".join(tag.get_text().split())


def parse_page(html, source, name, url):
    """Split API entries and nested sections, assigning text to the nearest anchor."""
    if isinstance(html, bytes):
        html = html.decode("utf-8-sig")
    if "<article " in html:
        html = html[html.index("<article ") :].split("</article>", 1)[0] + "</article>"
    soup = BeautifulSoup(html, "html.parser")
    root = soup.find("article") or soup.find(role="main") or soup
    if root is soup and not root.find(["section", "dl"]):
        raise ValueError(f"В документации не найдено основное содержимое: {url}")
    for item in root.select("script, style, nav, a.headerlink, .viewcode-link, .copybtn, .toctree-wrapper"):
        item.decompose()
    for tag in root.find_all(
        ["p", "dt", "dd", "li", "pre", "th", "td", "br", "div", "h1", "h2", "h3", "h4", "h5", "h6", "span"]
    ):
        if tag.name != "span" or "classifier" in tag.get("class", []):
            tag.insert_before(" ")
            tag.insert_after(" ")
    path = url.removeprefix(BASE[source])
    category = CATEGORIES.get(path.split("/")[0], "Общие сведения")
    if source == "pandas" and path.startswith("reference/api/"):
        category = "API pandas"
    entries = []

    def add(title, body, anchor, kind):
        if not title or not body:
            return
        tags = [source, kind, name]
        if kind == "api":
            tags.extend(title.split("."))
        entries.append(
            dict(
                url=url + ("#" + anchor if anchor else ""),
                title=title,
                date="",
                text=body,
                language="en",
                source=source,
                category=("API" if kind == "api" else "Руководства") if source not in CORE else category,
                tags=list(dict.fromkeys(tags)),
                origin=url,
            )
        )

    for block in reversed(root.select("dl.py, dl.c")):
        signatures = block.find_all("dt", id=True, recursive=False)
        body = block.find("dd", recursive=False)
        if not signatures or not body or not clean(body):
            continue
        description = clean(body)
        for sig in signatures:
            anchor = sig["id"]
            symbol = anchor.removeprefix("c.") if "c" in block["class"] else anchor
            if anchor == "import__":
                symbol = "__import__"
            add(symbol, clean(sig) + "\n" + description, anchor, "api")
        block.decompose()
    for section in reversed(root.find_all("section")):
        header = section.find(re.compile("^h[1-6]$"), recursive=False)
        if not header:
            continue
        title = clean(header)
        header.decompose()
        content = clean(section)
        if content:
            add(title, content, section.get("id"), "guide")
        section.decompose()
    if clean(root) and (root.find("p") or root.find("pre") or root.find("table")):
        title = clean(soup.title).split(" — ")[0] if soup.title else name
        add(title, clean(root), None, "guide")
    if source == "pandas" and category == "API pandas":
        expected = name if name.startswith("pandas.") else "pandas." + name
        if not any(item["title"] == expected for item in entries):
            raise ValueError(f"Не найдено описание {expected}: {url}")
    return entries[::-1]


def fetch(client, source, dest):
    base = BASE[source]
    link = MANUALS[source].archive or base + "pandas.zip"
    if source == "python":
        page = client.get(base + "download.html").raise_for_status()
        anchor = BeautifulSoup(page.content, "html.parser").select_one('a[href$="-docs-html.zip"]')
        if not anchor:
            raise ValueError("Не найдена ссылка на HTML-архив Python")
        link = urljoin(base, anchor["href"])
        if not link.startswith(base + "archives/"):
            raise ValueError("Неизвестный адрес архива Python")
    log.info("Загрузка %s", link)
    with client.stream("GET", link) as r, dest.open("wb") as out:
        r.raise_for_status()
        for block in r.iter_bytes(1024**2):
            out.write(block)
            if out.tell() > 200 * 1024**2:
                raise ValueError("Слишком большой архив документации")


def inputs(archive, source, stats):
    """Count every HTML file, including compatibility redirects and auxiliary pages."""
    for member in sorted(archive.infolist(), key=lambda entry: entry.filename):
        rel = member.filename
        if not rel.endswith(".html"):
            continue
        rel = re.sub(r"^python-[^/]+-docs-html/", "", rel)
        if not re.fullmatch(r"(?:[\w./+-]|%2[089Bb])+", rel) or ".." in rel or rel.startswith("/"):
            raise ValueError(f"Недопустимый путь в архиве: {rel}")
        stats["html"] += 1
        if rel.startswith(("_static/", "genindex", "lite/")) or rel in {
            "search.html",
            "py-modindex.html",
            "contents.html",
        }:
            stats["service"] += 1
            continue
        if member.file_size > 32 * 1024**2:
            raise ValueError(f"Слишком большая страница {rel}")
        data = archive.read(member)
        if re.search(rb'<meta\s+http-equiv=["\']refresh', data[:4096], re.I):
            stats["redirects"] += 1
            continue
        if "version" not in stats:
            found = re.search(
                rb"(?:Python|pandas|scikit-learn|NumPy|SciPy) v?([\d.]+) (?:documentation|Manual)",
                data[:8192],
            )
            if found:
                stats["version"] = found[1].decode()
        yield data, source, Path(rel).stem, BASE[source] + rel


def parse_entry(args):
    return args[-1], parse_page(*args)


def parse_batches(pool, pages):
    # ProcessPoolExecutor.map consumes its input eagerly on Python 3.11.
    while batch := list(islice(pages, 96)):
        yield from pool.map(parse_entry, batch, chunksize=4)


def read_archives(paths, report, workers=1):
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for source, path in paths.items():
            stats = Counter()
            with path.open("rb") as stream:
                stats["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            with ZipFile(path) as archive:
                if sum(member.file_size for member in archive.infolist()) > 1024**3:
                    raise ValueError("Архив после распаковки превышает 1 ГБ")
                if "objects.inv" in archive.namelist() and source not in CORE and MANUALS[source].pages:
                    listed, version = inventory(archive.read("objects.inv"), source)
                    stats["listed"] = len(listed)
                    stats["version"] = version
                    stats["missing"] = sorted(set(listed) - set(archive.namelist()))
                    if stats["missing"]:
                        raise ValueError(f"{source}: неполный кеш. Запустите обновление с --refresh.")
                pages = inputs(archive, source, stats)
                results = parse_batches(pool, pages) if pool else map(parse_entry, pages)
                empty = []
                for url, items in results:
                    if not items:
                        empty.append(url)
                        continue
                    stats["pages"] += 1
                    stats["entries"] += len(items)
                    if stats["pages"] % 250 == 0:
                        log.info("%s: %d страниц", source, stats["pages"])
                    yield from items
                report[source] = dict(stats, navigation=empty)
                log.info("%s: %s. Без текста: %d", source, dict(stats), len(empty))


def rebuild(path, articles, *, report=None, workers=1):
    """Only replace the previous collection when every page has been parsed and indexed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".sqlite", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with closing(sqlite3.connect(staged)) as db:
            prepare_catalog(db)
            count = insert_unique(db, articles)
            if not count:
                raise ValueError("Не удалось получить документацию")
            if report is not None:
                for source in dict.fromkeys((*CORE, *report)):
                    stats = report.get(source, {})
                    manual = MANUALS[source]
                    minimum = len(manual.pages.split()) or manual.minimum
                    if stats.get("pages", 0) < minimum or (not manual.pages and not stats.get("version")):
                        raise ValueError(f"Неполный архив {source}")
                    stats["indexed"], stats["sections"] = db.execute(
                        "SELECT count(DISTINCT origin), count(*) FROM metadata WHERE source=?", (source,)
                    ).fetchone()
                    if not stats["sections"]:
                        raise ValueError(f"Нет разделов {source}")
                with db:
                    db.execute("CREATE TABLE coverage(report TEXT)")
                    db.execute("INSERT INTO coverage VALUES (?)", (json.dumps(report),))
            log.info("Индексация разделов: %d", count)
            build_index(db, persist=True, workers=workers)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def download(folder, refresh, staging, *, ml=False, full=False):
    paths = {}
    selected = []
    with httpx.Client(
        timeout=120, follow_redirects=True, transport=httpx.HTTPTransport(retries=2)
    ) as client:
        for source in MANUALS if ml or full else CORE:
            if full and MANUALS[source].pages:
                continue
            cached = folder / cache_name(source)
            if refresh or not cached.is_file():
                if MANUALS[source].pages:
                    selected.append(source)
                    continue
                dest = staging / cached.name
                fetch(client, source, dest)
                paths[source] = dest
            else:
                paths[source] = cached
        failures = []
        for source, result in fetch_selected(client, selected, staging):
            if isinstance(result, Path):
                paths[source] = result
                log.info("Загружено: %s", source)
            else:
                failures.append(f"{source}: {result}")
        if failures and refresh:
            raise ValueError("Не удалось загрузить страницы. " + " / ".join(failures))
        for error in failures:
            log.warning(
                "Пропускаем недоступный источник. Для повторной загрузки используйте --refresh. %s", error
            )
    if full:
        paths.update(full_archives(folder / "full", refresh))
    return {s: paths[s] for s in MANUALS if s in paths}


def prepare_reference(path=None, *, refresh=False, gpu=False, lexical=False, ml=False, full=False):
    if path is None:
        path = FULL_REFERENCE if full else ML_REFERENCE if ml else REFERENCE
    if refresh or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staging = Path(tmp)
            paths = download(path.parent, refresh, staging, ml=ml, full=full)
            report = {}
            try:
                rebuild(path, read_archives(paths, report, workers=4), report=report, workers=4)
            except BadZipFile as exc:
                raise ValueError("Ошибка чтения архива. Повторите запуск с --refresh.") from exc
            for archive in paths.values():
                if archive.parent == staging:
                    archive.replace(path.parent / archive.name)
    if not lexical and TOKENIZER.is_file() and (ROOT / "e5.onnx").is_file():
        with closing(sqlite3.connect(path)) as db:
            build_index(db, persist=True)
            index_vectors(db, cache=path.with_suffix(".npz"), gpu=gpu)
    return path
