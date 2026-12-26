"""Cache selected Sphinx pages as a ZIP with the same layout as the official distributions."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZIP_DEFLATED, ZipFile

import httpx

from techrag.manuals import MANUALS


def cache_name(source):
    manual = MANUALS[source]
    if manual.pages:
        key = hashlib.sha256((manual.base + " ".join(manual.pages.split())).encode()).hexdigest()[:16]
        return f"{source}-{key}.zip"
    if manual.archive:
        return f"{source}-{manual.base.rstrip('/').split('/')[-1].removeprefix('scipy-')}.zip"
    return f"{source}-full.zip"


def fetch_pages(client, source, dest):
    manual = MANUALS[source]
    with ZipFile(dest, "x", ZIP_DEFLATED) as archive:
        for page in manual.pages.split():
            relative = page + ".html"
            url = manual.base + relative
            with client.stream("GET", url) as response:
                response.raise_for_status()
                if response.url.scheme != "https" or response.url.host != httpx.URL(url).host:
                    raise ValueError(f"Неизвестный адрес страницы {response.url}")
                with archive.open(relative, "w") as out:
                    size = 0
                    for block in response.iter_bytes(65536):
                        size += len(block)
                        if size > 16 * 1024**2:
                            raise ValueError(f"Слишком большая страница {url}")
                        out.write(block)
            time.sleep(0.25)


def fetch_selected(client, sources, staging):
    def run(source):
        try:
            path = staging / cache_name(source)
            fetch_pages(client, source, path)
            return source, path
        except (ValueError, httpx.HTTPError) as exc:
            return source, str(exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        yield from pool.map(run, sources)
