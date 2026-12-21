"""Воспроизводимая выборка из архива Хабра на Hugging Face."""

import hashlib
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pyarrow.parquet as pq
from bs4 import BeautifulSoup

from techrag.ingest.rss import clean_body
from techrag.storage import DB, fingerprint, insert_unique, prepare

REV = "e90ec64d309db79e4f4eecf419343940a815e451"
BASE = f"https://huggingface.co/datasets/vypivshiy/habr/resolve/{REV}/data"
FILE = "train-00029-of-00031.parquet"
SHA256 = "d093680b07e02f854e94c752e80b3fcef15a8014aac454128467f08da6df70b4"


def download(folder: Path):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / FILE
    if not path.exists():
        temp = path.with_suffix(".part")
        with httpx.stream("GET", f"{BASE}/{FILE}", follow_redirects=True, timeout=90) as r:
            r.raise_for_status()
            with temp.open("wb") as out:
                for block in r.iter_bytes(1024 * 1024):
                    out.write(block)
    else:
        temp = path
    with temp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Контрольная сумма не совпала. Проверь файл {temp}")
    if temp != path:
        temp.replace(path)
    return path


HUBS = {
    "machine_learning",
    "artificial_intelligence",
    "data_mining",
    "bigdata",
    "search_technologies",
    "data_engineering",
    "statistics",
    "data_visualization",
}


def sample(path, limit=250):
    columns = ["id", "title", "language", "type", "hubs", "time_published", "text_html"]
    items = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
        for row in batch.to_pylist():
            if row["language"] != "ru" or row["type"] != "article":
                continue
            if not HUBS.intersection(row["hubs"] or []) or not row["text_html"]:
                continue
            items.append(row)
    items.sort(key=lambda r: (r["time_published"], r["id"]), reverse=True)
    seen = set()
    articles = []
    for row in items:
        title = " ".join((row["title"] or "").split())
        try:
            text = clean_body(BeautifulSoup(row["text_html"], "html.parser"))
        except ValueError:
            continue
        if not title or not 300 <= len(text.split()) <= 12000:
            continue
        digest = fingerprint(text)
        if digest in seen:
            continue
        seen.add(digest)
        articles.append(
            {
                "url": f"https://habr.com/ru/articles/{row['id']}/",
                "date": datetime.fromtimestamp(row["time_published"], UTC).date().isoformat(),
                "title": title,
                "text": text,
            }
        )
        if len(articles) == limit:
            return articles
    raise ValueError(f"Подходящих статей только {len(articles)} из {limit}")


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    articles = sample(download(DB.parent))
    with closing(sqlite3.connect(DB)) as db:
        prepare(db)
        print("Добавлено", insert_unique(db, articles))
        print("Всего", db.execute("SELECT COUNT(*) FROM articles").fetchone()[0])
