"""Build the extended library without rewriting existing article text."""

import argparse
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from html.parser import HTMLParser
from zipfile import ZipFile

import pyarrow.parquet as pq
import yaml

from techrag.ingest.archives import REPOS, SHARDS, repo, shard
from techrag.search.chunking import TOKENIZER
from techrag.storage import DB, add_metadata, build_index, fingerprint, prepare

TOPICS = {
    "Машинное обучение": "machine_learning data_mining",
    "Искусственный интеллект": "artificial_intelligence neuronet",
    "Поиск": "search_technologies",
    "Анализ данных": "data_visualization statistics opendata",
    "Большие данные": "bigdata data_engineering dwh data_warehouse",
    "Компьютерное зрение": "image_processing",
    "Алгоритмы": "algorithms maths",
    "Python": "python",
    "Базы данных": "sql nosql db_admins postgresql mysql sqlite mssql mongodb",
    "Распределённые системы": "distributed_systems cloud_services cloud_computing",
    "DevOps": "devops kubernetes docker virtualization",
    "Тестирование": "it_testing web_testing",
    "Архитектура": "analysis_design refactoring api",
    "Инфраструктура": "linux sys_admin it-infrastructure network_technologies nix",
    "Разработка ПО": "programming open_source java cpp csharp go system_programming",
    "Веб-разработка": "webdev javascript css html5 web_design php nodejs",
    "Мобильная разработка": "mobile_dev android_dev ios_dev",
    "Интерфейсы": "ui usability",
}
COMPANIES = {
    "yandex": "Яндекс",
    "avito": "Авито",
    "vk": "VK",
    "ozontech": "Ozon Tech",
    "microsoft": "Microsoft",
    "selectel": "Selectel",
    "ruvds": "RUVDS",
    "otus": "OTUS",
}
TARGET = 10000
STAGE = DB.with_name("library-stage.sqlite")


class ArticleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.skip = True

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"}:
            self.skip = False

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def habr(rows_path, existing):
    columns = ["id", "title", "language", "type", "hubs", "tags", "author", "time_published", "text_html"]
    for batch in pq.ParquetFile(rows_path).iter_batches(batch_size=256, columns=columns):
        for row in batch.to_pylist():
            if row["language"] != "ru" or row["type"] != "article":
                continue
            hubs = set(row["hubs"] or [])
            topic = next((k for k, v in TOPICS.items() if hubs.intersection(v.split())), None)
            url = f"https://habr.com/ru/articles/{row['id']}/"
            if not topic or not row["text_html"]:
                continue
            title = " ".join((row["title"] or "").split())
            if not title:
                continue
            if url in existing:
                text = existing[url]
            else:
                parser = ArticleText()
                parser.feed(row["text_html"])
                parser.close()
                text = " ".join(" ".join(parser.parts).split())
                if not 240 <= len(text.split()) <= 1450:
                    continue
            company = next((COMPANIES[h] for h in COMPANIES if h in hubs), None)
            yield dict(
                url=url,
                title=title,
                text=text,
                author=row["author"],
                source="habr",
                company=company,
                category=topic,
                tags=sorted(hubs.union(row["tags"] or [])),
                date=datetime.fromtimestamp(row["time_published"], UTC).date().isoformat(),
            )


def markdown(key):
    project, commit = REPOS[key]
    with ZipFile(repo(key)) as archive:
        for name in sorted(archive.namelist()):
            rel = name.split("/", 1)[-1]
            parent = rel.split("/")[0]
            if key == "doka":
                if parent not in {"css", "html", "js", "a11y", "tools", "recipes"} or not rel.endswith(
                    "/index.md"
                ):
                    continue
            elif not rel.endswith("/article.md") or parent == "99-archive":
                continue
            content = archive.read(name).decode("utf-8-sig").replace("\r\n", "\n")
            if key == "doka":
                if not content.startswith("---\n"):
                    continue
                head, _, body = content[4:].partition("\n---")
                meta = yaml.safe_load(head)
                title = meta.get("title", "")
                author = ", ".join(meta.get("authors") or []) or None
                url = "https://doka.guide/" + rel[:-8]
                category = "Интерфейсы" if parent == "a11y" else "Веб-разработка"
            else:
                title, _, body = content.strip().partition("\n")
                title = title.lstrip("# ")
                url = "https://learn.javascript.ru/" + re.sub(r"^\d+-", "", rel.split("/")[-2])
                author, category = None, "Веб-разработка"
            body = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", body)
            body = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", body)
            body = re.sub(r"(?m)^\s*(?:\x60{3,}.*|#+\s+)", " ", body)
            text = " ".join(body.replace("\x60", "").split())
            if title and 100 <= len(text.split()) <= 3500:
                yield dict(
                    url=url,
                    title=str(title).strip(),
                    text=text,
                    date=None,
                    author=author,
                    category=category,
                    source=key,
                    tags=[key, parent],
                    origin=f"https://github.com/{project}/blob/{commit}/{rel}",
                )


def build(db, paths, target=TARGET):
    prepare(db)
    existing = dict(db.execute("SELECT url,text FROM articles"))
    docs = {}
    seen = {fingerprint(text) for text in existing.values()}

    def add(item):
        url = item["url"]
        if url in docs:
            return
        digest = fingerprint(item["text"])
        if url not in existing:
            if digest in seen or len(existing) >= target:
                return
            existing[url] = item["text"]
            seen.add(digest)
        docs[url] = item

    for key in REPOS:
        for item in markdown(key):
            add(item)
    print("After documentation", len(existing), flush=True)
    for path in paths:
        for item in habr(path, existing):
            add(item)
        print(path.name, len(existing), flush=True)
        if len(existing) >= target:
            break
    if len(existing) < target:
        raise ValueError(f"Only {len(existing)} articles")
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS metadata (
            url TEXT PRIMARY KEY REFERENCES articles(url), author TEXT, company TEXT,
            source TEXT NOT NULL, category TEXT NOT NULL, tags TEXT NOT NULL,
            language TEXT NOT NULL, word_count INTEGER NOT NULL, text_hash TEXT UNIQUE,
            parsed_at TEXT NOT NULL, origin TEXT NOT NULL)""")
        db.executemany(
            "INSERT OR IGNORE INTO articles(url,title,date,text) VALUES (?,?,?,?)",
            ((r["url"], r["title"], r["date"] or "", r["text"]) for r in docs.values()),
        )
        for url, text in existing.items():
            add_metadata(db, url, text, docs.get(url, {}), fingerprint(text))
        db.execute("""CREATE VIEW IF NOT EXISTS documents AS
          SELECT a.rowid AS document_id, a.title, a.url, a.text, nullif(a.date,'') AS publication_date,
                 m.author,m.company,m.source,m.category,m.tags,m.language,m.word_count,m.text_hash,
                 m.parsed_at,m.origin FROM articles a JOIN metadata m ON a.url=m.url""")


def stage():
    if not TOKENIZER.exists():
        raise RuntimeError("Сначала выполни python -m techrag models")
    if not DB.exists():
        raise RuntimeError("Сначала выполни python -m techrag seed")
    with closing(sqlite3.connect(STAGE)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='articles'").fetchone():
            raise RuntimeError(f"Уже есть промежуточная база {STAGE}. Используй --resume.")
        with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as old:
            old.backup(db)
        build(db, (shard(n) for n in SHARDS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--fts-only", action="store_true")
    args = parser.parse_args()
    if not args.resume:
        stage()
    with closing(sqlite3.connect(STAGE.as_uri() + "?mode=rw", uri=True)) as db:
        ready = db.execute("SELECT 1 FROM sqlite_master WHERE name='documents'").fetchone()
        if not ready or db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] < TARGET:
            build(db, (shard(n) for n in SHARDS))
        print("Building FTS5", flush=True)
        build_index(db, persist=True, workers=4)
        print("Fragments", db.execute("SELECT COUNT(*) FROM fragments").fetchone()[0])
        if not args.fts_only:
            from techrag.search.retrieval import index_vectors

            index_vectors(db, cache=STAGE.with_suffix(".npz"), gpu=args.gpu)
    if args.fts_only:
        print("Для построения векторов выполни python -m techrag build --resume")
    else:
        print(
            "Проверь результат через python -m techrag audit --db data/library-stage.sqlite, затем выполни python -m techrag activate"
        )
