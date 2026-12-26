"""Article storage, deduplication and the shared FTS5 passage index."""

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from techrag.search.chunking import TOKENIZER, VERSION, passages
from techrag.search.chunking import word_chunks as chunks

__all__ = [
    "DB",
    "add_metadata",
    "build_index",
    "chunks",
    "fingerprint",
    "index_key",
    "insert_unique",
    "prepare",
    "prepare_catalog",
    "search",
]

DB = Path(__file__).resolve().parents[1] / "data" / "articles.sqlite"


def prepare(db):
    db.execute("""CREATE TABLE IF NOT EXISTS articles (
        url TEXT PRIMARY KEY, title TEXT NOT NULL, date TEXT NOT NULL, text TEXT NOT NULL
    )""")


def prepare_catalog(db):
    prepare(db)
    db.execute("""CREATE TABLE IF NOT EXISTS metadata (
        url TEXT PRIMARY KEY REFERENCES articles(url), author TEXT, company TEXT,
        source TEXT NOT NULL, category TEXT NOT NULL, tags TEXT NOT NULL,
        language TEXT NOT NULL, word_count INTEGER NOT NULL, text_hash TEXT UNIQUE,
        parsed_at TEXT NOT NULL, origin TEXT NOT NULL)""")
    db.execute("""CREATE VIEW IF NOT EXISTS documents AS
      SELECT a.rowid AS document_id, a.title, a.url, a.text, nullif(a.date,'') AS publication_date,
             m.author,m.company,m.source,m.category,m.tags,m.language,m.word_count,m.text_hash,
             m.parsed_at,m.origin FROM articles a JOIN metadata m ON a.url=m.url""")


def fingerprint(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def add_metadata(db, url, text, article, digest):
    avito = "/companies/avito/" in url
    db.execute(
        """INSERT INTO metadata
        (url,author,company,source,category,tags,language,word_count,text_hash,parsed_at,origin)
        VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(url) DO NOTHING""",
        (
            url,
            article.get("author"),
            "Авито" if avito else article.get("company"),
            article.get("source", "habr"),
            article.get("category", "Разработка ПО"),
            json.dumps(article.get("tags", ["avito"] if avito else []), ensure_ascii=False),
            article.get("language", "ru"),
            len(text.split()),
            digest,
            datetime.now(UTC).isoformat(),
            article.get("origin", url),
        ),
    )


def insert_unique(db, articles):
    existing = db.execute("SELECT url,text FROM articles")
    urls, hashes = set(), set()
    for url, text in existing:
        urls.add(url)
        hashes.add(fingerprint(text))
    added = 0
    has_metadata = db.execute("SELECT 1 FROM sqlite_master WHERE name='metadata'").fetchone()
    with db:
        for article in articles:
            digest = fingerprint(article["text"])
            if article["url"] in urls or digest in hashes:
                continue
            db.execute(
                """INSERT INTO articles(url,title,date,text)
                          VALUES (:url,:title,:date,:text)""",
                article,
            )
            if has_metadata:
                add_metadata(db, article["url"], article["text"], article, digest)
            hashes.add(digest)
            urls.add(article["url"])
            added += 1
    return added


def index_key(db):
    kind = VERSION if TOKENIZER.is_file() else "words-v1"
    digest = hashlib.sha256(kind.encode())
    for row in db.execute("SELECT url,title,text FROM articles ORDER BY url"):
        for value in row:
            digest.update(value.encode("utf-8"))
            digest.update(b"\0")
    return digest.hexdigest()


def split_article(row):
    url, title, text = row
    return [(url, i, title, part) for i, part in enumerate(passages(text, title), 1)]


def build_index(db, *, persist=False, workers=1):
    """Reuse a valid on-disk FTS5 index, or build a temporary one in read-only mode."""
    key = index_key(db)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='fts_build'").fetchone():
        if db.execute("SELECT 1 FROM fts_build WHERE signature=?", (key,)).fetchone():
            db.execute("DROP TABLE IF EXISTS temp.fragments")
            return
    schema = "main" if persist else "temp"
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import nullcontext

    with db, ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        if not db.in_transaction:
            db.execute("BEGIN")
        db.execute("DROP TABLE IF EXISTS temp.fragments")
        if persist:
            db.execute("DROP TABLE IF EXISTS main.fragments")
        db.execute(f"""CREATE VIRTUAL TABLE {schema}.fragments USING fts5(
            url UNINDEXED, part UNINDEXED, title, body
        )""")
        rows = db.execute("SELECT url,title,text FROM articles ORDER BY url")
        while batch := rows.fetchmany(256):
            pieces = pool.map(split_article, batch, chunksize=8) if pool else map(split_article, batch)
            db.executemany(
                "INSERT INTO fragments VALUES (?, ?, ?, ?)",
                (part for article in pieces for part in article),
            )
        if persist:
            db.execute("CREATE TABLE IF NOT EXISTS fts_build(signature TEXT)")
            db.execute("DELETE FROM fts_build")
            db.execute("INSERT INTO fts_build VALUES (?)", (key,))


def search(db, query, k=5, *, include_body=False, allowed=None):
    terms = dict.fromkeys(re.findall(r"[^\W_]+", query.lower()))
    if not terms or k < 1:
        return []
    match = " OR ".join(f'"{term}"' for term in terms)
    column = ", body" if include_body else ""
    restriction = ""
    params = [match]
    if allowed is not None:
        if not allowed:
            return []
        restriction = "AND url IN (SELECT value FROM json_each(?))"
        params.append(json.dumps(sorted(allowed)))
    cursor = db.execute(
        f"""
        SELECT title, url, part, -bm25(fragments) AS score,
               snippet(fragments, 3, '[', ']', '…', 32) AS excerpt
               {column}
        FROM fragments WHERE fragments MATCH ? {restriction}
        ORDER BY score DESC, url, part LIMIT ?
    """,
        (*params, k),
    )
    names = [col[0] for col in cursor.description]
    return [dict(zip(names, row)) for row in cursor]
