"""Snowball analysis in an auxiliary FTS5 file. Display the original passages."""

import json
import re
import sqlite3
import tempfile
from contextlib import closing
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import Stemmer

from techrag.storage import DB, index_key

INDEX = DB.with_name("russian.sqlite")
STEMMER = Stemmer.Stemmer("russian")
TOKEN = re.compile(r"[^\W_]+")
CYRILLIC = re.compile("[а-я]{3,}")


@lru_cache(maxsize=180_000)
def stem(word):
    return STEMMER.stemWord(word) if CYRILLIC.fullmatch(word) else word


def analyze(text):
    return " ".join(stem(w) for w in TOKEN.findall(text.lower().replace("ё", "е")))


def identity(db):
    return f"snowball-1:{version('pystemmer')}:{index_key(db)}"


def ready(path, key):
    if not path.is_file():
        return False
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as aux:
            return bool(aux.execute("SELECT 1 FROM build WHERE signature=?", (key,)).fetchone())
    except sqlite3.DatabaseError:
        return False


def build_russian(db, path=INDEX):
    """Call after build_index. A failed rebuild cannot replace a working file."""
    key = identity(db)
    if ready(path, key):
        return
    # Inherit the destination directory's access rules on Windows. Files moved
    # out of a private TemporaryDirectory can remain unreadable by the app.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".sqlite", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with closing(sqlite3.connect(staged)) as aux, aux:
            aux.execute("CREATE TABLE build(signature TEXT)")
            aux.execute("""CREATE VIRTUAL TABLE stems USING fts5(
                url UNINDEXED, part UNINDEXED, title, body)""")
            rows = db.execute("SELECT rowid, url, part, title, body FROM fragments ORDER BY rowid")
            aux.executemany(
                "INSERT INTO stems(rowid,url,part,title,body) VALUES(?,?,?,?,?)",
                ((i, u, p, analyze(t), analyze(b)) for i, u, p, t, b in rows),
            )
            aux.execute("INSERT INTO build VALUES(?)", (key,))
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def attach(db, path=INDEX):
    if not ready(path, identity(db)):
        return False
    db.execute("ATTACH DATABASE ? AS russian", (path.resolve().as_uri() + "?mode=ro",))
    return True


def search_russian(db, query, k, *, body=False, allowed=None):
    terms = dict.fromkeys(analyze(query).split())
    if not terms or k < 1 or (allowed is not None and not allowed):
        return []
    params = [" OR ".join(f'"{term}"' for term in terms)]
    restriction = ""
    if allowed is not None:
        restriction = "AND url IN (SELECT value FROM json_each(?))"
        params.append(json.dumps(sorted(allowed)))
    results = db.execute(
        f"""
        WITH candidates AS MATERIALIZED (
            SELECT rowid AS id, -bm25(stems) AS score
            FROM russian.stems WHERE stems MATCH ? {restriction}
            ORDER BY score DESC, url, part LIMIT ?
        )
        SELECT f.title, f.url, f.part, c.score, f.body
        FROM candidates c JOIN fragments f ON f.rowid=c.id
        ORDER BY c.score DESC, f.url, f.part
    """,
        (*params, k),
    )
    hits = []
    for title, url, part, score, text in results:
        hit = dict(
            title=title,
            url=url,
            part=part,
            score=score,
            excerpt=text[:300] + ("…" if len(text) > 300 else ""),
        )
        if body:
            hit["body"] = text
        hits.append(hit)
    return hits


if __name__ == "__main__":
    from techrag.storage import build_index

    with closing(sqlite3.connect(DB.as_uri() + "?mode=rw", uri=True)) as db:
        build_index(db, persist=True)
        build_russian(db)
        print("Russian BM25 ready", INDEX)
