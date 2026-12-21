"""Install the staged index while preserving a recoverable local snapshot."""

import shutil
import sqlite3
from contextlib import closing
from datetime import datetime

import numpy as np

from techrag.ingest.library import STAGE, TARGET
from techrag.launch import running
from techrag.search.retrieval import CACHE, documents, signature
from techrag.storage import DB, index_key


def validate(stage, vectors):
    with closing(sqlite3.connect(stage.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Database check failed")
        if db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] < TARGET:
            raise ValueError("Incomplete metadata")
        if not db.execute("SELECT 1 FROM fts_build WHERE signature=?", (index_key(db),)).fetchone():
            raise ValueError("FTS index is stale")
        rows = documents(db)
        with np.load(vectors, allow_pickle=False) as data:
            matrix = data["vectors"]
            if data["key"].item() != signature(rows) or matrix.shape != (len(rows), 384):
                raise ValueError("Mismatched vector cache")
            if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4):
                raise ValueError("Invalid vectors")
        with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as old:
            for url, title, date, text in old.execute("SELECT url,title,date,text FROM articles"):
                if db.execute("SELECT title,date,text FROM articles WHERE url=?", (url,)).fetchone() != (
                    title,
                    date,
                    text,
                ):
                    raise ValueError("Local article changed after staging: " + url)


def activate():
    if running():
        raise RuntimeError("Останови TechRAG перед заменой базы.")
    vectors = STAGE.with_suffix(".npz")
    validate(STAGE, vectors)
    backup = DB.parent / "backups" / datetime.now().strftime("%Y%m%d-%H%M%S")
    backup.mkdir(parents=True)
    for path in (DB, CACHE):
        if path.exists():
            shutil.copy2(path, backup / path.name)
    print("Backup:", backup)
    # A missing or stale vector cache is never used by Retriever.
    STAGE.replace(DB)
    vectors.replace(CACHE)
    print("Installed", DB)


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    activate()
