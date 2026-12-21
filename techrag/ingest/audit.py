"""Offline checks for the installed corpus or a staged corpus."""

import argparse
import json
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

from techrag.models import ROOT
from techrag.search.chunking import PASSAGE_LIMIT, model_title, tokenizer
from techrag.storage import DB, fingerprint, index_key


@lru_cache(maxsize=1)
def pair_tokenizer():
    path = ROOT / "minilm.json"
    if not path.exists():
        return None
    model = Tokenizer.from_file(str(path))
    model.no_truncation()
    model.no_padding()
    return model


def inspect_article(record):
    title, text, digest, count, chunks = record
    if fingerprint(text) != digest or count != len(text.split()):
        raise ValueError(f"Bad metadata: {title}")
    # Reconstruct the document by aligning each original span with its predecessor.
    prefix = "passage: " + model_title(title) + ". "
    cursor = maximum = max_pair = 0
    pair = pair_tokenizer()
    question = " test" * 64
    if pair and len(pair.encode(question, add_special_tokens=False).ids) != 64:
        raise ValueError("Unexpected MiniLM tokenizer")
    for part in chunks:
        start = text.rfind(part, 0, cursor + len(part) + 1)
        if start < 0 or text[cursor:start].strip():
            raise ValueError(f"Gap in text: {title} @ {cursor}")
        cursor = start + len(part)
        length = len(tokenizer().encode(prefix + part).ids)
        if length > PASSAGE_LIMIT:
            raise ValueError(f"E5 overflow: {title} ({length})")
        maximum = max(length, maximum)
        if pair:
            length = len(pair.encode(question, model_title(title) + ". " + part).ids)
            if length > 512:
                raise ValueError(f"MiniLM overflow: {title} ({length})")
            max_pair = max(length, max_pair)
    if text[cursor:].strip() or not chunks:
        raise ValueError(f"Missing end: {title}")
    return maximum, max_pair


def audit(db):
    if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError("SQLite integrity check failed")
    if not db.execute("SELECT 1 FROM fts_build WHERE signature=?", (index_key(db),)).fetchone():
        raise ValueError("Stale index")
    articles = dict()
    counts = Counter()
    categories = Counter()
    total_words = undated = authors = companies = 0
    for url, title, text, digest, n, source, topic, date, author, company in db.execute(
        "SELECT url,title,text,text_hash,word_count,source,category,publication_date,author,company FROM documents"
    ):
        articles[url] = (title, text, digest, n, [])
        counts[source] += 1
        categories[topic] += 1
        total_words += n
        undated += int(not date)
        authors += int(bool(author))
        companies += int(bool(company))
    if len(articles) != db.execute("SELECT count(*) FROM articles").fetchone()[0]:
        raise ValueError("Incomplete metadata")
    for url, part, body in db.execute("SELECT url,part,body FROM fragments ORDER BY url,part"):
        parts = articles[url][-1]
        if part != len(parts) + 1:
            raise ValueError("Missing or repeated chunk id")
        parts.append(body)
    with ProcessPoolExecutor(4) as pool:
        stats = list(pool.map(inspect_article, articles.values(), chunksize=32))
    return dict(
        articles=len(articles),
        sources=dict(counts),
        words=total_words,
        categories=dict(categories),
        chunks=sum(len(a[-1]) for a in articles.values()),
        without_date=undated,
        with_author=authors,
        with_company=companies,
        coverage_checked=len(stats),
        max_passage_tokens=max(size for size, _ in stats),
        max_minilm_tokens_with_64_token_query=max(size for _, size in stats) or None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DB)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        report = json.dumps(audit(db), ensure_ascii=False, indent=2)
        print(report)
        if args.report:
            args.report.write_text(report + "\n", encoding="utf-8")
