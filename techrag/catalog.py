"""Metadata for search filters. Older four-column databases remain readable."""

import json
from collections import Counter
from urllib.parse import urlsplit


def load_catalog(db):
    catalog = {}
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='documents'").fetchone():
        for row in db.execute("""SELECT url, document_id, publication_date, author, company,
                                source, category, tags, language, word_count, origin FROM documents"""):
            url, doc_id, date, author, company, source, topic, tags, lang, words, origin = row
            catalog[url] = dict(
                document_id=doc_id,
                date=date,
                author=author,
                company=company,
                source=source,
                category=topic,
                tags=json.loads(tags),
                language=lang,
                word_count=words,
                origin=origin,
            )
    for url, i, date in db.execute("SELECT url,rowid,date FROM articles"):
        if url not in catalog:
            source = {"habr.com": "habr", "doka.guide": "doka", "learn.javascript.ru": "javascript"}.get(
                urlsplit(url).hostname, "other"
            )
            catalog[url] = dict(
                document_id=i,
                date=date or None,
                author=None,
                source=source,
                category=None,
                tags=[],
                language="ru",
                origin=url,
                word_count=None,
                company="Авито" if "/companies/avito/" in url else None,
            )
    return catalog


def options(catalog):
    result = {}
    for field in ("source", "category", "company"):
        counts = Counter(item[field] for item in catalog.values() if item[field])
        result[field] = dict(sorted(counts.items()))
    result["year"] = dict(
        sorted(Counter(item["date"][:4] for item in catalog.values() if item["date"]).items(), reverse=True)
    )
    return result


def allowed_urls(catalog, *, source=None, category=None, company=None, year=None, tag=None):
    if not any((source, category, company, year, tag)):
        return None
    return {
        url
        for url, item in catalog.items()
        if (not source or item["source"] == source)
        and (not category or item["category"] == category)
        and (not company or item["company"] == company)
        and (not year or (item["date"] or "")[:4] == str(year))
        and (not tag or any(tag.casefold() == t.casefold() for t in item["tags"]))
    }
