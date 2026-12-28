"""Merge independent search results by rank, without comparing incompatible scores."""

import re
from itertools import zip_longest

from techrag.search.reference import ALIASES, SYMBOL, lookup_text
from techrag.search.retrieval import diverse
from techrag.search.russian import analyze
from techrag.search.vocabulary import concepts


def merge(query, articles, docs, limit):
    """Prefer direct matches, then alternate distinct URLs from each collection."""
    terms = set(analyze(query).split())
    library = bool(terms & ALIASES.keys())
    match = docs[0].get("match") if docs else None
    names = {
        name.split(".")[-1]
        for name in SYMBOL.findall(lookup_text(query))
        if "." in name and name.split(".")[0] in ALIASES
    }
    if not library and terms & {"html", "css", "javascript", "js", "dom", "wcag"}:
        docs = []
    if articles and articles[0].get("match") == "definition":
        # Keep all interpretations together, even if the Python manual also matches.
        return (articles + (diverse(docs, limit) if match == "definition" else []))[:limit]
    if articles and docs and not library:
        # A bare method name (e.g. fetch) can occur in many unrelated APIs.
        if match == "identifier" and "." in docs[0]["title"] and not re.search(r"[._(]", query.rstrip(".")):
            docs = []
        elif not match or match in {"semantic", "bge"}:
            words = concepts(query)
            docs = [hit for hit in docs if hit["title"].lower() in words]
    if names and not docs:
        return []
    if docs and (match or library):
        # Prefer articles that actually mention the resolved API or requested library.
        symbols = names or {hit["title"].lower().split(".")[-1] for hit in docs[:3]}
        anchors = symbols | {word for word in terms & ALIASES.keys() if len(word) > 2}
        mentions = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in anchors) + r")\b", re.I)
        articles = [a for a in articles if mentions.search(a["title"] + " " + a["body"])]
    first, second = (docs, articles) if match or library else (articles, docs)
    ranked = [hit for pair in zip_longest(first, second) for hit in pair if hit]
    return diverse(ranked, limit)


def matching_example(hits, symbol):
    """Include a Russian example only if it actually uses the documented API."""
    name = symbol.rsplit(".", 1)[-1]
    if len(name) < 4 or not name.isidentifier():
        return None
    pattern = re.compile(rf"\b{re.escape(name)}\s*\(")
    return next(
        (hit for hit in hits if hit["collection"] == "articles" and pattern.search(hit["body"])), None
    )
