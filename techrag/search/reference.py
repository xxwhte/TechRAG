"""Search English manuals by identifier or by concepts expressed in Russian."""

import re
from collections import defaultdict

from techrag.search.intents import patterns
from techrag.search.retrieval import Retriever, diverse
from techrag.search.russian import analyze
from techrag.search.vocabulary import concepts

SYMBOL = re.compile(r"[a-z_][a-z_0-9]*(?:\.[a-z_][a-z_0-9]*)*")
CONTEXT = {
    "python",
    "pandas",
    "pd",
    "df",
    "dataframe",
    "series",
    "csv",
    "json",
    "excel",
    "sql",
    "xlsx",
    "nan",
    "na",
}


class ReferenceRetriever(Retriever):
    def __init__(self, db, cache):
        super().__init__(db, cache)
        self.names = defaultdict(set)
        self.first = {}
        self.by_source = defaultdict(set)
        self.passages = defaultdict(list)
        self.modules = defaultdict(set)
        targets = defaultdict(set)
        for row in self.rows:
            title, url = row["title"], row["url"]
            self.passages[url].append(row)
            if row["part"] != 1:
                continue
            self.first[url] = row
            self.by_source["pandas" if "pandas.pydata.org/" in url else "python"].add(url)
            if "/whatsnew/" in url:
                continue
            anchor = url.partition("#")[2]
            targets[anchor].add(url)
            if SYMBOL.fullmatch(title.lower()) and (anchor in {title, "c." + title, "import__"}):
                parts = title.lower().split(".")
                for start in range(len(parts)):
                    self.names[".".join(parts[start:])].add(url)
                targets[title].add(url)
            elif anchor.startswith("module-"):
                self.modules[anchor[7:].lower()].add(url)
            elif anchor == "more-on-lists":
                for method in re.findall(r"\blist\.[a-z_]+(?=\()", row["body"]):
                    self.names[method].add(url)
        self.rules = [
            (set().union(*(targets[name] for name in names)), groups) for names, groups in patterns()
        ]

    def symbols(self, query, words):
        tokens = SYMBOL.findall(query.lower())
        found = set()
        for token in tokens:
            if token == "zip" and "archive" in words:
                continue
            if token == "yield" and "yield(" not in query.lower():
                continue
            name = re.sub(r"^pd\.", "pandas.", token)
            name = re.sub(r"^df\.", "dataframe.", name)
            if token in CONTEXT and query.lower().strip() != token:
                continue
            urls = self.names.get(name, set())
            # A bare Python builtin takes precedence over unrelated methods called e.g. 'get'.
            exact = {url for url in urls if self.first[url]["title"].lower() == name}
            found.update(exact or urls)
        return found

    def resolve(self, query, allowed):
        words = set(analyze(query).split()) | concepts(query)
        pandas = bool(words & {"pandas", "df", "pd", "dataframe", "series"})
        python = "python" in words
        if pandas != python and allowed is None:
            source = self.by_source["pandas" if pandas else "python"]
            allowed = source
        matches = self.symbols(query, words)
        if matches and (allowed is None or matches & allowed):
            return matches if allowed is None else matches & allowed, allowed, "identifier"
        scored = defaultdict(set)
        for urls, groups in self.rules:
            if urls and all(words & group for group in groups):
                compatible = urls if allowed is None else urls & allowed
                if compatible:
                    scored[len(groups)].update(compatible)
        if scored:
            targets = scored[max(scored)]
            if "list" in words and "dataframe" not in words and targets & self.by_source["python"]:
                targets = targets & self.by_source["python"]
            if words & {"csv", "excel", "parquet", "sql"} and targets & self.by_source["pandas"]:
                targets = targets & self.by_source["pandas"]
            return targets, allowed, "terms"
        modules = self.modules.get(query.lower().strip())
        if modules:
            return modules if allowed is None else modules & allowed, allowed, "module"
        return set(), allowed, "identifier" if matches else None

    def primary(self, url, query):
        """Prefer a parameter definition over its occurrence in the function signature."""
        first = self.first[url]
        signature = first["body"].split("\n", 1)[0].split(")", 1)[0]
        params = set(re.findall(r"\b([a-z]\w*)=", signature))
        candidates = set(SYMBOL.findall(query.lower())) | concepts(query)
        if "delimiter" in candidates:
            candidates.add("sep")
        explicit = set(SYMBOL.findall(query.lower()))
        for param in sorted(params & candidates, key=lambda x: (x not in explicit, x != "sep", x)):
            definition = re.compile(r"\b" + param + r" (?=str|int|bool|float|dict|list|scalar|array|\{)")
            for row in self.passages[url]:
                match = definition.search(row["body"])
                if match:
                    return dict(
                        row, focus=match.start(), excerpt=row["body"][match.start() : match.start() + 300]
                    )
        return dict(first)

    def find(self, query, k=5, mode="hybrid", *, body=False, allowed=None, pool_size=None):
        if k < 1 or (allowed is not None and not allowed) or not re.search(r"[^\W_]", query):
            return []
        if mode == "dense":
            return super().find(query, k, mode, body=body, allowed=allowed)
        targets, allowed, match = self.resolve(query, allowed)
        if match:
            # Fetch the introductory passage for each resolved object, then parameter details.
            hits = [self.primary(url, query) for url in sorted(targets)[:k]]
            if len(hits) < k and any(len(self.passages[url]) > 1 for url in targets):
                more = super().find(query, k, mode, body=True, allowed=targets, pool_size=pool_size)
                seen = {(hit["url"], hit["part"]) for hit in hits}
                hits.extend(hit for hit in more if (hit["url"], hit["part"]) not in seen)
            for rank, hit in enumerate(hits, 1):
                hit.update(score=1 / rank, match=match)
                hit.setdefault("excerpt", hit["body"][:300])
                if not body:
                    hit.pop("body")
            return hits[:k]
        english = sorted(concepts(query) - {"python", "pandas", "df", "pd"})
        expanded = query
        if re.search("[а-яё]", query.lower()) and english:
            expanded = query + " " + " ".join(english[:24])
        # Reranker calls self.find(..., 'hybrid') for its candidate pool.
        if mode == "rerank":
            return super().find(query, k, mode, body=body, allowed=allowed, pool_size=pool_size)
        hits = super().find(expanded, max(k, 40), mode, body=body, allowed=allowed)
        for hit in hits:
            if "/whatsnew/" in hit["url"] and not re.search(r"\d\.\d|измен|верси|нового", query.lower()):
                hit["score"] *= 0.4
            if hit["part"] == 1:
                hit["score"] *= 1.15
            if "/c-api/" in hit["url"] and not re.search(r"\b[cс]\b|cpython|pyobject", query.lower()):
                hit["score"] *= 0.45
            title_terms = set(analyze(hit["title"]).split()) - {"pandas", "dataframe", "series"}
            hit["score"] *= 1 + 0.35 * len(title_terms.intersection(english))
        return diverse(sorted(hits, key=lambda x: -x["score"]), k)


def reference_quotes(sources):
    """Show an original excerpt even when the question and the docs use different languages."""
    sources = [hit.copy() for hit in sources]
    lines = []
    for i, hit in enumerate(sources, 1):
        text = hit["body"]
        if "focus" in hit:
            text = text[hit["focus"] :]
        elif hit["part"] == 1:
            # The word-based chunker normalizes line breaks when E5 is absent.
            if "\n" in text:
                text = text.split("\n", 1)[1]
            else:
                text = re.sub(r"^(?:property \S+|(?:class )?[\w.]+\(.*?\)) (?=[A-Z])", "", text)
        quote = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
        if len(quote) > 400:
            quote = quote[:400].rsplit(" ", 1)[0] + "…"
        hit["quote"] = quote
        lines.append(f"[{i}] {hit['title']} — {quote}")
    return {"answer": "\n".join(lines) or "Совпадений в документации нет.", "sources": sources}
