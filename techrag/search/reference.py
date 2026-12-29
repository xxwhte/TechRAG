"""Search English manuals by identifier or by concepts expressed in Russian."""

import re
from collections import defaultdict

from techrag.manuals import MANUALS
from techrag.search.definitions import definition_query
from techrag.search.intents import patterns
from techrag.search.retrieval import Retriever, diverse
from techrag.search.russian import analyze
from techrag.search.vocabulary import concepts

SYMBOL = re.compile(r"[a-z_][a-z_0-9]*(?:\.[a-z_][a-z_0-9]*)*")
ALIASES = {
    analyze(alias): source
    for source, manual in MANUALS.items()
    for alias in [source, *manual.aliases.split()]
}
PREFIXES = {**ALIASES, "df": "pandas.dataframe", "plt": "matplotlib.pyplot", "px": "plotly.express"}
PYTHON_TYPES = {"список": "lists", "кортеж": "tuples", "словарь": "mapping-types-dict"}


def lookup_text(query):
    """Keep names of outer calls, without interpreting arguments as search terms."""
    # Match hyphenated package names before tokenization splits off "scikit".
    text = re.sub(r"\bscikit-(image|learn)\b", r"sk\1", query.lower())
    result = []
    depth = 0
    for i, char in enumerate(text):
        if depth:
            depth += (char == "(") - (char == ")")
        elif char == "(" and i and re.search(r"[a-z0-9_]\s*$", text[:i]):
            depth = 1
            result.append("()")
        else:
            result.append(char)
    return "".join(result)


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
        self.namespaces = defaultdict(set)
        self.type_sections = {}
        self.pandas_methods = defaultdict(set)
        targets = defaultdict(set)
        for url, source in db.execute("SELECT url,source FROM metadata"):
            self.by_source[source].add(url)
        for row in self.rows:
            title, url = row["title"], row["url"]
            self.passages[url].append(row)
            if row["part"] != 1:
                continue
            self.first[url] = row
            if any(part in url for part in ("/whatsnew/", "/whats_new/", "/release/")):
                continue
            anchor = url.partition("#")[2]
            if url in self.by_source["pandas"]:
                for owner in ("series", "dataframe"):
                    if anchor.lower().startswith(f"pandas.{owner}."):
                        self.pandas_methods[owner].add(url)
            # A package path can describe the search area rather than a callable.
            if SYMBOL.fullmatch(anchor.lower()):
                parts = anchor.split(".")
                for end in range(2, len(parts)):
                    if not parts[end - 1].islower():
                        break
                    self.namespaces[".".join(parts[:end])].add(url)
            if url in self.by_source["python"] and "/library/stdtypes.html#" in url:
                self.type_sections[anchor] = url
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

    def symbols(self, query, words, tokens, explicit):
        found = set()
        for token in tokens:
            if token == "zip" and "archive" in words:
                continue
            if token == "yield" and "yield(" not in query.lower():
                continue
            prefix, dot, suffix = token.partition(".")
            name = PREFIXES.get(prefix, prefix) + dot + suffix if dot else token
            if (
                not explicit
                and (len(token) == 1 or token in CONTEXT or token in ALIASES)
                and query.lower().strip() != token
            ):
                continue
            urls = self.names.get(name, set())
            if not urls and dot:
                urls = self.modules.get(name, set())
            if not urls and dot and prefix in ALIASES:
                urls = self.names.get(suffix, set()) & self.by_source[ALIASES[prefix]]
            # A bare Python builtin takes precedence over unrelated methods called e.g. 'get'.
            exact = {url for url in urls if self.first[url]["title"].lower() == name}
            spelling = {url for url in exact if self.first[url]["title"] in query}
            found.update(spelling or exact or urls)
        return found

    def namespace(self, name):
        prefix, _, suffix = name.partition(".")
        key = PREFIXES.get(prefix, prefix) + "." + suffix
        if key in self.names:
            return None
        return self.namespaces.get(key)

    def resolve(self, query, allowed):
        definition = definition_query(query)
        if definition and definition[0] in PYTHON_TYPES:
            term, topic = definition
            if topic not in (None, "Python"):
                return set(), allowed, "definition"
            url = self.type_sections.get(PYTHON_TYPES[term])
            if url:
                return {url} if allowed is None or url in allowed else set(), allowed, "definition"
        text = lookup_text(query)
        words = set(analyze(text).split()) | concepts(text)
        # A translated concept such as "series" may be an accidental homonym (серый / серия).
        explicit_words = set(analyze(text).split())
        requested = {ALIASES[word] for word in explicit_words if word in ALIASES}
        requested.update(words & {"python", "pandas"})
        # A conversion may involve two libraries. Keep both, but never widen a user filter.
        if len(requested) > 1:
            requested.discard("python")
        if requested:
            source = (
                self.by_source[next(iter(requested))]
                if len(requested) == 1
                else set().union(*(self.by_source[s] for s in requested))
            )
            allowed = source if allowed is None else allowed & source
        tokens = SYMBOL.findall(text)
        calls = re.findall(rf"(?<![\w.])({SYMBOL.pattern})\s*\(", text)
        qualified = [name for name in tokens if "." in name]
        if not calls and qualified and re.search("[а-яё]", text):
            spaces = [self.namespace(name) for name in qualified]
            if all(spaces):
                scope = set().union(*spaces)
                allowed = scope if allowed is None else allowed & scope
                tokens = [name for name in tokens if name not in qualified]
                qualified = []
        explicit = bool(calls or qualified)
        owners = set(tokens) & {"series", "dataframe", "df"}
        if "df" in owners:
            owners.discard("df")
            owners.add("dataframe")
        # Preserve the requested receiver through lexical search, hints and BGE.
        owner = None
        if not explicit and len(owners) == 1 and (not requested or requested == {"pandas"}):
            owner = next(iter(owners))
            other = "dataframe" if owner == "series" else "series"
            candidates = self.by_source["pandas"] - self.pandas_methods[other]
            if candidates:
                allowed = candidates if allowed is None else allowed & candidates
        tokens = calls or qualified or tokens
        matches = self.symbols(query, words, tokens, explicit)
        if explicit and (matches or any(t.partition(".")[0] in ALIASES and "." in t for t in tokens)):
            return matches if allowed is None else matches & allowed, allowed, "identifier"
        scored = defaultdict(set)
        for urls, groups in self.rules:
            if urls and all(words & group for group in groups):
                compatible = urls if allowed is None else urls & allowed
                if owner and not compatible:
                    compatible = set()
                    for url in urls:
                        anchor = url.partition("#")[2].lower()
                        if anchor.startswith(("pandas.dataframe.", "pandas.series.")):
                            key = f"pandas.{owner}.{anchor.split('.', 2)[2]}"
                            compatible.update(self.names.get(key, set()) & self.pandas_methods[owner])
                    if allowed is not None:
                        compatible &= allowed
                if compatible:
                    scored[len(groups)].update(compatible)
        if scored:
            targets = scored[max(scored)]
            if "list" in words and "dataframe" not in words and targets & self.by_source["python"]:
                targets = targets & self.by_source["python"]
            if words & {"csv", "excel", "parquet", "sql"} and targets & self.by_source["pandas"]:
                targets = targets & self.by_source["pandas"]
            return targets, allowed, "terms"
        # A word in a sentence can be the name of an unrelated API outside the selected source.
        # A standalone identifier must still respect the caller's filter.
        compatible = matches if allowed is None else matches & allowed
        if compatible or (matches and text.strip() in tokens):
            return compatible, allowed, "identifier"
        modules = self.modules.get(query.lower().strip())
        if modules:
            return modules if allowed is None else modules & allowed, allowed, "module"
        return set(), allowed, None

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
        english = sorted(concepts(query) - ALIASES.keys())
        expanded = query
        if re.search("[а-яё]", query.lower()) and english:
            expanded = query + " " + " ".join(english[:24])
        # Reranker calls self.find(..., 'hybrid') for its candidate pool.
        if mode == "rerank":
            return super().find(query, k, mode, body=body, allowed=allowed, pool_size=pool_size)
        hits = super().find(expanded, max(k, 40), mode, body=body, allowed=allowed)
        for hit in hits:
            if any(
                segment in hit["url"] for segment in ("/whatsnew/", "/whats_new/", "/release/")
            ) and not re.search(r"\d\.\d|измен|верси|нового", query.lower()):
                hit["score"] *= 0.4
            if hit["part"] == 1:
                hit["score"] *= 1.15
            if "/c-api/" in hit["url"] and not re.search(r"\b[cс]\b|cpython|pyobject", query.lower()):
                hit["score"] *= 0.45
            title_terms = set(analyze(hit["title"]).split()) - {"pandas", "dataframe", "series"}
            hit["score"] *= 1 + 0.35 * len(title_terms.intersection(english))
        return diverse(sorted(hits, key=lambda x: -x["score"]), k)


def alignment_context(question, hits):
    """Space added on the right means left alignment, and vice versa."""
    text = question.casefold()
    if not re.search(r"\b(?:дополн\w*|заполн\w*|добав\w*|добить|отступ\w*|padding|pad)\b", text):
        return []
    if not re.search(r"\b(?:строк\w*|пробел\w*|символ\w*|string|spaces?)\b", text):
        return []
    left = bool(re.search(r"\b(?:слева|left)\b", text))
    right = bool(re.search(r"\b(?:справа|right)\b", text))
    if left == right:
        return []
    wanted = "right" if left else "left"
    matched = []
    for hit in hits[:5]:
        description = hit["body"][:500].casefold()
        if re.search(r"\b(?:padding|padded)\b", description) and re.search(
            rf"\b{wanted}[ -](?:justified|aligned)\b", description
        ):
            matched.append(hit)
    return matched[:3]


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
