"""Find definitions in the original articles before falling back to ordinary passages."""

import re

from techrag.storage import search

QUESTION = re.compile(
    r"(?:что (?:такое|такой|такая|значит)|что представля(?:ет|ют) собой|что это за|что за)"
    r" [«\x22\x60]?([а-яёa-z]+)[»\x22\x60]?(?: (?:в |на )?([а-яёa-z]+))?[?.!]*"
)
# Singular and plural stems need not coincide (список / списки).
FORMS = {
    "список": ("список", "списки", "list"),
    "словарь": ("словарь", "словари", "dict"),
    "кортеж": ("кортеж", "кортежи", "tuple"),
    "массив": ("массив", "массивы", "array"),
    "генератор": ("генератор", "генераторы"),
    "замыкание": ("замыкание", "замыкания"),
}
TOPICS = {
    "Python": {"python", "питон", "питоне", "пайтон", "пайтоне"},
    "HTML": {"html", "хтмл"},
    "JavaScript": {"javascript", "js"},
    "CSS": {"css"},
    "SQL": {"sql"},
    "Java": {"java"},
}


def definition_query(question):
    match = QUESTION.fullmatch(" ".join(question.lower().split()))
    if not match:
        return None
    word, scope = match.groups()
    topic = next((name for name, aliases in TOPICS.items() if scope in aliases), None)
    if scope and not topic:
        return None
    for term, forms in FORMS.items():
        if word in forms:
            return term, topic
    return None


def article_topic(hit, metadata):
    tags = {tag.lower() for tag in metadata["tags"]}
    if metadata["source"] == "javascript":
        return "JavaScript"
    if "a11y" in tags and re.search(r"<[a-z]+>", hit["body"]):
        return "HTML"
    topics = [name for name, aliases in TOPICS.items() if tags & aliases]
    return topics[0] if len(topics) == 1 else None


def definitions(db, catalog, parsed, allowed):
    """Keep one direct definition per topic. None delegates to the selected retriever."""
    term, scope = parsed
    forms = [word for word in FORMS[term] if not word.isascii()]
    subjects = "|".join(word.capitalize() for word in forms)
    pattern = re.compile(
        rf"\b(?:{subjects})(?: \([\w ]{{1,32}}\))? "
        r"(?:[—–-] (?:это )?|это |явля(?:ется|ются) |состо(?:ит|ят) из |представля(?:ет|ют) собой )"
        r"[^.!?\n]{16,300}\."
    )
    found = {}
    for hit in search(db, " ".join(forms), 120, include_body=True, allowed=allowed):
        match = pattern.search(hit["body"])
        if not match:
            continue
        topic = article_topic(hit, catalog[hit["url"]])
        if not topic or topic in found or (scope and topic != scope):
            continue
        quote = match.group()
        # A Python article can also discuss a speech dictionary, unrelated to dict.
        if term == "словарь" and "ключ" not in quote.lower():
            continue
        # Stop at an incidental relative clause, keeping a verbatim, contiguous span.
        quote = re.split(r", (?:размер|длина) котор", quote, maxsplit=1)[0]
        if topic == "HTML":
            # Keep short, consecutive examples of the same term with its definition.
            for sentence in re.split(r"(?<=[.!?])\s+", hit["body"][match.end() :].strip())[:2]:
                if not re.search(rf"\b(?:{'|'.join(forms)})\b", sentence.lower()):
                    break
                extended = quote + " " + sentence
                if len(extended) > 320 or extended not in hit["body"] or not sentence.endswith("."):
                    break
                quote = extended
        found[topic] = dict(
            hit,
            topic=topic,
            quote=quote,
            match="definition",
            excerpt=quote,
            followup=f"Что такое {term} в {topic}?",
        )
    if not found:
        return None
    return [found[topic] for topic in TOPICS if topic in found][:3]


def definition_quotes(hits):
    lines = []
    for i, hit in enumerate(hits, 1):
        quote = hit["quote"]
        end = "" if quote.endswith(".") else "…"
        lines.append(f"{hit['topic']} [{i}]  {quote}{end}")
    return {"answer": "\n\n".join(lines), "sources": [hit.copy() for hit in hits]}
