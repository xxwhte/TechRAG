"""Keep contiguous original spans and leave room for the title and query."""

from functools import lru_cache

from tokenizers import Tokenizer

from techrag.models import ROOT

# E5 and MiniLM share an XLM-R vocabulary. Reserve 64 tokens for a MiniLM
# question, four pair delimiters and some margin for prefix tokenization.
PASSAGE_LIMIT = 440
OVERLAP = 48
MIN_FILL = 0.88
VERSION = "token-v2-440-48"
TOKENIZER = ROOT / "tokenizer.json"


@lru_cache(maxsize=1)
def tokenizer():
    model = Tokenizer.from_file(str(TOKENIZER))
    model.no_truncation()
    model.no_padding()
    return model


@lru_cache(maxsize=16384)
def model_title(title):
    # Bound pathological titles without changing the displayed article title.
    if not TOKENIZER.exists():
        return title[:120]
    offsets = tokenizer().encode(title, add_special_tokens=False).offsets
    return title if len(offsets) <= 48 else title[: offsets[47][1]]


def word_chunks(text, size=350, overlap=60):
    """Legacy word-based fallback, usable without any model files."""
    if not 0 <= overlap < size:
        raise ValueError("Нужно 0 <= overlap < size")
    words = text.split()
    for start in range(0, len(words), size - overlap):
        yield " ".join(words[start : start + size])
        if start + size >= len(words):
            break


def passages(text, title, *, model=None, limit=PASSAGE_LIMIT, overlap=OVERLAP):
    if not 96 <= limit <= PASSAGE_LIMIT or not 0 <= overlap < limit - 64:
        raise ValueError("Invalid token window or overlap")
    if model is None and not TOKENIZER.exists():
        yield from word_chunks(text)
        return
    model = model or tokenizer()
    prefix = "passage: " + model_title(title) + ". "
    budget = limit - len(model.encode(prefix).ids)
    offsets = model.encode(text, add_special_tokens=False).offsets
    start, n = 0, len(offsets)
    if n == 0:
        if text.strip():
            yield text.strip()
        return
    while start < n:
        end = min(start + budget, n)
        if end < n:
            floor = start + int(budget * MIN_FILL)
            # Prefer the end of a sentence, then a word boundary.
            boundary = next(
                (
                    i
                    for i in range(end, floor, -1)
                    if text[offsets[i][0] - 1 : offsets[i][0]].isspace()
                    and text[offsets[i - 1][1] - 1 : offsets[i - 1][1]] in ".!?"
                ),
                None,
            )
            end = boundary or next(
                (i for i in range(end, floor, -1) if text[offsets[i][0] - 1 : offsets[i][0]].isspace()), end
            )
        left = offsets[start][0] if start else 0
        while True:
            right = offsets[end][0] if end < n else len(text)
            part = text[left:right].strip()
            used = len(model.encode(prefix + part).ids)
            if used <= limit:
                break
            end -= max(1, used - limit)
            if end <= start:
                raise ValueError("Не удалось уместить фрагмент в окно E5")
        if part:
            yield part
        if end >= n:
            break
        start = max(start + 1, end - overlap)
        for i in range(start, min(start + 10, end)):
            if text[offsets[i][0] - 1 : offsets[i][0]].isspace():
                start = i
                break
