"""HTTP-интерфейс к поиску и экстрактивным ответам TechRAG."""

import json
import logging
import re
import sqlite3
import time
from contextlib import ExitStack, asynccontextmanager, closing
from pathlib import Path
from threading import Lock
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from techrag import __version__
from techrag.catalog import allowed_urls, load_catalog, options
from techrag.generation import generate, generate_with_evidence, local_model, verify
from techrag.manuals import MANUALS, installed_manuals
from techrag.search.combined import matching_example, merge
from techrag.search.definitions import article_topic, definition_query, definition_quotes, definitions
from techrag.search.manual_bge import LIMIT, ManualBGE, answer_context
from techrag.search.manual_vectors import ManualVectors
from techrag.search.query import QueryTools, can_expand, needs_current_data, relevance, suggestions
from techrag.search.reference import ALIASES, ReferenceRetriever, alignment_context, reference_quotes
from techrag.search.retrieval import CACHE, Mode, Retriever
from techrag.search.russian import analyze, stem
from techrag.search.translation import translate
from techrag.search.vocabulary import concepts
from techrag.storage import DB, build_index

UI = Path(__file__).parent

STOP = set(
    [
        "а",
        "в",
        "во",
        "на",
        "для",
        "и",
        "по",
        "о",
        "об",
        "с",
        "со",
        "у",
        "из",
        "к",
        "от",
        "за",
        "не",
        "что",
        "кто",
        "когда",
        "мне",
        "можно",
        "нужно",
        "надо",
        "хочу",
        "это",
        "как",
        "зачем",
        "почему",
        "где",
        "какие",
        "какой",
        "какая",
        "чем",
        "чего",
        "ли",
        "или",
        "при",
        "про",
        "такое",
        "есть",
        "работает",
    ]
)


def tokens(text, russian=False):
    words = set(re.findall(r"[^\W_]+", text.lower())) - STOP
    return {stem(w.replace("ё", "е")) for w in words} if russian else words


def ask(hits, question, *, russian=False):
    """Prefer broad query coverage, then terms specific to fewer candidate articles."""
    terms = tokens(question, russian)
    documents = {}
    for hit in hits:
        words = tokens(hit["title"] + " " + hit["body"], russian)
        documents.setdefault(hit["url"], set()).update(terms & words)
    weights = {t: 1 / max(1, sum(t in doc for doc in documents.values())) for t in terms}
    candidates = []
    for hit in hits:
        body = hit["body"]
        # Отсекаем совпадения исключительно по общим словам в длинных вопросах.
        if len(terms & tokens(hit["title"] + " " + body, russian)) * 3 < 2 * len(terms):
            continue
        sentences = re.split(r"(?<=[.!?])\s+", body)
        if hit["part"] > 1:
            sentences = sentences[1:]  # начало окна может обрезать предложение
        for sentence in sentences:
            if not 30 <= len(sentence) <= 400 or not sentence.endswith((".", "!", "?")):
                continue
            overlap = tokens(sentence, russian) & terms
            matches = len(overlap)
            if matches and matches * 2 >= len(terms):
                specificity = sum(weights[t] for t in sorted(overlap))
                candidates.append(((matches, specificity), hit["score"], sentence, hit))
    quotes, sources, urls = [], [], set()
    for _, _, quote, hit in sorted(candidates, key=lambda x: x[:2], reverse=True):
        if hit["url"] in urls or quote in quotes:
            continue
        urls.add(hit["url"])
        quotes.append(quote)
        sources.append({**{k: v for k, v in hit.items() if k != "body"}, "quote": quote})
        if len(sources) == 3:
            break
    answer = "\n".join(f"[{i}] {s}" for i, s in enumerate(quotes, 1))
    return {"answer": answer or "Подходящих цитат в базе не найдено.", "sources": sources}


def context_for(hits):
    selected, urls = [], set()
    for hit in hits:
        if hit["url"] in urls:
            continue
        urls.add(hit["url"])
        selected.append(hit)
        if len(selected) == 3:
            break
    return selected


Scope = Literal["all", "articles", "docs"]


def open_db(stack, path):
    db = stack.enter_context(
        closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False))
    )
    build_index(db)
    db.commit()
    return db


def manual_info(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='coverage'").fetchone():
        return {}
    manuals = json.loads(db.execute("SELECT report FROM coverage").fetchone()[0])
    for source, stats in manuals.items():
        if source in MANUALS:
            manual = MANUALS[source]
            stats.update(
                label=manual.label,
                base=manual.base,
                scope="inventory" if "listed" in stats else "selected" if manual.pages else "archive",
            )
    return manuals


def create_app(
    path=DB,
    *,
    enable_llm=False,
    use_evidence=True,
    review=True,
    demo=False,
    reference=False,
    lexical=False,
    passage_vectors=True,
    manual_path=None,
):
    lock, inference = Lock(), Lock()

    @asynccontextmanager
    async def lifespan(app):
        if not path.is_file():
            raise RuntimeError("Нет базы данных. Запусти python -m techrag seed")
        with ExitStack() as stack:
            db = app.state.db = open_db(stack, path)
            collections = app.state.collections = {}
            app.state.manuals = {}
            app.state.docs = None
            app.state.library = ""
            app.state.warning = ""
            if not reference:
                collections["articles"] = load_catalog(db)
                app.state.engine = Retriever(
                    db,
                    CACHE if path == DB else None,
                    russian_index=path.with_name("russian.sqlite") if demo else None,
                )
            manual = path if reference else manual_path
            if not manual and not demo and path == DB:
                manual = installed_manuals(path.parent)
            if manual:
                try:
                    ref = db if reference else open_db(stack, manual)
                    catalog = load_catalog(ref)
                    if not catalog:
                        raise ValueError("Пустой справочник")
                    manuals = manual_info(ref)
                    # Only the standalone docs command uses the large passage index.
                    use_passages = reference and passage_vectors and not lexical
                    engine = ReferenceRetriever(ref, manual.with_suffix(".npz") if use_passages else None)
                except (sqlite3.Error, OSError, ValueError, TypeError, KeyError, AttributeError):
                    if reference:
                        raise
                    logging.getLogger("uvicorn.error").exception("Не удалось открыть справочник")
                    app.state.warning = "Справочник не открылся. Доступен поиск по статьям."
                else:
                    app.state.library = manual.stem
                    app.state.manuals = manuals
                    app.state.docs = engine
                    collections["docs"] = catalog
                    if reference:
                        app.state.engine = engine
            app.state.catalog = collections.get("articles", {}) | collections.get("docs", {})
            vectors = None
            if app.state.docs and not (reference and lexical):
                try:
                    vectors = ManualVectors(manual, app.state.docs)
                except (OSError, ValueError, KeyError, EOFError):
                    logging.getLogger("uvicorn.error").warning("Индекс имён E5 недоступен")
            app.state.tools = QueryTools(app.state.docs, vectors)
            app.state.manual_bge = None
            if app.state.docs and not lexical:
                try:
                    app.state.manual_bge = ManualBGE.open(manual, app.state.docs, app.state.engine.articles)
                except Exception:
                    logging.getLogger("uvicorn.error").exception("Индекс BGE-M3 справочника недоступен")
                    app.state.warning = "Обновите индекс документации командой python -m techrag docs-bge."
            with local_model(enable_llm) as model:
                app.state.model = model
                yield

    app = FastAPI(title="TechRAG", version=__version__, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=UI / "static"), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home():
        return (UI / "index.html").read_text(encoding="utf-8")

    @app.get("/quality", response_class=HTMLResponse, include_in_schema=False)
    def quality():
        return (Path(__file__).resolve().parents[2] / "docs" / "quality.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {
            "service": "TechRAG",
            "articles": len(app.state.collections.get("articles", {})),
            "sections": len(app.state.collections.get("docs", {})),
            "doc_chunks": len(app.state.docs.rows) if app.state.docs else 0,
            "api_vectors": bool(app.state.tools.vectors and app.state.tools.vectors.encoder),
            "docs_bge": app.state.manual_bge is not None,
            "docs_bge_gpu": bool(app.state.manual_bge and app.state.manual_bge.gpu),
            "library": app.state.library,
            "warning": app.state.warning,
            "scopes": list(app.state.collections),
            "chunks": 0 if reference else len(app.state.engine.rows),
            "vectors": bool(app.state.engine.encoder),
            "reranker": bool(app.state.engine.reranker),
            "demo": demo,
            "reference": reference,
            "manuals": app.state.manuals,
            "dual": bool(app.state.engine.articles),
            "bge_rerank": bool(app.state.engine.articles and app.state.engine.articles.can_rerank),
            "bge_gpu": bool(app.state.engine.articles and app.state.engine.articles.gpu),
            "russian": app.state.engine.russian,
            "generation": app.state.model is not None,
            "version": app.version,
        }

    def catalog_for(scope):
        if scope == "all":
            return app.state.catalog
        if scope not in app.state.collections:
            raise HTTPException(422, "Коллекция не подключена")
        return app.state.collections[scope]

    @app.get("/examples")
    def examples(scope: Scope = "all"):
        catalog_for(scope)
        if scope == "all" and len(app.state.collections) == 2:
            return [
                "Что такое список?",
                "Как удалить дубликаты строк в pandas?",
                "Как отменить запрос fetch?",
                "Как отсортировать список в Python?",
            ] + (["Как разбить выборку на обучение и тест?"] if "sklearn" in app.state.manuals else [])
        if scope != "articles" and "sklearn" in app.state.manuals:
            samples = {
                "sklearn": "Как разбить выборку на обучение и тест?",
                "numpy": "Как изменить форму массива в NumPy?",
                "torch": "Как загружать данные батчами в PyTorch?",
                "seaborn": "Как построить тепловую карту в seaborn?",
                "scipy": "Как вычислить корреляцию Пирсона в SciPy?",
                "pandas": "Как удалить дубликаты строк в pandas?",
            }
            return [q for src, q in samples.items() if src in app.state.manuals]
        if reference or scope == "docs":
            return [
                "Как удалить дубликаты строк в pandas?",
                "Как отсортировать список в Python?",
                "Чем отличаются df.loc и df.iloc?",
                "Как прочитать CSV в pandas?",
                "Как создать виртуальное окружение?",
                "Как переименовать столбец в таблице?",
            ]
        if demo:
            return []
        with lock:
            rows = app.state.db.execute(
                "SELECT title FROM articles WHERE length(title) BETWEEN 24 AND 88 ORDER BY date DESC, url LIMIT 5"
            )
            return [r[0] for r in rows]

    @app.get("/filters", summary="Справочник фильтров с числом документов")
    def filters(scope: Scope = "all"):
        return options(catalog_for(scope))

    def selection(
        scope: Scope = "all",
        source: str | None = None,
        category: str | None = None,
        company: str | None = None,
        year: int | None = Query(None, ge=1900, le=2100),
        tag: str | None = None,
    ):
        return scope, allowed_urls(
            catalog_for(scope), source=source, category=category, company=company, year=year, tag=tag
        )

    def resolve(mode, scope):
        if scope == "docs" and not reference:
            return "bm25"
        if mode in {"dual", "bge_rerank"}:
            index = app.state.engine.articles
            if not index or (mode == "bge_rerank" and not index.can_rerank):
                raise HTTPException(503, "Нужны модели E5 и BGE и индекс python -m techrag semantic")
            return mode
        if mode.endswith("_ru") and not app.state.engine.russian:
            raise HTTPException(503, "Соберите русский индекс через python -m techrag index")
        if mode in {"rerank", "rerank_ru"} and not app.state.engine.reranker:
            raise HTTPException(503, "Для переранжирования нужны индекс E5 и модель MiniLM")
        if mode == "bm25_ru":
            return mode
        if app.state.engine.encoder is None:
            if mode in {"dense", "hybrid_ru", "unique_ru"}:
                raise HTTPException(503, "Запусти python -m techrag index для построения индекса")
            return "bm25"
        return mode

    def pool(mode, size, k):
        if size is None:
            return {}
        if mode not in {"rerank", "rerank_ru", "bge_rerank"} or size < k:
            raise HTTPException(422, "Число кандидатов должно покрывать выдачу и требует переранжирования")
        return {"pool_size": size}

    def retrieve(q, k, scope, allowed, mode, kwargs, *, answering, expand, deep_docs, catboost, auto_docs):
        original = q
        if deep_docs:
            if scope == "articles" or "docs" not in app.state.collections:
                raise HTTPException(422, "Для глубокого поиска по документации выберите справочник")
            if not app.state.manual_bge:
                raise HTTPException(503, "Нужны модели BGE и индекс python -m techrag docs-bge")
        q = app.state.tools.correct(original)
        combined = scope == "all" and len(app.state.collections) == 2

        def permitted(name):
            if scope not in ("all", name) or name not in app.state.collections:
                return set()
            if allowed is None or not combined:
                return allowed
            return allowed.intersection(app.state.collections[name])

        article_urls, doc_urls = permitted("articles"), permitted("docs")
        auto = auto_docs and not deep_docs
        if auto and app.state.manual_bge and app.state.manual_bge.gpu and (doc_urls is None or doc_urls):
            # Keep explicit calls and article-only questions on the fast path.
            has_library = bool(set(analyze(q).split()) & ALIASES.keys())
            deep_docs = bool(
                (
                    scope == "docs"
                    or reference
                    or has_library
                    or (doc_urls and not article_urls)
                    or len(concepts(q)) >= 2
                )
                and can_expand(q, app.state.docs)
                and not definition_query(q)
                and app.state.docs.resolve(q, doc_urls)[2] not in {"identifier", "module"}
            )
        articles, docs = [], []
        names = None
        english = None
        if (
            expand
            and app.state.model
            and (doc_urls is None or doc_urls)
            and can_expand(original, app.state.docs)
            and not definition_query(original)
            and inference.acquire(blocking=False)
        ):
            deadline = time.monotonic() + 20
            try:
                try:
                    names = suggestions(app.state.model, original, deadline=deadline)
                except (httpx.HTTPError, ValueError, TypeError, KeyError):
                    logging.getLogger("uvicorn.error").warning("Не удалось уточнить запрос")
                remaining = deadline - time.monotonic()
                if deep_docs and remaining > 0:
                    try:
                        english = translate(app.state.model, original, timeout=remaining)
                    except (httpx.HTTPError, ValueError, TypeError, KeyError):
                        logging.getLogger("uvicorn.error").warning("Поиск без перевода запроса")
            finally:
                inference.release()
        with lock:
            if doc_urls is None or doc_urls:
                doc_mode = mode if reference and not deep_docs else "bm25"
                count = LIMIT if deep_docs else k
                docs = app.state.docs.find(
                    q,
                    count,
                    doc_mode,
                    body=True,
                    allowed=doc_urls,
                    **(kwargs if reference and not deep_docs else {}),
                )
                if doc_mode == "bm25" and (names or app.state.tools.vectors):
                    docs = app.state.tools.expand(q, docs, names, doc_urls, count)
                if deep_docs:
                    try:
                        refined = app.state.manual_bge.refine(
                            original, q, docs, doc_urls, english, catboost=catboost
                        )
                    except Exception as exc:
                        logging.getLogger("uvicorn.error").exception(
                            "Ошибка глубокого поиска по документации"
                        )
                        if not auto:
                            raise HTTPException(
                                503, "Глубокий поиск недоступен. Выберите быстрый поиск."
                            ) from exc
                        refined = docs
                    if refined is not docs:
                        doc_mode = "docs_bge"
                    docs = refined
                for hit in docs:
                    hit.update(collection="docs", mode=doc_mode)
                    if doc_mode == "docs_bge" and english:
                        hit["translated_query"] = english
            if article_urls is None or article_urls:
                definition = definition_query(q) if answering or combined else None
                direct = (
                    definitions(app.state.db, app.state.collections["articles"], definition, article_urls)
                    if definition
                    else None
                )
                if direct:
                    articles = direct
                else:
                    articles = app.state.engine.find(q, k, mode, body=True, allowed=article_urls, **kwargs)
                    if definition and definition[1]:
                        articles = [
                            hit
                            for hit in articles
                            if article_topic(hit, app.state.catalog[hit["url"]]) == definition[1]
                        ]
                for hit in articles:
                    hit.update(collection="articles", mode=mode)
        if combined and (article_urls is None or article_urls) and (doc_urls is None or doc_urls):
            hits = merge(q, articles, docs, k)
        else:
            hits = (articles or docs)[:k]
        if q != original:
            for hit in hits:
                hit["corrected_query"] = q
        return hits

    @app.get("/search", summary="Найти фрагменты")
    def find(
        q: str = Query(min_length=1, max_length=300),
        k: int = Query(5, ge=1, le=20),
        mode: Mode = "hybrid",
        full: bool = False,
        expand: bool = False,
        deep_docs: bool = False,
        auto_docs: bool = False,
        catboost: bool = False,
        candidates: int | None = Query(None, ge=1, le=60),
        allowed=Depends(selection),
    ):
        scope, urls = allowed
        mode = resolve(mode, scope)
        hits = retrieve(
            q,
            k,
            scope,
            urls,
            mode,
            pool(mode, candidates, k),
            answering=False,
            auto_docs=auto_docs,
            expand=expand,
            deep_docs=deep_docs,
            catboost=catboost,
        )
        for hit in hits:
            hit.update(app.state.catalog[hit["url"]])
            if not full:
                hit.pop("body", None)
        return hits

    @app.get("/ask", summary="Ответить по статьям и показать источники")
    def answer(
        q: str = Query(min_length=1, max_length=300),
        mode: Mode = "hybrid",
        generate_answer: bool = True,
        expand: bool = False,
        deep_docs: bool = False,
        auto_docs: bool = False,
        catboost: bool = False,
        stream: bool = False,
        result_count: int = Query(0, ge=0, le=20),
        candidates: int | None = Query(None, ge=1, le=60),
        allowed=Depends(selection),
    ):
        start = time.perf_counter()
        scope, urls = allowed
        mode = resolve(mode, scope)
        kwargs = pool(mode, candidates, result_count)
        live = needs_current_data(q)
        hits = (
            retrieve(
                q,
                min(20, candidates or 20),
                scope,
                urls,
                mode,
                kwargs,
                answering=True,
                auto_docs=auto_docs,
                expand=expand,
                deep_docs=deep_docs,
                catboost=catboost,
            )
            if tokens(q) and not live
            else []
        )
        primary = hits[0]["collection"] if hits else "docs" if reference or scope == "docs" else "articles"
        corrected = hits[0].get("corrected_query") if hits else None
        evidence = [hit for hit in hits if hit["collection"] == primary]
        search_query = corrected or q
        confidence, reason = relevance(search_query, evidence, tokens(search_query, True))
        if live:
            reason = "Для ответа нужны актуальные данные"
        if confidence == "low":
            evidence = []
        elif (
            primary == "docs"
            and evidence[0].get("mode") == "docs_bge"
            and evidence[0].get("match") not in {"identifier", "module", "definition"}
        ):
            evidence = alignment_context(q, evidence) or answer_context(evidence)
        elif primary == "docs" and evidence[0].get("match") in {
            "terms",
            "identifier",
            "definition",
            "module",
        }:
            # Related suggestions can be useful for browsing but do not override the direct evidence.
            evidence = [hit for hit in evidence if hit.get("match") == evidence[0].get("match")]
        example = None
        if (
            primary == "docs"
            and evidence
            and evidence[0].get("match") in {"identifier", "terms", "suggestion"}
        ):
            example = matching_example(hits, evidence[0]["title"])
        clarify = len(evidence) > 1 and "followup" in evidence[0]
        if result_count:
            for i, hit in enumerate(hits, 1):
                hit["rank"] = i
        results = [{**hit, **app.state.catalog[hit["url"]]} for hit in hits[:result_count]]
        searched = time.perf_counter()

        def finish(generate):
            data = make_answer(
                evidence, q, mode, generate and not clarify, start, searched, primary == "docs", example
            )
            data.update(
                scope=scope,
                deep_docs=any(hit.get("mode") == "docs_bge" for hit in hits),
                translated_query=next(
                    (hit["translated_query"] for hit in hits if "translated_query" in hit), None
                ),
                collection=primary,
                confidence=confidence,
                confidence_reason=reason,
                corrected_query=corrected,
            )
            if confidence == "low":
                data["answer"] = (
                    "В локальной коллекции нет актуальных данных для такого ответа. В режиме «Фрагменты» можно посмотреть архивные материалы."
                    if live
                    else "Надёжного ответа в выбранных материалах нет. Уточните технологию или название функции."
                )
            if clarify:
                data["clarifications"] = [
                    {"label": hit["topic"], "query": hit["followup"]} for hit in evidence
                ]
                if generate:
                    data["generation_status"] = "needs_context"
            if result_count:
                data["results"] = results if confidence != "low" else []
            return data

        def events():
            if generate_answer and app.state.model and evidence and not clarify:
                yield json.dumps({"preview": finish(False)}, ensure_ascii=False) + "\n"
            yield json.dumps({"final": finish(generate_answer)}, ensure_ascii=False) + "\n"

        if stream:
            return StreamingResponse(
                events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"}
            )
        return finish(generate_answer)

    def make_answer(hits, q, mode, generate_answer, start, searched, from_docs, example):
        defining = bool(not from_docs and hits and hits[0].get("match") == "definition")
        sources = [dict(hit, body=hit["quote"]) for hit in hits] if defining else context_for(hits)
        if example and generate_answer and app.state.model:
            sources = [*sources[:2], example]
        result = None
        verdict = None
        generation_status = "disabled" if not generate_answer else "unavailable"
        if not sources:
            generation_status = "no_context"
        if generate_answer and app.state.model and sources:
            if not inference.acquire(blocking=False):
                generation_status = "busy"
            else:
                try:
                    generator = generate_with_evidence if use_evidence else generate
                    result = generator(app.state.model, q, sources)
                    if result and use_evidence and review:
                        verdict = verify(app.state.model, q, result, sources)
                    if verdict and not (verdict["relevant"] and verdict["supported"]):
                        generation_status, result = "rejected", ""
                    else:
                        generation_status = (
                            "invalid" if result is None else "answered" if result else "abstained"
                        )
                except (httpx.HTTPError, KeyError, ValueError, IndexError, TypeError):
                    result = None
                    generation_status = "error"
                    logging.getLogger("uvicorn.error").warning("Generation unavailable")
                finally:
                    inference.release()
        if result is None:
            for hit in sources:
                hit.pop("evidence", None)
            if from_docs:
                data = reference_quotes(context_for(hits))
            elif defining:
                data = definition_quotes(hits)
            else:
                data = ask(hits, q, russian=mode.endswith("_ru") or mode in {"dual", "bge_rerank"})
            kind = "quotes" if data["sources"] else "empty"
        elif not result:
            data = {"answer": "В найденных материалах недостаточно информации.", "sources": []}
            kind = "empty"
        else:
            data = {"answer": result, "sources": sources}
            kind = "qwen"
        for hit in data["sources"]:
            if "body" in hit:
                hit["context"] = hit["body"]
            hit.pop("body", None)
            hit.update(app.state.catalog[hit["url"]])
        end = time.perf_counter()
        data.update(
            kind=kind,
            mode=mode,
            generation_status=generation_status,
            review=verdict,
            search_ms=round((searched - start) * 1000),
            answer_ms=round((end - searched) * 1000),
            elapsed_ms=round((end - start) * 1000),
        )
        return data

    return app


app = create_app(enable_llm=True)
