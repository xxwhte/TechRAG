"""Ищем статьи из архива среди всех документов текущей базы."""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from statistics import median

from techrag.search.retrieval import MODES, Retriever
from techrag.storage import DB, build_index

# Один целевой документ на запрос. Идентификаторы соответствуют URL на Хабре.
CASES = [
    ("Как распознать рукописный текст в архивах?", 712510),
    ("Дистилляция BERT для классификации", 692570),
    ("Как найти похожие товары в рекомендательных системах?", 580162),
    ("Прогноз времени прибытия Uber", 653317),
    ("Визуализация потока Kafka в Grafana", 682582),
    ("Как определить, что текст написала нейросеть?", 702424),
    ("Анализ отзывов в геопоиске Яндекса", 665132),
    ("Алгоритмы суммаризации текста", 514540),
    ("Как обучить модель с Apache Cassandra и Spark?", 692800),
    ("Сравнение сервисов распознавания интентов", 695402),
]


# В каждой паре целевая статья одна и та же.
PAIRS = [
    ("Как компьютеру прочитать старые записи о моих предках?", 712510),
    ("Как сделать маленькую модель из большой для определения класса?", 692570),
    ("Как подобрать пользователю следующее видео на основе предыдущего?", 580162),
    ("Сколько минут ждать машину после заказа такси?", 653317),
    ("Как вывести сообщения из топика на дашборд?", 682582),
    ("Как отличить написанное человеком от машинной генерации?", 702424),
    ("Как быстро узнать, что посетителям понравилось в кафе?", 665132),
    ("Как автоматически получить краткий пересказ длинного документа?", 514540),
    ("Как связать распределённое хранилище с обработкой больших данных?", 692800),
    ("Как понять намерение клиента в диалоге с ботом?", 695402),
]


def evaluate(retriever, cases, mode):
    results = []
    for query, article_id in cases:
        target = (
            article_id if isinstance(article_id, str) else f"https://habr.com/ru/articles/{article_id}/"
        )
        if not retriever.db.execute("SELECT 1 FROM articles WHERE url=?", (target,)).fetchone():
            raise ValueError(f"Цель отсутствует в базе: {target}")
        start = time.perf_counter()
        hits = retriever.find(query, 5, mode)
        elapsed = (time.perf_counter() - start) * 1000
        rank = next((i for i, hit in enumerate(hits, 1) if hit["url"] == target), None)
        results.append(
            dict(
                query=query,
                target=target,
                rank=rank,
                latency_ms=round(elapsed, 2),
                top5=[{"url": h["url"], "part": h["part"]} for h in hits],
            )
        )
    return {
        "recall@5": sum(r["rank"] is not None for r in results) / len(results),
        "mrr@5": sum(1 / r["rank"] for r in results if r["rank"]) / len(results),
        "median_ms": median(r["latency_ms"] for r in results),
        "queries": results,
    }


def load_questions(db, *, strict=False):
    pairs = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "questions.json").read_text(encoding="utf-8")
    )
    urls = {row[0] for row in db.execute("SELECT url FROM articles")}
    available = [p for p in pairs if p["url"] in urls]
    if strict and len(available) != len(pairs):
        raise ValueError(f"В базе есть только {len(available)} из {len(pairs)} целевых статей")
    if not available:
        raise ValueError("Нет целевых статей в базе")
    return [
        (label, [(p[key], p["url"]) for p in available])
        for label, key in [("Термины", "terms"), ("Перефразировки", "paraphrase")]
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, help="Сохранить результаты по каждому вопросу")
    parser.add_argument("--expanded", action="store_true", help="Все 250 вопросов вместо исходных 20")
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--db", type=Path, default=DB)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        build_index(db)
        retriever = Retriever(db, cache=None) if args.modes == ["bm25"] else Retriever(db)
        modes = ["bm25", "dense", "hybrid"] if retriever.encoder else ["bm25"]
        if retriever.reranker:
            modes.append("rerank")
        if args.modes:
            if retriever.articles:
                modes.append("dual")
                if retriever.articles.can_rerank:
                    modes.append("bge_rerank")
            if retriever.russian:
                modes.append("bm25_ru")
                if retriever.encoder:
                    modes.extend(["hybrid_ru", "unique_ru"])
                if retriever.reranker:
                    modes.append("rerank_ru")
            if not set(args.modes) <= set(modes):
                raise ValueError(f"Загружены только {modes}")
            modes = args.modes
        groups = (
            load_questions(db, strict=True)
            if args.expanded
            else [("Термины", CASES), ("Перефразировки", PAIRS)]
        )
        report = {"chunks": len(retriever.rows), "results": {}}
        for mode in modes:
            retriever.find("поиск", 5, mode)  # прогрев не входит в замеры
            report["results"][mode] = {}
            for label, cases in groups:
                stats = evaluate(retriever, cases, mode)
                report["results"][mode][label] = stats
                print(
                    f"{mode} / {label}: Recall@5 = {stats['recall@5']:.3f}, "
                    f"MRR@5 = {stats['mrr@5']:.3f}, median = {stats['median_ms']:.1f} ms",
                    flush=True,
                )
        if args.report:
            args.report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
