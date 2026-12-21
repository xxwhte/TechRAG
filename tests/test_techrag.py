import sqlite3
import tempfile
import unittest
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from techrag.ingest.corpus import sample
from techrag.ingest.rss import parse_feed, parse_text
from techrag.storage import build_index, chunks, insert_unique, prepare, search
from techrag.web.api import create_app


class PipelineTest(unittest.TestCase):
    def test_feed(self):
        xml = """<rss><channel><item><title>A</title>
        <link>https://habr.com/ru/companies/avito/articles/42/?utm_source=rss</link>
        <pubDate>Thu, 17 Dec 2026 10:00:00 GMT</pubDate></item></channel></rss>"""
        self.assertEqual(
            list(parse_feed(xml)),
            [dict(title="A", date="2026-12-17", url="https://habr.com/ru/companies/avito/articles/42/")],
        )

    def test_body(self):
        self.assertEqual(
            parse_text('<div id="post-content-body">Поиск <b>фото</b></div>Меню'), "Поиск фото"
        )
        with self.assertRaises(ValueError):
            parse_text("<nav>Меню</nav>")

    def test_overlap(self):
        self.assertEqual(list(chunks("a b c d e", 3, 1)), ["a b c", "c d e"])
        with self.assertRaises(ValueError):
            list(chunks("a", 3, 3))

    def test_search(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        prepare(db)
        db.execute("INSERT INTO articles VALUES ('url','Поиск','2026-01-01','по фото')")
        build_index(db)
        build_index(db)
        self.assertEqual([r["url"] for r in search(db, "ФОТО")], ["url"])
        self.assertEqual(search(db, "пропуск"), [])
        self.assertEqual(search(db, "?!"), [])

    def test_import(self):
        source = dict(
            id=45,
            language="ru",
            type="article",
            title="Тест",
            time_published=1700000000,
            hubs=["machine_learning"],
            text_html="<p>" + "пример " * 300 + "</p>",
        )
        rows = [
            dict(source, id=1, type="news"),
            dict(source, id=2, language="en"),
            dict(source, id=3, text_html="Короткое"),
            source,
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path)
            (article,) = sample(path, limit=1)
        self.assertEqual(article["url"], "https://habr.com/ru/articles/45/")
        self.assertEqual(article["date"], "2023-11-14")
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        prepare(db)
        self.assertEqual(insert_unique(db, [article]), 1)
        self.assertEqual(
            insert_unique(db, [article, dict(article, url="another", text=article["text"].upper() + "  ")]),
            0,
        )


class ApiTest(unittest.IsolatedAsyncioTestCase):
    async def test_endpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.sqlite"
            db = sqlite3.connect(path)
            prepare(db)
            sentence = "Дистилляция позволяет уменьшить размер модели BERT."
            insert_unique(
                db,
                [
                    dict(
                        url="https://habr.com/ru/articles/1/",
                        title="BERT",
                        date="2022-01-01",
                        text=sentence,
                    )
                ],
            )
            db.close()
            app = create_app(path)
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
            ):
                results = (await client.get("/search?q=BERT")).json()
                self.assertEqual(results[0]["part"], 1)
                self.assertNotIn("body", results[0])
                full = (await client.get("/search?q=BERT&full=true")).json()
                self.assertEqual(full[0]["body"], sentence)
                self.assertEqual((await client.get("/search?q=BERT&mode=rerank")).status_code, 503)
                self.assertEqual((await client.get("/ask?q=BERT&mode=rerank")).status_code, 503)
                self.assertFalse((await client.get("/health")).json()["reranker"])
                self.assertEqual((await client.get("/search?q=BERT&k=0")).status_code, 422)
                answer = (await client.get("/ask?q=BERT")).json()
                self.assertEqual(answer["answer"], "[1] " + sentence)
                self.assertEqual(answer["sources"][0]["url"], results[0]["url"])
                self.assertEqual((await client.get("/ask?q=zzzzz")).json()["sources"], [])
                page = await client.get("/?q=BERT")
                self.assertIn("TechRAG", page.text)
                self.assertEqual((await client.get("/health")).json()["articles"], 1)
                self.assertEqual((await client.get("/search?q=a&mode=dense")).status_code, 503)
