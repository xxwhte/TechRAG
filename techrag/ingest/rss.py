"""Fetch AvitoTech articles by RSS or by the pinned demo manifest."""

import argparse
import json
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from contextlib import closing
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from techrag import __version__
from techrag.storage import DB, fingerprint, insert_unique, prepare

FEED = "https://habr.com/ru/rss/companies/avito/articles/"


def parse_feed(xml):
    for item in ET.fromstring(xml).findall("./channel/item"):
        url = (item.findtext("link") or "").split("?")[0].strip()
        if not re.fullmatch(r"https://habr\.com/ru/companies/avito/articles/\d+/", url):
            continue
        yield {
            "url": url,
            "title": " ".join(item.findtext("title").split()),
            "date": parsedate_to_datetime(item.findtext("pubDate")).date().isoformat(),
        }


def parse_text(html):
    page = BeautifulSoup(html, "html.parser")
    body = page.select_one("#post-content-body, .tm-article-body")
    if body is None:
        raise ValueError("Не найден блок статьи")
    return clean_body(body)


def clean_body(body):
    for tag in body.select("script, style, noscript"):
        tag.decompose()
    text = " ".join(body.get_text(" ", strip=True).split())
    if not text:
        raise ValueError("Пустая статья")
    return text


def collect(limit, snapshot=False):
    DB.parent.mkdir(exist_ok=True)
    with (
        closing(sqlite3.connect(DB)) as db,
        httpx.Client(
            timeout=20, headers={"User-Agent": f"TechRAG/{__version__} (educational reader)"}
        ) as client,
    ):
        prepare(db)
        if snapshot:
            manifest = Path(__file__).resolve().parents[2] / "docs" / "avito.json"
            articles = json.loads(manifest.read_text(encoding="utf-8"))
        else:
            articles = parse_feed(client.get(FEED).raise_for_status().content)
        added = 0
        for article in articles:
            if added >= limit:
                break
            if not re.fullmatch(r"https://habr\.com/ru/companies/avito/articles/\d+/", article["url"]):
                raise ValueError("Некорректный адрес статьи")
            stored = db.execute("SELECT text FROM articles WHERE url=?", (article["url"],)).fetchone()
            if stored:
                if snapshot and fingerprint(stored[0]) != article["sha256"]:
                    raise ValueError("Текст изменился: " + article["url"])
                continue
            time.sleep(10)
            response = client.get(article["url"]).raise_for_status()
            article["text"] = parse_text(response.text)
            if snapshot and fingerprint(article["text"]) != article["sha256"]:
                raise ValueError("Текст изменился: " + article["url"])
            added += insert_unique(db, [article])
            print(len(article["text"].split()), article["title"], flush=True)
        print("Добавлено статей", added)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=4, help="Сколько новых статей загрузить")
    parser.add_argument("--snapshot", action="store_true", help="Статьи AvitoTech из демо")
    args = parser.parse_args()
    collect(args.limit, args.snapshot)
