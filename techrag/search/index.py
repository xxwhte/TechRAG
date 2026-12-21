"""Build the two lexical indexes and, when installed, index with E5."""

import argparse
import sqlite3
from contextlib import closing

from techrag.models import ROOT
from techrag.search.retrieval import index_vectors
from techrag.search.russian import build_russian
from techrag.storage import DB, build_index


def update(gpu=False):
    if not DB.exists():
        raise FileNotFoundError("Нет основной базы. Выполните python -m techrag seed")
    with closing(sqlite3.connect(DB.as_uri() + "?mode=rw", uri=True)) as db:
        build_index(db, persist=True)
        build_russian(db)
        if (ROOT / "e5.onnx").is_file() and (ROOT / "tokenizer.json").is_file():
            index_vectors(db, gpu=gpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    update(parser.parse_args().gpu)
