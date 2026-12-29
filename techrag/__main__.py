"""Repository entry point. Run python -m techrag --help for the available tasks."""

import argparse
import runpy
import sys

from techrag import __version__

COMMANDS = {
    "demo": ("techrag.launch", "Демо на встроенных карточках, без скачивания моделей"),
    "serve": ("techrag.launch", "Поиск по статьям и установленной документации"),
    "docs": ("techrag.launch", "Справочник Python и pandas, --ml для выборки, --full для всех источников"),
    "seed": ("techrag.ingest.corpus", "Загрузить начальные 250 статей Хабра"),
    "collect": ("techrag.ingest.rss", "Дополнить коллекцию статьями AvitoTech"),
    "models": ("techrag.models", "Загрузить модели с проверкой SHA-256"),
    "build": ("techrag.ingest.library", "Собрать большой корпус отдельно от рабочей БД"),
    "audit": ("techrag.ingest.audit", "Проверить БД и индексы"),
    "activate": ("techrag.ingest.activate", "Сохранить резервную копию и подключить корпус"),
    "semantic": ("techrag.search.bge", "Индекс BGE-M3 по началу каждой статьи"),
    "docs-bge": ("techrag.search.manual_bge", "Индекс BGE-M3 для глубокого поиска по документации"),
    "index": ("techrag.search.index", "Проверить и при необходимости обновить индексы"),
}


def main():
    parser = argparse.ArgumentParser(prog="python -m techrag", description="TechRAG · локальный поиск")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True, metavar="команда")
    for name, (_, help_text) in COMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)
    args, rest = parser.parse_known_args()
    module = COMMANDS[args.command][0]
    sys.argv = [f"python -m techrag {args.command}", *rest]
    if args.command in {"demo", "docs"}:
        sys.argv.append("--" + args.command)
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
