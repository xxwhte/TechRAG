"""Short original summaries for the isolated, model-free product tour."""

import sqlite3
from contextlib import closing

from techrag.search.russian import build_russian
from techrag.storage import build_index, insert_unique, prepare

CARDS = [
    (
        "ХвостРадар в Авито",
        "https://habr.com/ru/companies/avito/articles/1114182/",
        "ХвостРадар в Авито помогает искать пропавших питомцев по фотографии. "
        "Алгоритм сравнивает фото из объявлений, учитывает дату и место пропажи.",
    ),
    (
        "Дистилляция BERT",
        "https://habr.com/ru/articles/692570/",
        "В эксперименте по дистилляции BERT автор использовал корпус русскоязычных твитов. "
        "Задача эксперимента — бинарная классификация.",
    ),
    (
        "Прогноз времени прибытия",
        "https://habr.com/ru/articles/653317/",
        "Модель DeepETA в Uber оценивает ожидаемое время прибытия машины или курьера.",
    ),
    (
        "Генераторы JavaScript",
        "https://learn.javascript.ru/generators",
        "Генераторы JavaScript позволяют выдавать значения по одному. "
        "Объявление генератора начинается с function*, а значение выдаётся через yield.",
    ),
    (
        "Отмена запроса fetch",
        "https://learn.javascript.ru/fetch-abort",
        "Чтобы отменить запрос fetch, передайте сигнал AbortController и вызовите метод abort().",
    ),
    (
        "Хранилище браузера",
        "https://learn.javascript.ru/localstorage",
        "В браузере localStorage и sessionStorage сохраняют пары ключ и значение.",
    ),
    (
        "Доступность интерфейса",
        "https://doka.guide/a11y/wcag/",
        "WCAG — рекомендации по доступности веб-контента для людей с инвалидностью.",
    ),
    (
        "Прозрачность CSS",
        "https://doka.guide/css/opacity/",
        "Свойство opacity в CSS задаёт прозрачность всего элемента, включая его содержимое.",
    ),
    (
        "Поле формы",
        "https://doka.guide/html/label/",
        "Тег label связывает подпись и элемент формы. Клик по подписи помогает выбрать связанное поле.",
    ),
]


def prepare_demo(folder):
    path = folder / "demo.sqlite"
    with closing(sqlite3.connect(path)) as db:
        prepare(db)
        insert_unique(db, [dict(url=url, title=title, text=text, date="") for title, url, text in CARDS])
        build_index(db, persist=True)
        build_russian(db, folder / "russian.sqlite")
    return path
