# Установка и эксплуатация

## Установка из исходников

Распакуйте проект, установите [uv](https://docs.astral.sh/uv/getting-started/installation/) и из папки с `pyproject.toml` выполните `uv sync --locked`. Если уже есть рабочая папка с базой и моделями, запускайте приложение из неё.

Все команды ниже выполняются в корне проекта. Нужны uv и Python 3.11. Полная конфигурация проверялась на Windows x64, Ryzen 5 7500F и RTX 4060 8 ГБ. Для MiniLM требуется AVX2, для включённой в скрипт сборки llama.cpp — Windows x64 и Vulkan. Оставьте запас места для загрузок, окружения и резервных копий.

### Запуск поиска

```bash
uv run --locked python -m techrag serve --no-llm
```

При первом запуске TechRAG загрузит архив Хабра и отберёт 250 статей. Если база уже есть, сервис откроет её. Флаг `--no-llm` отключает Qwen. Для запуска с установленной моделью уберите этот флаг.

На Windows после установки зависимостей и загрузки статей можно открывать `Start.cmd`. Сервис доступен по адресу [127.0.0.1:8770](http://127.0.0.1:8770/). Перед сборкой полной коллекции остановите сервер сочетанием `Ctrl+C`.

### Полная сборка

```powershell
uv sync --locked
uv run python -m techrag seed
uv run python -m techrag collect --snapshot
uv run python -m techrag models --reranker --windows-llm
uv run python -m techrag build
uv run python -m techrag audit --db data/library-stage.sqlite
uv run python -m techrag activate
uv run python -m techrag index
uv run python -m techrag serve
```

- Для режима без генерации опустите `--windows-llm`. При недоступности Qwen приложение возвращает цитаты. Журнал запуска модели находится в `data/models/engine.log`.
- Команда `--snapshot` сверяет четыре публикации с [контрольными суммами](avito.json). Если текст на сайте изменился или исчез, можно собрать библиотеку без него. Состав изменится, а строгая оценка `--expanded` требует все 125 целевых URL.
- По умолчанию векторы вычисляются на CPU. Это самая длительная часть сборки. После прерывания используйте `uv run python -m techrag build --resume` для повторного использования промежуточной базы. Незавершённое вычисление векторов начнётся заново.
- Перед заменой [скрипт активации](../techrag/ingest/activate.py) проверяет SQLite, сохранность прежних статей, подпись индекса и нормы векторов. Старая база и прежний векторный индекс копируются в `data/backups/<дата-время>/`. Для отката остановите приложение и восстановите из одной копии `articles.sqlite` и `vectors.npz`.
- Для добавления свежих публикаций остановите приложение и выполните `uv run python -m techrag collect --limit 4`. После изменения корпуса `serve` перестроит индексы. Текущая версия пересчитывает все векторы.

### Ускорение сборки на Windows

Для опубликованных замеров эмбеддинги рассчитаны с помощью DirectML и E5 FP32. Чтобы повторить эту конфигурацию, замените строку `uv run python -m techrag build` в инструкции полной сборки следующими командами PowerShell. DirectML устанавливается в отдельную папку, рабочее окружение сервиса использует CPU. При использовании квантованного E5 результаты могут отличаться.

```powershell
uv run python -m techrag models --fp32
uv pip install --target .tools\dml --no-deps onnxruntime-directml==1.24.4
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = "$PWD\.tools\dml"
    .\.venv\Scripts\python.exe -m techrag build --gpu
} finally {
    $env:PYTHONPATH = $previous
}
```

### Запись демонстрации

Для записи нужны Chrome, полная коллекция с публикациями Авито, поиск по формам русских слов (BM25 RU), E5, BGE-M3 и BGE-reranker. В ролике с генерацией также используется локальная Qwen3. Остановите основной сервер, чтобы освободить память для моделей.

```powershell
uv run --locked --with playwright --with imageio-ffmpeg python scripts/demo.py --qwen
```

Сценарий запускает временный сервер на локальном порту и открывает чистый профиль Chrome. Он показывает ответ со ссылкой на первоисточник и сравнение BGE с BM25. После проверки выдачи и мобильной вёрстки скрипт заменит [видео](media/Демо.mp4) и оба снимка интерфейса в `docs/media/`. Для записи с цитатами без генерации замените `--qwen` на `--offline`. При использовании DirectML подключите его через `PYTHONPATH`, как в примере ниже.

### Поиск перефразировок

Выполняйте в подготовленной коллекции с индексом E5. Команда `models --semantic` дополнительно загрузит BGE-M3 и BGE-reranker-v2-m3, всего около 2,3 ГБ в FP16. Индекс для 10 000 статей занимает ещё 41 МБ. Для обычного поиска эти модели необязательны.

```powershell
uv run --locked python -m techrag models --semantic
uv run --locked python -m techrag index
uv run --locked python -m techrag semantic
uv run --locked python -m techrag serve --no-llm
```

Команды выше используют CPU. Повторная оценка десятков фрагментов может занять много времени. На Windows с видеокартой рекомендуется DirectML. Для воспроизведения замера используйте полный индекс E5 FP32 из раздела об ускорении сборки. Замените последние две команды на блок ниже. Пропустите установку DirectML, если предыдущая сборка уже положила его в `.tools\dml`.

```powershell
uv pip install --target .tools\dml --no-deps onnxruntime-directml==1.24.4
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = "$PWD\.tools\dml"
    .\.venv\Scripts\python.exe -m techrag semantic --gpu
    .\.venv\Scripts\python.exe -m techrag serve --no-llm
} finally {
    $env:PYTHONPATH = $previous
}
```

После сборки [Start.cmd](../Start.cmd) подхватит DirectML из этой папки при наличии `data/bge-leads.npz`. Если установлен Qwen, обычный запуск может загрузить его вместе с поиском. При ограниченной видеопамяти используйте команду с `--no-llm`.

В браузере включите экспертный режим и выберите «Перефразировки · BGE» и «Фрагменты». Оставьте 5 результатов и автоматический выбор кандидатов. Состояние доступно в `/health` по полям `dual`, `bge_rerank` и `bge_gpu`. Модели загружаются в память только при первом запросе к соответствующему режиму. После изменения базы повторите `index` и `semantic`. Устаревший индекс отключается, остальные режимы остаются доступны. При прерывании сборки повторная команда продолжает с последней сохранённой группы статей.
