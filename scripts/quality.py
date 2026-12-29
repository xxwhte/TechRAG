"""Render the committed experiment snapshots as a self-contained HTML report."""

import json
import sys
from html import escape
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
if __name__ == "__main__":
    sys.path.insert(0, str(DOCS.parent))

from experiments import compare_answers as qa  # noqa: E402


def load(name):
    return json.loads((DOCS / "reports" / f"{name}.json").read_text(encoding="utf-8"))


METHODS = {
    "bm25": "BM25",
    "bm25_ru": "BM25 RU",
    "dense": "E5",
    "hybrid": "Гибридный",
    "hybrid_ru": "Гибридный RU",
    "unique_ru": "Гибридный RU · разные статьи",
    "minilm_8": "MiniLM · 8",
    "minilm_12": "MiniLM · 12",
    "minilm_20_raw": "MiniLM · 20 без удаления повторов",
    "minilm_20": "MiniLM · 20",
}

ENCODERS = {
    "e5_440_48": "E5 Small · 440 / 48",
    "e5_440_0": "E5 Small · 440 / 0",
    "e5_256_48": "E5 Small · 256 / 48",
    "e5_256_0": "E5 Small · 256 / 0",
    "bge_440_48": "BGE-M3 · 440 / 48",
    "paraphrase_440_48": "MiniLM Paraphrase · 440 / 48",
}


def table(stats, labels, counts=None):
    columns = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@5"]
    title = "<th>Чанков</th>" if counts else ""
    head = f"<th>Метод</th>{title}<th>R@1</th><th>R@5</th><th>R@10</th><th>MRR@10</th><th>nDCG@5</th>"
    rows = []
    for key, label in labels.items():
        cells = f"<td>{counts[key]}</td>" if counts else ""
        for metric in columns:
            score = stats[key][metric]
            css = ' class="pass"' if score == max(stats[k][metric] for k in labels) else ""
            text = f"{score:.1%}" if metric.startswith("recall") else f"{score:.3f}"
            cells += f"<td{css}>{text}</td>"
        rows.append(f"<tr><td>{label}</td>{cells}</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def comparison(report, labels, name, counts=None):
    titles = {"dev": "Подбор", "test": "Контроль", "all": "Все вопросы"}
    options, panels = [], []
    for i, (key, stats) in enumerate(report["summary"].items()):
        title = escape(titles.get(key, key))
        n = next(iter(stats.values()))["n"]
        options.append(f'<option value="{i}">{title} · {n}</option>')
        hidden = " hidden" if i else ""
        panels.append(f'<div class="panel"{hidden}>{table(stats, labels, counts)}</div>')
    return f'<div class="compare"><label>{name} <select>{"".join(options)}</select></label>{"".join(panels)}</div>'


def intervals():
    rows = json.loads((DOCS / "reports" / "uncertainty.json").read_text(encoding="utf-8"))
    items = []
    for row in rows:
        lo, hi = row["interval95_pp"]
        items.append(
            f"<li>{METHODS[row['baseline']]} → {METHODS[row['candidate']]} "
            f"<b>{row['delta_pp']:+.1f} п.п.</b> (от {lo:+.1f} до {hi:+.1f})</li>"
        )
    return "<ul>" + "".join(items) + "</ul>"


def failures(report):
    causes = {"top60_miss": "Нет в топ-60", "pool_miss": "Вне пула MiniLM", "reranker_miss": "Ниже топ-5"}
    items = []
    for r in report["cases"]:
        if r["outcome"] == "hit":
            continue
        category = escape(r["category"])
        items.append(
            f'<li><span class="warn">{causes[r["outcome"]]}</span> · {category} · '
            f'{escape(r["query"])} <a href="{escape(r["target"])}" target="_blank" rel="noopener">Цель ↗</a></li>'
        )
    return f"<details><summary>Промахи MiniLM в топ-5 · {len(items)}</summary><ol>{''.join(items)}</ol></details>"


def example(row, baseline=None):
    if row["target"]:
        status = "match" if row["matches_reference"] and row["target_cited"] else "check"
    else:
        status = "refusal" if row["kind"] == "empty" else "unexpected"
    label = {
        "match": "Слова и URL совпали",
        "check": "Проверить вручную",
        "refusal": "Отказ",
        "unexpected": "Лишний ответ",
    }[status]
    color = "warn" if status in {"check", "unexpected"} else "pass"
    refs = ""
    for citation in row["citations"]:
        url = citation["url"]
        if not url.startswith(("https://habr.com/", "https://learn.javascript.ru/", "https://doka.guide/")):
            raise ValueError(url)
        refs += (
            f'<a target="_blank" rel="noopener" href="{escape(url)}">[{citation["id"]}] {escape(url)} ↗</a>'
        )
        refs += "".join(f"<blockquote>{escape(q)}</blockquote>" for q in citation["evidence"])
    before = f"<small>Базовый запрос</small><p>{escape(baseline['answer'])}</p>" if baseline else ""
    reference = row["reference"] or "Ожидается отказ. Сведений для ответа нет."
    return f"""<details data-status="{status}"><summary><span class="{color}">{label}</span>
        {escape(row["question"])}</summary><article>
        <small>Эталон</small><p>{escape(reference)}</p>{before}
        <small>С проверкой цитат · {row["elapsed_ms"]} мс · {escape(row["status"])}</small>
        <p>{escape(row["answer"])}</p>{refs}</article></details>"""


def semantic_results(index):
    report = json.loads((DOCS / "reports" / "paraphrases.json").read_text(encoding="utf-8"))
    if report["index"] != index:
        raise ValueError("Incompatible semantic search corpus")
    summary = report["summary"]
    rows = []
    for group, label in [
        ("Термины", "Термины"),
        ("Перефразировки", "Перефразировки"),
        ("para_dev", "↳ Подбор"),
        ("para_test", "↳ Контроль"),
        ("all", "Все вопросы"),
    ]:
        n = summary[group]["minilm"]["n"]
        cells = ""
        for mode in ("minilm", "dual", "bge_rerank"):
            val = summary[group][mode]["recall@5"]
            cells += f"<td>{round(val * n)}/{n} · {val:.1%}</td>"
        rows.append(f"<tr><td>{label}</td>{cells}</tr>")
    change = report["paired"]
    lo, hi = change["interval95_pp"]
    median, p95 = report["latency_p50_p95"]["total_ms"]
    buckets = {"gain": [], "loss": [], "miss": []}
    for case in report["cases"]:
        if case["group"] != "Перефразировки":
            continue
        old = case["ranks"]["minilm"]
        new = case["ranks"]["bge_rerank"]
        if old and new and new <= 5:
            continue
        group = "loss" if old else "gain" if new and new <= 5 else "miss"
        old_label = old or "вне топ-5"
        new_label = new or "вне топ-32"
        buckets[group].append(
            f"<li>{escape(case['query'])} · {old_label} → {new_label} "
            f'<a href="{escape(case["target"])}" target="_blank" rel="noopener">Цель ↗</a></li>'
        )
    if len(buckets["gain"]) != change["wins"] or len(buckets["loss"]) != change["losses"]:
        raise ValueError("Inconsistent paired comparison")
    examples = "".join(
        f"<details><summary>{label} · {len(buckets[k])}</summary><ol>{''.join(buckets[k])}</ol></details>"
        for k, label in [
            ("gain", "Теперь в топ-5"),
            ("loss", "Выпали из топ-5"),
            ("miss", "Оба метода промахнулись"),
        ]
        if buckets[k]
    )
    return f"""
<h2>Поиск по перефразировкам</h2>
<p>Поиск по 10 000 статьям. E5 находит фрагмент, BGE-M3 оценивает начало статьи. BGE-reranker повторно читает оба текста для 32 статей. В таблице показаны попадания в топ-5.</p>
<div class="scroll"><table><thead><tr><th>Группа</th><th>MiniLM</th><th>E5 + BGE-M3</th><th>+ BGE-reranker</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p>Разница с MiniLM на всех перефразировках <b class="pass">{change["delta_pp"]:+.1f} п.п.</b> (95% интервал от {lo:+.1f} до {hi:+.1f}). Параметры выбраны по 100 из 125 вопросов. Контрольные 25 вопросов дают только предварительную оценку. Один вопрос меняет её на 4 п.п.</p>
<p>Дополнительных попаданий в топ-5 — {change["wins"]}. Потерянных попаданий — {change["losses"]}. У обоих методов вне топ-5 — {len(buckets["miss"])}.</p>
<p>После прогрева на RTX 4060 медиана поиска с BGE-reranker составила {median:.0f} мс. В 95% случаев поиск занимал до {p95:.0f} мс. Время генерации не включено.</p>
{examples}"""


def qwen_results():
    pairs, summary = qa.compare()
    tables = []
    for group, title in [
        ("all", "Все 36 вопросов"),
        ("holdout", "Контроль · 12"),
        ("qwen", "Разработка · 24"),
    ]:
        rows = []
        for key, (_, name) in qa.METHODS.items():
            s = summary[group][key]
            values = [
                name,
                f"{s['both']}/{s['known']}",
                f"{s['target']}/{s['known']}",
                f"{s['refused']}/{s['negative']}",
                f"{s['search_ms']:.0f}",
                f"{s['answer_ms']:.0f}",
                f"{s['elapsed_ms']:.0f}",
            ]
            rows.append("<tr>" + "".join(f"<td>{val}</td>" for val in values) + "</tr>")
        tables.append(
            f'<h3>{title}</h3><div class="scroll"><table><thead><tr><th>Поиск</th><th>Слова и URL</th><th>URL</th><th>Отказы</th><th>Поиск, мс</th><th>Ответ, мс</th><th>Всего, мс</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )
    cases = []
    for group, methods in sorted(pairs, key=lambda item: item[0]):
        base = methods["hybrid"]
        parts = []
        for key, (_, name) in qa.METHODS.items():
            row = methods[key]
            if row["target"]:
                verdict = "Слова и URL совпали" if qa.passed(row) else "Проверить"
            else:
                verdict = "Отказ" if qa.passed(row) else "Лишний ответ"
            css = "pass" if qa.passed(row) else "warn"
            quotes = []
            for c in row["citations"]:
                if not c["url"].startswith(
                    ("https://habr.com/", "https://learn.javascript.ru/", "https://doka.guide/")
                ):
                    raise ValueError("Unexpected citation")
                quotes.append(
                    f'<a href="{escape(c["url"])}" target="_blank" rel="noopener">[{c["id"]}] {escape(c["url"])} ↗</a>'
                )
                quotes.extend(f"<blockquote>{escape(q)}</blockquote>" for q in c["evidence"])
            parts.append(
                f'<article><b>{name}</b><br><span class="{css}">{verdict}</span> · {row["elapsed_ms"]} мс · {escape(row["status"])}<p>{escape(row["answer"])}</p>{"".join(quotes)}</article>'
            )
        changed = len({qa.passed(row) for row in methods.values()}) > 1
        label = "Изменился результат" if changed else "Одинаковая оценка"
        ref = base["reference"] or "Ожидается отказ"
        cases.append(
            f'<details data-group="{group}" data-change="{int(changed)}" data-negative="{int(not base["target"])}"><summary>{qa.DATASETS[group]} · {base["id"]} · {escape(base["question"])} <small>{label}</small></summary><p>Эталон — {escape(ref)}</p><section>{"".join(parts)}</section></details>'
        )
    return f"""
<h2 id="qwen">Влияние поиска на ответы Qwen3</h2>
<p>Один корпус, одни вопросы, один промпт с проверкой цитат. Для Hybrid приведены два прогона. Остальные режимы используют E5 и BGE-M3 с переранжированием и без него. Повторные запуски измерены через локальный /ask.</p>
<p>«Слова и URL» требует совпадения всех ожидаемых выражений и ссылки на целевую статью. Это приближённая проверка, она не оценивает полноту и смысл ответа. «Отказы» учитывают только вопросы без ответа. Время — медианы по каждому столбцу, включая первый запрос после загрузки модели.</p>
{"".join(tables)}
<label>Показать <select id="qwen-filter"><option value="">Все вопросы</option><option value="change">Изменения оценки</option><option value="holdout">Контроль</option><option value="qwen">Разработка</option><option value="negative">Без ответа в базе</option></select></label>
<div id="qwen-cases">{"".join(cases)}</div>
<script>
document.getElementById('qwen-filter').onchange=event=>{{
 const selected=event.target.value;
 document.querySelectorAll('#qwen-cases details').forEach(el=>{{
  el.hidden=Boolean(selected)&&selected!==el.dataset.group&&el.dataset[selected]!=='1';
 }});
}};
</script>"""


def documentation_results():
    ranking = load("final-ranking")
    audit = load("documentation-answers")
    modes = load("release-modes")
    if any(ranking[k] != audit[k] or modes[k] != audit[k] for k in ("code", "sha256", "prompts", "corpus")):
        raise ValueError("Incompatible documentation experiments")
    summary = audit["summary"]
    n = summary["questions"]
    if len(ranking["rows"]) != n or len(modes["rows"]) != n:
        raise ValueError("Question count changed")
    rows = []
    for key, name in (
        ("lexical", "Документация · по словам"),
        ("docs_fast", "Документация · быстрый с E5"),
        ("all_fast", "Всё · быстрый без Qwen"),
        ("all_hints", "Всё · быстрый с подсказками Qwen"),
        ("docs_hints", "Документация · быстрый с подсказками Qwen"),
        ("all_auto", "Всё · автовыбор с Qwen"),
        ("docs_auto", "Документация · автовыбор с Qwen"),
        ("baseline", "Документация · глубокий с Qwen"),
        ("learned", "Документация · глубокий с Qwen и CatBoost"),
    ):
        m = (modes if key in modes["metrics"] else ranking)["metrics"][key]
        recall = f"{100 * m['top5'] / n:.1f}".replace(".", ",")
        rows.append(f"<tr><td>{name}</td><td>{m['top1']}</td><td>{m['top5']}</td><td>{recall}%</td></tr>")
    return f"""
<h2>Поиск по документации Python и библиотек</h2>
<p>На {n} вопросах сравнили режимы поиска. Для каждого вопроса заранее выбрали нужный раздел.
Набор использовался при разборе ошибок. В столбцах показано, сколько раз раздел был первым или вошёл в пятёрку.
Глубокий поиск учитывал исходный вопрос и перевод Qwen, когда он был доступен.</p>
<div class="scroll"><table><thead><tr><th>Режим</th><th>Первое место</th><th>В пятёрке</th>
<th>Recall@5</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p>Отдельно проверили ответы Qwen3-4B с обычной сортировкой и сохранёнными подсказками для поиска.
По {n} запросам получили {summary["generated"]} объяснений.
Выдач только с цитатами — {summary["quotes_only"]}, без ответа — {summary["empty"]}.</p>
<p>В {summary["target_cited"]} объяснениях была ссылка на выбранный раздел. На дополнительных вопросах
без ответа сервис воздержался в {summary["negative_empty"]} случаях из {summary["negatives"]}.</p>
<p class="warn">Совпадение ссылки не гарантирует правильность объяснения.
Сверяйте выбранный метод, направление операции и параметры с документацией.</p>
"""


def render():
    retrieval, old, new, held = (
        load(name) for name in ("fusion", "qwen-baseline", "qwen-hybrid", "holdout-hybrid")
    )
    if (
        len({r["index"] for r in (retrieval, old, new, held)}) != 1
        or old["dataset_hash"] != new["dataset_hash"]
    ):
        raise ValueError("Incompatible reports")
    s = held["summary"]
    blocks = "".join(example(row) for row in held["cases"])
    for row, before in zip(new["cases"], old["cases"], strict=True):
        if row["question"] != before["question"]:
            raise ValueError("Unpaired cases")
    comparisons = "".join(example(row, before) for row, before in zip(new["cases"], old["cases"]))
    full, sample = (
        json.loads((DOCS / "reports" / f"{n}.json").read_text(encoding="utf-8"))
        for n in ("retrieval", "encoders")
    )
    if full["index"] != retrieval["index"]:
        raise ValueError("The reference corpus changed")
    return (
        HEAD
        + f"""
<header>TECHRAG &nbsp; / &nbsp; ЛОКАЛЬНЫЕ ЭКСПЕРИМЕНТЫ</header>
<h1>Как TechRAG ищет и отвечает</h1>
<a href="#qwen">Сравнение ответов Qwen3 по статьям ↓</a>
{documentation_results()}
{semantic_results(full["index"])}
{qwen_results()}
<h2>Сравнение методов поиска</h2>
<p>Выберите формулировку или тему, чтобы сравнить методы на одинаковых вопросах. Зелёным выделен лучший результат в столбце. На малых группах одно попадание сильно меняет процент.</p>
<h2>01 &nbsp; Поиск на 10 000 материалах</h2>
<p>250 запросов к 49 461 фрагменту. R@5 показывает, как часто нужная статья встречается среди первых пяти результатов. MRR и nDCG учитывают её место в выдаче.</p>
{comparison(full, METHODS, "Группа")}
<p>В строках MiniLM указано число кандидатов до сортировки. На вход подаётся до двух фрагментов одной статьи, после сортировки сохраняется по одному, кроме строки без удаления повторов.</p>
<details><summary>Разница Recall@5 и 95% интервалы · все 250 вопросов</summary>
<p>Парный бутстрэп по 125 статьям, 10 000 повторов. Обе формулировки остаются вместе. Если интервал включает ноль, уверенно говорить о выигрыше рано.</p>
{intervals()}</details>
{failures(full)}
<h2>02 &nbsp; Модели и размер фрагментов</h2>
<p>Отдельный эксперимент на 500 материалах, включая все 125 целевых статей. Через дробь указаны лимит и целевое перекрытие в токенах E5. Здесь оценивается только векторный поиск. С первой таблицей сравнивать нельзя.</p>
{comparison(sample, ENCODERS, "Группа", sample["chunks"])}
<h2>03 &nbsp; Генерация Qwen3 с гибридным поиском</h2>
<p>На отдельных статьях у {s["keyword_and_target"]} из {s["answerable"]} ответов совпали ключевые слова и ссылка.
Система воздержалась в {s["negatives"] - s["negative_answers"]} из {s["negatives"]} случаев без ответа.
Совпадение слов не гарантирует правильность, другая ссылка тоже может быть уместной.</p>
<label>Показать <select id="filter"><option value="">Все вопросы</option><option value="check">Проверить вручную</option>
<option value="unexpected">Лишние ответы</option><option value="refusal">Отказы</option>
<option value="match">Совпали слова и URL</option></select></label>
<h3>Контрольная выборка · 12 вопросов</h3>{blocks}
<h3>Разработка · 24 вопроса с двумя вариантами запроса к модели</h3>{comparisons}
<footer>Qwen3-4B Q4_K_M · Гибридный поиск · Локальная генерация. Время включает поиск и подготовку ответа.</footer>
<script>
const filter=document.getElementById('filter');
filter.onchange=()=>document.querySelectorAll('details[data-status]').forEach(el=>{{
 el.hidden=Boolean(filter.value)&&el.dataset.status!==filter.value;
}});
document.querySelectorAll('.compare').forEach(box=>{{
 const control=box.querySelector('select');
 control.onchange=()=>box.querySelectorAll('.panel').forEach((el,i)=>el.hidden=i!==control.selectedIndex);
}});
</script></main></body></html>"""
    )


HEAD = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TechRAG · Результаты экспериментов</title>
<style>
*{box-sizing:border-box}body{background:#0a0a0a;color:#ddd;margin:0;font:16px/1.6 system-ui,sans-serif}
main{max-width:970px;padding:36px 22px;margin:auto}h1,h2,h3,header,small,footer,select{font-family:Consolas,monospace}
header,h2,.pass{color:#48ed75}h1{line-height:1.2;font-size:clamp(24px,4vw,36px)}h2{font-size:21px;margin-top:34px}
h3{font-size:17px;margin:26px 0 12px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:22px}
section>div,article{background:#121212;padding:18px;border:1px solid #282828}section h3{margin-top:0}
.row{display:grid;grid-template-columns:8em 1fr 3em;gap:8px;align-items:center;font-size:15px}
.row b{text-align:right}meter{width:100%;height:20px;accent-color:#36d263}meter::-webkit-meter-bar{background:#303030;border:none}
meter::-webkit-meter-optimum-value{background:#36d263}select{font-size:15px;padding:8px;background:#151515;color:#fff;max-width:100%}
summary{cursor:pointer;padding:12px 0;border-top:1px solid #333}summary span{font-size:13px;margin-right:10px}
summary:hover,a{color:#37d9ff}.warn{color:#ffc071}article{overflow-wrap:anywhere}article p{margin:2px 0 15px}
small,footer{color:#aaa}footer{margin-top:42px;font-size:14px}blockquote{margin:8px 0 14px;padding-left:14px;border-left:2px solid #38da67;color:#ccc}
.scroll{overflow-x:auto;margin:14px 0 20px}table{width:100%;border-collapse:collapse;font:15px/1.5 Consolas,monospace;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #303030;white-space:nowrap}td:first-child,th:first-child{text-align:left}
th{color:#aaa}tbody tr:hover{background:#1b1b1b}li{margin:10px 0}main{overflow-wrap:anywhere}
</style><body><main>"""


if __name__ == "__main__":
    (DOCS / "quality.html").write_text(render(), encoding="utf-8", newline="\n")
