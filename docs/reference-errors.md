# Почему поиск пропустил 48 разделов документации

В первом замере TechRAG нашёл нужную ссылку среди первых пяти для 152 из 200 вопросов. В 40 случаях эталона не было даже среди первых 20 результатов. Ещё восемь ссылок оказались ниже пятого места. Даже идеальная сортировка прежней двадцатки дала бы максимум **80% Recall@5**.

После разбора ошибок все 200 вопросов используются для разработки. Новые результаты на них показывают эффект изменений на знакомых примерах. Для оценки на незнакомых вопросах потребуется отдельный набор.

## Как проверяли

1. Взяли [исходные вопросы](../benchmarks/reference_blind.json) без изменения эталонов. Для всех 200 вопросов подтвердили наличие нужного раздела в локальной базе из 83 254 разделов.
2. Повторили поиск в режиме «Документация» с E5 и сохранёнными подсказками Qwen. Все 200 позиций в пределах первой пятёрки совпали с [первоначальным отчётом](reports/reference-control.json). В [подробном отчёте](reports/reference-review.json) сохранены названия от модели, исправления запроса, первые пять ссылок и позиция эталона до 20-го места. Ответы на вопросы в этом эксперименте не генерировались.
3. Для каждого промаха проверили первую выдачу, сравнили предложенные имена с эталоном и разобрали работу фильтров и правил. Один пример мог содержать несколько проблем. Для подсчёта каждому вопросу назначена одна группа.
4. После изменений повторили тот же поиск с теми же подсказками и сохранили [новые позиции](reports/reference-routing.json). Метрики считаются по разным ссылкам в первых 20 фрагментах. Совпасть должны и библиотека, и идентификатор раздела. Если ответ можно получить другим способом, балл за него не добавляется.

## Что удалось исправить

| Метрика на 200 вопросах | Исходный поиск | После первых исправлений |
|---|---:|---:|
| Recall@1 | 95 (47,5%) | 103 (51,5%) |
| Recall@5 | 152 (76%) | 162 (81%) |
| Recall@10 | 157 (78,5%) | 169 (84,5%) |
| Эталон в первых 20 фрагментах | 160 (80%) | 176 (88%) |
| MRR@10 | 0,6058 | 0,6520 |
| NDCG@5 | 0,6432 | 0,6895 |
| Пустая выдача | 7 | 0 |

MRR@10 усредняет обратную позицию эталона в первой десятке. NDCG@5 снижает балл за каждую следующую позицию в пятёрке по логарифмической шкале. При отсутствии эталона в соответствующем диапазоне обе метрики дают ноль.

В первую пятёрку добавились вопросы **63, 75, 106, 108, 113, 118, 141, 168, 175 и 188**. Все 152 прежних попадания сохранились. На этих десяти запросах повторная проверка через `/ask` с живой Qwen в режиме уточнения тоже нашла нужные ссылки среди пяти результатов. В трёх случаях эталон занял вторую или третью позицию. Это важно для генерации, поскольку модель видит только часть выдачи.

- **Выбор источника.** Для преобразования данных между pandas и NumPy поиск теперь учитывает обе библиотеки. Пользовательские фильтры по-прежнему ограничивают выдачу. Название scikit-image распознаётся целиком.
- **Имена функций.** Если слово в вопросе совпало с именем из другой библиотеки, поиск продолжает проверять остальные варианты. Вызов конкретной функции по-прежнему имеет приоритет.
- **Поиск по смыслу.** Совпадение с общим правилом больше не отключает E5 для свободных формулировок. При разборе имён от Qwen учитываются и варианты после второго.
- **Опечатки.** До изменений автоматическая правка затронула 14 запросов, в том числе девять без размеченных опечаток. Например, «равные части» превратились в «разные части». После изменений остались пять правок, все пять в вопросах с опечатками. Ещё 15 запросов с опечатками прошли без правки.
- **Уверенность.** До изменений поиск не попал в пятёрку в 6 из 23 случаев с высокой уверенностью. Упоминание имени в русском вопросе без вызова функции теперь получает среднюю оценку. В высокой группе осталось только четыре вопроса. По ним рано судить о надёжности оценки.

## Где нужны дальнейшие изменения

Осталось 38 промахов. Из них 14 эталонов занимают места с 6-го по 20-е, а 24 по-прежнему отсутствуют. Даже при идеальной сортировке нынешней двадцатки потолок равен 88%. Для достижения 90% на этом наборе нужно вернуть как минимум ещё четыре раздела в список кандидатов и поднять все 18 в пятёрку, сохранив предыдущие попадания.

Приоритеты следующего эксперимента — расширение списка кандидатов, сравнение моделей на одинаковом корпусе и повторная оценка первых результатов с учётом условий вопроса. Например, в вопросе № 141 подходящая функция уже третья, но первая делает прямо противоположное — копирует данные. При проверке генерации нужно отдельно смотреть на фрагменты, которые попали в ответ.

## Все 48 промахов

Номер соответствует порядку в файле вопросов, начиная с единицы. Вопросы приведены с исходными опечатками. Прочерк означает отсутствие ссылки в первых 20 фрагментах, жирным выделены попадания в пятёрку. В каждом примере есть ссылка на эталонный раздел.

### Эталон ниже пятого места (8)

Нужный раздел участвовал в финальной выдаче. Здесь может помочь повторная оценка первых 20 ссылок.

| № | Вопрос и эталон | До → после | Что произошло в исходной выдаче |
|---:|---|:---:|---|
| 5 | Как удалить только началный префикс строки в питоне?<br>[`str.removeprefix`](https://docs.python.org/3.11/library/stdtypes.html#str.removeprefix) | 8 → 8 | Метод lstrip снимает набор символов, removeprefix удаляет целый префикс. |
| 18 | Свернуть последовательность в одно значение с помощью функции двух аргументов<br>[`functools.reduce`](https://docs.python.org/3.11/library/functools.html#functools.reduce) | 8 → 8 | По короткому имени reduce выше попал Polars. Автозамена также исказила «свернуть» до «вернуть». |
| 43 | Пять строк с самыми маленкими значениями столбца в pandas<br>[`pandas.DataFrame.nsmallest`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.nsmallest.html#pandas.DataFrame.nsmallest) | 8 → 8 | Qwen назвала nsmallest, но другие подсказки заняли первые места. Сортировка и head вместе тоже решают задачу. |
| 65 | Как вывести датафрейм в текстовом виде с ограничением количества строк?<br>[`pandas.DataFrame.to_string`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_string.html#pandas.DataFrame.to_string) | 17 → 17 | head возвращает часть строк. Для текстового представления с ограничением строк нужен параметр max_rows. |
| 72 | Разделить данные по квантилям на корзины примерно равного размера<br>[`pandas.qcut`](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html#pandas.qcut) | 9 → 9 | Подсказка DataFrame.qcut дала ссылку на pandas.qcut, но первой оказалась функция вычисления квантиля. |
| 92 | Проверить, совпадают ли два массива целиком с учётом погрешности в NumPy<br>[`numpy.allclose`](https://numpy.org/doc/2.5/reference/generated/numpy.allclose.html#numpy.allclose) | 9 → 9 | Вместо логической проверки с допуском найден тест, который при несовпадении выбрасывает исключение. |
| 150 | Как в torch сделать двумерный пулинг по максимуму?<br>[`torch.nn.MaxPool2d`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.MaxPool2d.html#torch.nn.MaxPool2d) | 13 → 13 | Первой найдена функциональная форма max_pool2d. Она тоже делает двумерный пулинг. В эталоне указан класс. |
| 186 | Увеличить маленький класс случайным копированием примеров в imblearn<br>[`imblearn.over_sampling.RandomOverSampler`](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.RandomOverSampler.html#imblearn.over_sampling.RandomOverSampler) | 20 → 20 | SMOTE создаёт синтетические объекты. В вопросе требовалось случайное копирование. |

### Пустая выдача (7)

Система сочла часть вопроса именем функции. После фильтрации не осталось ни одной ссылки. Проверка останавливалась до разбора подсказок.

| № | Вопрос и эталон | До → после | Что произошло в исходной выдаче |
|---:|---|:---:|---|
| 75 | Как загрузить все таблицы с HTML страницы в pandas?<br>[`pandas.read_html`](https://pandas.pydata.org/docs/reference/api/pandas.read_html.html#pandas.read_html) | — → **1** | HTML интерпретируется как веб-тема и отключает расширение запроса, хотя пользователь явно указал pandas. |
| 106 | Вычислить precision для положительного класса в sklearn<br>[`sklearn.metrics.precision_score`](https://scikit-learn.org/1.9/modules/generated/sklearn.metrics.precision_score.html#sklearn.metrics.precision_score) | — → **1** | Слово precision принято за имя из другого справочника. До проверки правильной подсказки Qwen поиск не дошёл. |
| 108 | Как посчитать MAE предсказаний регрессии в sklearn?<br>[`sklearn.metrics.mean_absolute_error`](https://scikit-learn.org/1.9/modules/generated/sklearn.metrics.mean_absolute_error.html#sklearn.metrics.mean_absolute_error) | — → **1** | Аббревиатура MAE вызвала тот же ранний выход. Qwen предложила точное имя. |
| 113 | Построить пары precision и recall в зависимости от порога sklearn<br>[`sklearn.metrics.precision_recall_curve`](https://scikit-learn.org/1.9/modules/generated/sklearn.metrics.precision_recall_curve.html#sklearn.metrics.precision_recall_curve) | — → **1** | Слова precision и recall приняты за имена. Правильная подсказка Qwen отброшена. |
| 175 | Как масштабировать изображение до заданного разрешения в scikit-image?<br>[`skimage.transform.resize`](https://scikit-image.org/docs/stable/api/skimage.transform.html#skimage.transform.resize) | — → **1** | По первой части scikit-image выбран scikit-learn, затем исключён правильный ответ Qwen. |
| 182 | Выводить метрики на каждой десятой итерации через callback LightGBM<br>[`lightgbm.log_evaluation`](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.log_evaluation.html#lightgbm.log_evaluation) | — → 11 | Слово callback принято за имя из другой библиотеки. Модель предложила early_stopping и не назвала нужный обработчик. |
| 188 | Какой объяснитель в SHAP использует метод Kernel SHAP?<br>[`shap.KernelExplainer`](https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html#shap.KernelExplainer) | — → **1** | Слово Kernel принято за имя из другого источника. В отдельном поиске E5 правильный раздел на первом месте. |

### Выбрана только одна библиотека (1)

Вопрос о преобразовании данных между двумя библиотеками. Система отфильтровала библиотеку исходного объекта.

| № | Вопрос и эталон | До → после | Что произошло в исходной выдаче |
|---:|---|:---:|---|
| 63 | Как получить массив NumPy из датафрейма pandas?<br>[`pandas.DataFrame.to_numpy`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_numpy.html#pandas.DataFrame.to_numpy) | — → **1** | Из двух явно названных библиотек оставлена только NumPy. Метод преобразования принадлежит pandas. Qwen нашла его, как и E5. |

### Название объекта принято за ответ (6)

Первым встал раздел с совпадением имени. Пользователь мог спрашивать об операции с этим объектом.

| № | Вопрос и эталон | До → после | Что произошло в исходной выдаче |
|---:|---|:---:|---|
| 39 | Разобрать URL на схему, хост и путь в стандартной библиотеке Python<br>[`urllib.parse.urlparse`](https://docs.python.org/3.11/library/urllib.parse.html#urllib.parse.urlparse) | — → 18 | URL принят за атрибут HTTPResponse. На втором месте urlsplit, который также выделяет схему, хост и путь. |
| 118 | Автоматически отбирать столбцы по типу для ColumnTransformer в sklearn<br>[`sklearn.compose.make_column_selector`](https://scikit-learn.org/1.9/modules/generated/sklearn.compose.make_column_selector.html#sklearn.compose.make_column_selector) | — → **2** | Найден сам ColumnTransformer. Требуется отдельный селектор столбцов. E5 ставит его первым. |
| 131 | Сравнить средние двух парных выборок t-тестом через SciPy<br>[`scipy.stats.ttest_rel`](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.stats.ttest_rel.html#scipy.stats.ttest_rel) | — → 13 | Буква t в названии теста принята за свойство транспонирования. Второй результат относится к независимым выборкам. |
| 135 | Стандартизовать значения относительно среднего и стандартного отклонения в scipy.stats<br>[`scipy.stats.zscore`](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.stats.zscore.html#scipy.stats.zscore) | — → — | Вопрос содержит путь к модулю. Поиск остановился на нём, хотя требовалась функция стандартизации. |
| 138 | Решить систему нелинейных уравнений в scipy.optimize<br>[`scipy.optimize.root`](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.optimize.root.html#scipy.optimize.root) | — → — | Вместо решателя уравнений получено описание всего модуля оптимизации. |
| 181 | Как запустить обучение бустера на Dataset в LightGBM?<br>[`lightgbm.train`](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.train.html#lightgbm.train) | — → — | Найден входной объект Dataset. Вопрос о функции, запускающей обучение. |

### Сработало общее правило (12)

Совпадение нескольких слов с правилом отключало E5. При этом правило могло пропустить важное условие.

| № | Вопрос и эталон | До → после | Что произошло в исходной выдаче |
|---:|---|:---:|---|
| 3 | Разрезать текст по первому двоеточию и сохранить сам разделитель как отдельную часть<br>[`str.partition`](https://docs.python.org/3.11/library/stdtypes.html#str.partition) | — → — | Обычный split теряет разделитель, хотя его просили сохранить. |
| 25 | Нужна временная папка в Python, которая сама удалится при выходе из контекста<br>[`tempfile.TemporaryDirectory`](https://docs.python.org/3.11/library/tempfile.html#tempfile.TemporaryDirectory) | — → — | Найдено удаление каталога. Требовалось создать каталог с автоматической очисткой при выходе из контекста. |
| 37 | С помощью какого декоратора в Python генерируются методы инициализации и сравнения по полям класса?<br>[`dataclasses.dataclass`](https://docs.python.org/3.11/library/dataclasses.html#dataclasses.dataclass) | — → 7 | В выдаче общее описание определения функций. Требовался декоратор класса. |
| 41 | Как в pandas оставить только столбцы, чьи названия подходят под регулярку?<br>[`pandas.DataFrame.filter`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.filter.html#pandas.DataFrame.filter) | — → — | Найдено переименование столбцов вместо отбора по регулярному выражению. |
| 48 | Заполнить пропуски предыдушим известным значением в pandas<br>[`pandas.DataFrame.ffill`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.ffill.html#pandas.DataFrame.ffill) | — → — | Общее заполнение пропусков не учитывает направление переноса значения. |
| 57 | Перенести уровень столбцов DataFrame в индекс строк<br>[`pandas.DataFrame.stack`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.stack.html#pandas.DataFrame.stack) | — → 10 | Найдено назначение индекса. Требовалось перенести уровень столбцов в строки. «Перенести» заменено на «перевести». |
| 83 | Развернуть массив в одномерный с копированием лишь при необходимости в NumPy<br>[`numpy.ravel`](https://numpy.org/doc/2.5/reference/generated/numpy.ravel.html#numpy.ravel) | — → — | Общее изменение формы не учитывает требование одномерности и копирования только при необходимости. |
| 85 | Добавить в заданную позицию массива NumPy ось размером один<br>[`numpy.expand_dims`](https://numpy.org/doc/2.5/reference/generated/numpy.expand_dims.html#numpy.expand_dims) | — → 16 | Найдено изменение формы массива. Добавить ось и вставить элемент — разные операции. |
| 116 | Как масштабировать признаки по медиане и межквартильному размаху в sklearn при выбросах?<br>[`sklearn.preprocessing.RobustScaler`](https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.RobustScaler.html#sklearn.preprocessing.RobustScaler) | — → — | Стандартное масштабирование проигнорировало требование использовать медиану и межквартильный размах. |
| 119 | Случайный подбор гиперпараметров с кросс-валидацей в sklearn<br>[`sklearn.model_selection.RandomizedSearchCV`](https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.RandomizedSearchCV.html#sklearn.model_selection.RandomizedSearchCV) | — → — | Совпадение по кросс-валидации вытеснило случайный поиск гиперпараметров. |
| 141 | Как создать PyTorch тензор без копирования памяти из ndarray?<br>[`torch.from_numpy`](https://docs.pytorch.org/docs/2.16/generated/torch.from_numpy.html#torch.from_numpy) | — → **3** | Первый результат копирует данные. Правильная ссылка первая у E5, но правило отключило E5. При разборе подсказки также отброшен третий вариант. |
| 168 | Лениво считать файл CSV в Polars<br>[`polars.scan_csv`](https://docs.polars.io/api/python/stable/reference/api/polars.scan_csv.html#polars.scan_csv) | — → **2** | Обычное чтение CSV не учитывает требование отложенной загрузки. |

### Остальные промахи (14)

Точного раздела нет в первой двадцатке. Встречаются близкие операции, альтернативные решения и ошибки в подсказках модели.

| № | Вопрос и эталон | До → после | Что произошло в исходной выдаче |
|---:|---|:---:|---|
| 4 | Как проверить, что в строке одни цифры?<br>[`str.isdigit`](https://docs.python.org/3.11/library/stdtypes.html#str.isdigit) | — → — | Метод для столбца pandas и проверка isnumeric не эквивалентны isdigit для строки Python. |
| 6 | Как посчитать непересекающиеся вхождения подстроки в Python?<br>[`str.count`](https://docs.python.org/3.11/library/stdtypes.html#str.count) | — → — | Итератор совпадений регулярного выражения не даёт готового числа вхождений подстроки. |
| 14 | Нужно пройти по нескольким итераторам подряд как по одному, без копирования<br>[`itertools.chain`](https://docs.python.org/3.11/library/itertools.html#itertools.chain) | — → — | На втором месте chain.from_iterable. Это рабочая альтернатива, если передать итераторы одной коллекцией. |
| 42 | Найти десять строк с максимальной выручкой в датафрейме<br>[`pandas.DataFrame.nlargest`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.nlargest.html#pandas.DataFrame.nlargest) | — → — | В выдаче есть sort_values и head. В сочетании они решают задачу, но прямого метода в пятёрке нет. |
| 76 | Создать в NumPy матрицу из единиц<br>[`numpy.ones`](https://numpy.org/doc/2.5/reference/generated/numpy.ones.html#numpy.ones) | — → — | На втором месте full, который создаёт тот же массив, если указать значение 1. |
| 107 | Как узнать полноту класификации в sklearn?<br>[`sklearn.metrics.recall_score`](https://scikit-learn.org/1.9/modules/generated/sklearn.metrics.recall_score.html#sklearn.metrics.recall_score) | — → — | Отчёт classification_report тоже содержит полноту. Эталон указывает на отдельную метрику. |
| 110 | В sklearn нужны значения TPR и FPR для разных порогов классификации<br>[`sklearn.metrics.roc_curve`](https://scikit-learn.org/1.9/modules/generated/sklearn.metrics.roc_curve.html#sklearn.metrics.roc_curve) | — → — | Вместо точек кривой для разных порогов найден способ посчитать площадь под ней. |
| 122 | Получить предсказания на каждом объекте вне обучающего фолда в sklearn<br>[`sklearn.model_selection.cross_val_predict`](https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.cross_val_predict.html#sklearn.model_selection.cross_val_predict) | — → — | Найдено разбиение на части. Требовались предсказания на отложенных наблюдениях. |
| 123 | Получить ошибки обучения и проверки при разных размерах выборки в sklearn<br>[`sklearn.model_selection.learning_curve`](https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.learning_curve.html#sklearn.model_selection.learning_curve) | — → — | Получена оценка при кросс-валидации без перебора размеров обучающей выборки. |
| 146 | Вставить единичное измерение в тензор по заданному индексу в PyTorch<br>[`torch.unsqueeze`](https://docs.pytorch.org/docs/2.16/generated/torch.unsqueeze.html#torch.unsqueeze) | — → — | Вместо добавления одной оси найдено общее изменение формы тензора. |
| 152 | Получить обучаемую таблицу эмбеддингов для индексов слов в PyTorch<br>[`torch.nn.Embedding`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Embedding.html#torch.nn.Embedding) | — → — | Найдено создание слоя из готовых весов. Вопрос о новой обучаемой таблице. |
| 156 | Добавить одну ось в сетку подграфиков с помощью pyplot<br>[`matplotlib.pyplot.subplot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplot.html#matplotlib.pyplot.subplot) | — → — | В выдаче есть Figure.add_subplot для объекта фигуры. Вопрос явно про pyplot. |
| 157 | Как нарисовать вертикальную столбчатую диаграмму через pyplot?<br>[`matplotlib.pyplot.bar`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.bar.html#matplotlib.pyplot.bar) | — → — | Перепутаны горизонтальные и вертикальные столбцы. |
| 184 | Прервать слабые испытания по медиане предыдущих запусков в Optuna<br>[`optuna.pruners.MedianPruner`](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.MedianPruner.html#optuna.pruners.MedianPruner) | — → — | Найден метод prune нужного класса. В эталоне сам класс с описанием правила и настройками. |

## Повторный запуск

Подготовьте [полный справочник и индекс имён E5](setup.md#поиск-по-смыслу-в-справочнике). Из корня проекта выполните команду.

```bash
uv run --locked python -m experiments.diagnose_reference
```

Команда сохраняет результат в `data/reference/review.json`. Поле `changes.gained` содержит номера новых попаданий, `changes.lost` — потерянных. Для повторного прогона используются только имена из сохранённых подсказок в исходном порядке. Вопросы сверяются по контрольной сумме. Эталоны и прежние позиции используются только при подсчёте метрик. Обновление документации или индекса может изменить результат.

Для отдельного прогона с заново полученными подсказками выполните `uv run --locked python -m experiments.control --qwen`. В этом случае результат может отличаться из-за изменений вывода модели.
