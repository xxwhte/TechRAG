"""Short concept combinations for common tasks, matched after linguistic normalization.

Each line lists API names or section anchors and the concepts they require.
A vertical bar groups alternatives for one concept. Nothing here is inserted into the source text.
"""

PATTERNS = """
len length list|string|dictionary|tuple
len count element
sorted,list.sort sort list
list.sort sort list месте
sorted sort list new
more-on-lists add list
reversed reverse list
list-comprehensions generator list
list-comprehensions comprehension list
common-sequence-operations last element list
enumerate index iterate
enumerate index loop
zip parallel list
zip iterate list одновременно
zip iterate list loop
itertools.chain iterator chain
itertools.chain iterator concatenate
zipfile.ZipFile.extractall,shutil.unpack_archive archive extract
shutil.make_archive create archive
type type check
isinstance instance class|type
set unique list
set list duplicate
dict.get dictionary key default
dict.keys dictionary key list
dict.values dictionary value list
str.split split string
str.join join string
str.replace replace string
str.strip remove space
str.upper upper case
str.lower lower case
str.find find substring
str.startswith string начинается
str.endswith string заканчивается
int string integer
float string float
re.findall regex find
re.sub regex replace
re.sub regex replace find
regular-expression-syntax regex синтаксис
json.loads json string
json.loads json deserialize
json.dumps json serialize
json.dumps json dictionary write
json.dumps json dictionary serialize
json.load json file read
json.dump json file write
pathlib.Path.read_text read file
io.IOBase.readlines read file line
open открыть file
pathlib.Path.write_text write file
pathlib.Path.mkdir create directory
pathlib.Path.exists exists file|directory|path
pathlib.Path.iterdir list file directory
pathlib.Path.rglob recursive find file
os.remove remove file
os.getenv environment value
os.environ environment переменн
shutil.copy copy file
shutil.rmtree remove directory
tempfile.TemporaryDirectory temporary directory
tempfile.TemporaryDirectory temporary directory context|remove
tempfile.NamedTemporaryFile temporary file
subprocess.run run command
time.sleep приостановить run
datetime.datetime.now текущий time
datetime.date.today текущий date
datetime.date.today today date
datetime.datetime.strptime string date
datetime.datetime.strftime date format
datetime.timedelta разница date
random.choice random element
random.randint random integer
random.shuffle перемешать list
random.sample random sample
collections.Counter count element частота
functools.lru_cache cache function
functools.lru_cache cache результат
asyncio.gather parallel coroutine
asyncio.gather parallel coroutine run
asyncio.run run coroutine
threading.Thread create thread
creating-virtual-environments virtual environment
managing-packages-with-pip install package
handling-exceptions handling exception
the-raise-statement вызвать exception
the-with-statement manager context
contextlib.contextmanager create manager context
function-annotations annotation type
inheritance inheritance class
generators generator
function-definitions decorator
dataclasses.dataclass decorator class field|initialization
pandas.read_csv csv read
pandas.read_excel excel read
pandas.read_sql sql read
pandas.read_json json read
pandas.read_parquet parquet read
pandas.DataFrame.to_csv csv write
pandas.DataFrame.to_excel excel write
pandas.DataFrame.to_json json write
pandas.DataFrame.to_sql sql write
pandas.DataFrame.to_parquet parquet write
pandas.DataFrame.drop_duplicates remove duplicate
pandas.DataFrame.drop_duplicates remove duplicate column
pandas.DataFrame.duplicated find duplicate
pandas.DataFrame.dropna remove missing
pandas.DataFrame.dropna remove missing column
pandas.DataFrame.fillna fill|replace missing
pandas.DataFrame.isna find missing
pandas.DataFrame.drop remove column
pandas.DataFrame.rename rename column
pandas.DataFrame.filter column name|label regex
pandas.DataFrame.filter column filter name|label
pandas.DataFrame.nlargest row max dataframe|pandas
pandas.DataFrame.nsmallest row min dataframe|pandas
pandas.DataFrame.to_string display dataframe limit
pandas.DataFrame.groupby group column|dataframe|данные
pandas.DataFrame.agg aggregate function
pandas.DataFrame.sort_values sort column|dataframe
pandas.DataFrame.sort_index sort index
pandas.DataFrame.set_index index column
pandas.DataFrame.reset_index index reset
pandas.DataFrame.loc select label
pandas.DataFrame.iloc select position
pandas.DataFrame.head first string
pandas.DataFrame.tail last string
pandas.DataFrame.shape count column
pandas.DataFrame.apply apply function
pandas.DataFrame.transpose transpose dataframe
pandas.DataFrame.describe statistics dataframe
pandas.DataFrame.corr correlation column
pandas.DataFrame.sample random string
pandas.DataFrame.astype convert type
pandas.DataFrame.query filter условие
pandas.DataFrame.rolling rolling mean
pandas.Series.value_counts count unique
pandas.Series.unique unique value
pandas.Series.nunique,pandas.DataFrame.nunique count unique column
pandas.to_datetime convert date
pandas.to_datetime convert date column
pandas.to_numeric convert number
pandas.pivot_table pivot dataframe
pandas.merge,pandas.DataFrame.merge merge dataframe
pandas.merge,pandas.DataFrame.merge merge key
pandas.concat join dataframe вертикально|подряд
pandas.concat join dataframe склеить
pandas.concat join dataframe string
pandas.melt широкий длинный
pandas.get_dummies категориальный бинарный
pandas.cut разбить интервал
pandas.date_range range date
pandas.DataFrame.mean mean column
pandas.DataFrame.sum sum column
pandas.DataFrame.median median column
pandas.DataFrame.plot plot dataframe
datetime.datetime.strptime string date format
threading.Thread,concurrent.futures.ThreadPoolExecutor thread function run
time.sleep sleep seconds|run
dict.update merge dictionary
pandas.DataFrame.head first row dataframe
pandas.DataFrame.dropna remove missing row
pandas.get_dummies categorical binary
pandas.DataFrame.memory_usage memory dataframe
numpy.array create array
numpy.reshape reshape shape array
numpy.reshape shape array
numpy.zeros zero array|matrix
numpy.ones ones array|matrix
numpy.eye identity matrix
numpy.expand_dims axis add array|numpy
numpy.squeeze axis remove array|numpy
numpy.allclose array equal|check tolerance
numpy.array_equal array equal
numpy.arange array шаг
numpy.linspace uniform interval
numpy.linalg.svd singular decomposition
numpy.isnan nan array
numpy.mean mean array|numpy|np
numpy.median median array|numpy|np
numpy.std deviation array|numpy|np
numpy.sum sum array|numpy|np
numpy.concatenate concatenate array
numpy.matmul multiply matrix
numpy.linalg.inv inverse matrix
numpy.dot скалярное multiply
numpy.unique unique array
numpy.transpose transpose matrix|array
numpy.random.default_rng generator random
scipy.stats.ttest_ind независимый|независимых sample
scipy.stats.pearsonr correlation пирсона
scipy.stats.spearmanr correlation спирмена
scipy.optimize.minimize minimize function
scipy.optimize.root equation система|систему|nonlinear
scipy.stats.zscore standardize deviation|mean
scipy.integrate.quad integrate function|scipy
scipy.signal.find_peaks peak signal
scipy.spatial.distance.cosine cosine distance
scipy.stats.shapiro шапиро
scipy.stats.mannwhitneyu манна уитни
sklearn.model_selection.train_test_split train test
sklearn.model_selection.train_test_split split sample
sklearn.model_selection.train_test_split split train test
sklearn.model_selection.cross_val_score cross validation
sklearn.model_selection.cross_val_score кроссвалидация
sklearn.model_selection.StratifiedKFold stratified fold
sklearn.model_selection.StratifiedKFold stratified fold class split
sklearn.feature_extraction.text.TfidfVectorizer tf idf
sklearn.neighbors.KNeighborsClassifier neighbors classifier
sklearn.metrics.roc_auc_score roc area|auc
sklearn.metrics.roc_curve tpr fpr
sklearn.metrics.recall_score recall classifier|sklearn|метрика
sklearn.model_selection.cross_val_predict predict fold|validation
sklearn.model_selection.GridSearchCV grid hyperparameter
sklearn.preprocessing.StandardScaler scale feature|данные|sklearn
sklearn.preprocessing.StandardScaler mean variance feature
sklearn.preprocessing.StandardScaler unit variance feature
sklearn.preprocessing.StandardScaler zero mean variance
sklearn.pipeline.Pipeline leakage cross validation
sklearn.pipeline.Pipeline leakage preprocessing|scale
sklearn.pipeline.Pipeline pipeline train
sklearn.model_selection.GridSearchCV grid parameter model
sklearn.model_selection.train_test_split split stratified class
sklearn.preprocessing.OneHotEncoder binary categorical feature
numpy.reshape convert array dataframe
numpy.reshape convert array matrix
pandas.DataFrame.groupby,pandas.api.typing.SeriesGroupBy.transform,pandas.DataFrame.fillna fill missing group median|mean
sklearn.preprocessing.MinMaxScaler scale интервал|диапазон
sklearn.preprocessing.OneHotEncoder категориальный feature
sklearn.impute.SimpleImputer fill missing feature|sklearn
sklearn.linear_model.LinearRegression linear regression
sklearn.linear_model.LogisticRegression logistic regression
sklearn.ensemble.RandomForestClassifier random forest
sklearn.ensemble.RandomForestRegressor random forest regression
sklearn.decomposition.PCA reduce shape
sklearn.decomposition.PCA главных component
sklearn.cluster.KMeans cluster kmeans|средних
sklearn.metrics.confusion_matrix matrix confusion
sklearn.metrics.f1_score f1
sklearn.metrics.f1_score f1 classification
sklearn.metrics.accuracy_score accuracy|точность classification
sklearn.metrics.classification_report report classification
sklearn.metrics.mean_squared_error среднеквадратичная confusion
sklearn.pipeline.Pipeline конвейер|пайплайн
torch.tensor create tensor
torch.manual_seed seed torch|pytorch
torch.cat concatenate tensor
torch.stack tensor новая|новой ось|оси
torch.unsqueeze tensor add axis
torch.squeeze tensor remove axis
torch.nn.Embedding embedding index|word|layer
torch.nn.MaxPool2d pooling max двумерный|2d
torch.nn.AvgPool2d pooling mean двумерный|2d
torch.utils.data.DataLoader batch
torch.nn.Linear layer linear
torch.nn.Conv2d слой|слоя|layer сверточный|свертка
torch.nn.CrossEntropyLoss entropy
torch.nn.MSELoss loss среднеквадратичная
torch.no_grad gradient отключить|выключить|без
torch.save save model|tensor
torch.load load model|tensor
torchvision.models.resnet50 resnet50
xgboost.XGBClassifier xgboost|xgb classifier
xgboost.XGBRegressor xgboost|xgb regression
lightgbm.LGBMClassifier lightgbm|lgbm|lgb classifier
lightgbm.LGBMRegressor lightgbm|lgbm|lgb regression
lightgbm.train,xgboost.train train booster|dataset
lightgbm.log_evaluation metric log|display callback
lightgbm.early_stopping ранняя|раннюю stop
lightgbm.early_stopping lightgbm|lgbm|lgb stop train
lightgbm.early_stopping stop train plateau
optuna.create_study optuna|оптуна optimization|hyperparameter|исследование
imblearn.over_sampling.SMOTE imbalanced класс|классов
shap.TreeExplainer shap tree
statsmodels.tsa.arima.model.ARIMA series прогноз|прогнозировать
statsmodels.tsa.stattools.adfuller стационарность series
statsmodels.tsa.stattools.adfuller unit root series
matplotlib.pyplot.plot линейный|linear plot
matplotlib.pyplot.savefig save plot
matplotlib.pyplot.legend legend
matplotlib.pyplot.subplot grid axis add
matplotlib.pyplot.bar,seaborn.barplot,plotly.express.bar bar plot
matplotlib.pyplot.barh bar plot horizontal
seaborn.violinplot,matplotlib.pyplot.violinplot violin plot
matplotlib.pyplot.boxplot,seaborn.boxplot boxplot
matplotlib.pyplot.hist,seaborn.histplot,plotly.express.histogram histogram
matplotlib.pyplot.scatter,seaborn.scatterplot,plotly.express.scatter scatter
seaborn.heatmap heatmap карта|карту|correlation
seaborn.pairplot попарные plot
polars.read_csv polars|pl csv read
polars.DataFrame.filter polars|pl filter
polars.DataFrame.group_by polars|pl group
polars.DataFrame.join polars|pl merge
pyarrow.parquet.read_table pyarrow|pa|arrow parquet read
common-usage joblib parallel
use-case joblib cache
networkx.algorithms.shortest_paths.generic.shortest_path кратчайший|короткий path|graph
nltk.tokenize.word_tokenize tokenize|split word
nltk.tokenize.sent_tokenize sentence nltk|split|tokenize
gensim.models.word2vec.Word2Vec вектор|векторы|эмбеддинги word
skimage.filters.gaussian гаусса|гауссово image
skimage.color.rgb2gray grayscale image
skimage.color.rgb2gray grayscale color
skimage.color.rgb2gray color remove image
"""


def patterns():
    from techrag.search.russian import analyze

    for line in PATTERNS.strip().splitlines():
        names, *terms = line.split()
        yield names.split(","), [set(analyze(group).split()) for group in terms]
