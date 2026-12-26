"""Official documentation roots, import scope and common Python import aliases."""

from dataclasses import dataclass


def installed_manuals(root):
    """Choose one installed snapshot. The larger builds already include Python and pandas."""
    for name in ("full.sqlite", "ml.sqlite", "manuals.sqlite"):
        path = root / "reference" / name
        if path.is_file():
            return path
    return None


@dataclass(frozen=True)
class Manual:
    label: str
    base: str
    aliases: str = ""
    pages: str = ""
    archive: str = ""
    minimum: int = 1


CORE = ("python", "pandas")
MANUALS = {
    "python": Manual("Python", "https://docs.python.org/3.11/", minimum=400),
    "pandas": Manual("pandas", "https://pandas.pydata.org/docs/", "pd df dataframe series", minimum=1400),
    "numpy": Manual(
        "NumPy",
        "https://numpy.org/doc/2.5/",
        "np нампай нумпай",
        archive="https://numpy.org/doc/2.5/numpy-html.zip",
        minimum=2000,
    ),
    "scipy": Manual(
        "SciPy",
        "https://docs.scipy.org/doc/scipy-1.18.0/",
        "сайпай",
        archive="https://docs.scipy.org/doc/scipy-1.18.0/scipy-html-1.18.0.zip",
        minimum=4000,
    ),
    "sklearn": Manual(
        "scikit-learn",
        "https://scikit-learn.org/1.9/",
        "scikit склерн",
        archive="https://raw.githubusercontent.com/scikit-learn/scikit-learn.github.io/main/1.9/_downloads/scikit-learn-docs.zip",
        minimum=800,
    ),
    "torch": Manual(
        "PyTorch",
        "https://docs.pytorch.org/docs/2.16/",
        "pytorch торч пайторч",
        """utils/data autograd generated/torch.tensor generated/torch.cat generated/torch.stack
        generated/torch.save generated/torch.load generated/torch.no_grad generated/torch.manual_seed
        generated/torch.nn.Module generated/torch.nn.Linear generated/torch.nn.Conv2d
        generated/torch.nn.CrossEntropyLoss generated/torch.nn.MSELoss generated/torch.nn.Dropout
        generated/torch.optim.Adam generated/torch.optim.AdamW generated/torch.optim.SGD""",
    ),
    "torchvision": Manual(
        "Torchvision",
        "https://docs.pytorch.org/vision/stable/",
        "",
        "transforms datasets models models/generated/torchvision.models.resnet50",
    ),
    "xgboost": Manual(
        "XGBoost",
        "https://xgboost.readthedocs.io/en/stable/",
        "xgb",
        "python/python_api python/sklearn_estimator parameter tutorials/param_tuning",
    ),
    "lightgbm": Manual(
        "LightGBM",
        "https://lightgbm.readthedocs.io/en/stable/",
        "lgb lgbm",
        """Parameters Parameters-Tuning pythonapi/lightgbm.train pythonapi/lightgbm.cv
        pythonapi/lightgbm.LGBMClassifier pythonapi/lightgbm.LGBMRegressor
        pythonapi/lightgbm.Dataset pythonapi/lightgbm.early_stopping""",
    ),
    "optuna": Manual(
        "Optuna",
        "https://optuna.readthedocs.io/en/stable/",
        "оптуна",
        """reference/generated/optuna.create_study reference/generated/optuna.study.Study
        reference/generated/optuna.trial.Trial reference/samplers/generated/optuna.samplers.TPESampler
        reference/generated/optuna.load_study""",
    ),
    "imblearn": Manual(
        "imbalanced-learn",
        "https://imbalanced-learn.org/stable/",
        "imbalanced",
        """references/generated/imblearn.over_sampling.SMOTE references/generated/imblearn.over_sampling.RandomOverSampler
        references/generated/imblearn.under_sampling.RandomUnderSampler references/generated/imblearn.pipeline.Pipeline""",
    ),
    "shap": Manual(
        "SHAP",
        "https://shap.readthedocs.io/en/latest/",
        "",
        "generated/shap.Explainer generated/shap.TreeExplainer generated/shap.plots.beeswarm generated/shap.plots.waterfall",
    ),
    "statsmodels": Manual(
        "statsmodels",
        "https://www.statsmodels.org/stable/",
        "sm",
        """generated/statsmodels.regression.linear_model.OLS generated/statsmodels.discrete.discrete_model.Logit
        generated/statsmodels.tsa.arima.model.ARIMA generated/statsmodels.tsa.stattools.adfuller
        generated/statsmodels.tsa.seasonal.seasonal_decompose generated/statsmodels.stats.outliers_influence.variance_inflation_factor""",
    ),
    "matplotlib": Manual(
        "Matplotlib",
        "https://matplotlib.org/stable/",
        "plt mpl pyplot матплотлиб",
        " ".join(
            "api/_as_gen/matplotlib.pyplot." + s
            for s in "plot scatter hist bar boxplot imshow subplots savefig legend title xlabel ylabel figure show".split()
        ),
    ),
    "seaborn": Manual(
        "seaborn",
        "https://seaborn.pydata.org/",
        "sns сиборн",
        " ".join(
            "generated/seaborn." + s
            for s in "heatmap scatterplot lineplot boxplot pairplot histplot barplot countplot violinplot displot catplot".split()
        ),
    ),
    "plotly": Manual(
        "Plotly",
        "https://plotly.com/python-api-reference/",
        "px",
        " ".join(
            "generated/plotly.express." + s for s in "scatter line bar histogram box imshow pie".split()
        ),
    ),
    "polars": Manual(
        "Polars",
        "https://docs.polars.io/api/python/stable/",
        "pl поларс",
        """reference/api/polars.read_csv reference/api/polars.scan_csv reference/api/polars.read_parquet
        reference/dataframe/api/polars.DataFrame.filter reference/dataframe/api/polars.DataFrame.group_by
        reference/dataframe/api/polars.DataFrame.select reference/dataframe/api/polars.DataFrame.join
        reference/dataframe/api/polars.DataFrame.with_columns reference/lazyframe/api/polars.LazyFrame.collect""",
    ),
    "pyarrow": Manual(
        "PyArrow",
        "https://arrow.apache.org/docs/python/",
        "pa arrow",
        "parquet/parquet pandas csv json dataset generated/pyarrow.Table generated/pyarrow.parquet.read_table",
    ),
    "joblib": Manual(
        "joblib", "https://joblib.readthedocs.io/en/stable/", "", "user_guide/parallel user_guide/memory"
    ),
    "networkx": Manual(
        "NetworkX",
        "https://networkx.org/documentation/stable/",
        "nx",
        """tutorial reference/classes/graph reference/algorithms/generated/networkx.algorithms.shortest_paths.generic.shortest_path
        reference/algorithms/generated/networkx.algorithms.link_analysis.pagerank_alg.pagerank""",
    ),
    "nltk": Manual(
        "NLTK",
        "https://www.nltk.org/",
        "",
        "api/nltk.tokenize api/nltk.stem.snowball api/nltk.util api/nltk.metrics.scores",
    ),
    "gensim": Manual(
        "Gensim",
        "https://radimrehurek.com/gensim/",
        "",
        "models/word2vec models/doc2vec models/ldamodel models/fasttext corpora/dictionary",
    ),
    "skimage": Manual(
        "scikit-image",
        "https://scikit-image.org/docs/stable/",
        "",
        "api/skimage.filters api/skimage.transform api/skimage.color api/skimage.io api/skimage.feature",
    ),
}
BASE = {key: manual.base for key, manual in MANUALS.items()}
