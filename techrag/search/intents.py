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
"""


def patterns():
    from techrag.search.russian import analyze

    for line in PATTERNS.strip().splitlines():
        names, *terms = line.split()
        yield names.split(","), [set(analyze(group).split()) for group in terms]
