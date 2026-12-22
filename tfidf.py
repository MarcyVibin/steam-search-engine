# pip install pandas numpy scikit-learn nltk duckdb pyarrow
# Imports
import joblib
import duckdb
import pyarrow
import numpy as np
import pandas as pd
import re
import sys
from functools import lru_cache
from pathlib import Path
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


# Settings
DATA_DIR = Path("steam_search_data")         # everything is stored here
RAW_FILE = DATA_DIR / "raw_games.parquet"    # the downloaded rows (3 columns)
INDEX_FILE = DATA_DIR / "index.joblib"       # the trained TF-IDF index
HF_TOKEN = "your token here"
DL_LIMIT = 1000

# Text preprocessing: lowercase -> tokenize -> stop-word removal -> stemming
TOKEN_RE = re.compile(r"[a-z0-9]+")
_stemmer = SnowballStemmer("english")

# speed up to cache same words
@lru_cache(maxsize=None)
def _stem(word):
    return _stemmer.stem(word)


def preprocess(text):
    return [_stem(t) for t in TOKEN_RE.findall(text.lower())
            if t not in ENGLISH_STOP_WORDS]


# Data downloading: n top rows by "Peak CCU", queried remotely (no full download needed)
def load_data(top_n=DL_LIMIT, token=None):
    con = duckdb.connect()
    if token:
        try:
            safe = token.replace("'", "''")
            #todo put line here for login without secred
        except duckdb.Error as err:
            print(f"Warning: could not register the Hugging Face token ({err}).")

    limit = "" if top_n is None else f"LIMIT {int(top_n)}"
    df = con.sql(f"""
        SELECT AppID, Name, "About the game"
        FROM 'hf://datasets/FronkonGames/steam-games-dataset@~parquet/default/train/*.parquet'
        ORDER BY "Peak CCU" DESC
        {limit}
    """).df()
    if df.empty: print("Warning: No games downloaded")
    return df.dropna(subset=["Name", "About the game"], how="all").reset_index(drop=True)


# TF-IDF SearchEngine. train() computes it, save()/load() persist it, search() queries it.
# currently "name" & "about the game" are used for training
class SearchEngine:
    def __init__(self, vectorizer, index, meta):
        self.vectorizer = vectorizer  # fitted TfidfVectorizer (vocabulary + idf)
        self.index = index            # inverted index (CSC matrix): per term, the postings list (doc ids + weights)
        self.meta = meta              # additional information (not necesseraly trained), DataFrame with AppID, Name (row i = document i)

    # the "training" (done once)
    # partialy taken from https://www.geeksforgeeks.org/nlp/how-to-store-a-tfidfvectorizer-for-future-use-in-scikit-learn/
    @classmethod
    def train(cls, df):
        # Combine "Name" and "About the game" into one document per game
        docs = df["Name"].fillna("") + " " + df["About the game"].fillna("")

        # sublinear_tf=True : tf weight = 1 + ln(tf)   (log normalization)
        # idf (smoothed) default : ln((1 + N) / (1 + df)) + 1
        # norm="l2" : dot product == cosine similarity
        vectorizer = TfidfVectorizer(analyzer=preprocess, sublinear_tf=True,
                                     norm="l2", dtype=np.float32)
        doc_term = vectorizer.fit_transform(docs)  # rows = documents
        meta = df[["AppID", "Name"]].reset_index(drop=True)
        # CSC layout = inverted index (for every term column: doc ids + weights)
        return cls(vectorizer, doc_term.tocsc(), meta)

    # save / load
    def save(self, path=INDEX_FILE):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # pickle/joblib can cause problems when vectorizer with own preprocess gets imported by web app, so temporarely set params to default (todo check if applies to us)
        self.vectorizer.set_params(analyzer="word")
        try:
            joblib.dump({"vectorizer": self.vectorizer, "index": self.index,
                         "meta": self.meta}, path, compress=3)
        finally:
            self.vectorizer.set_params(analyzer=preprocess)

    @classmethod
    def load(cls, path=INDEX_FILE):
        data = joblib.load(path)
        data["vectorizer"].set_params(analyzer=preprocess)
        return cls(data["vectorizer"], data["index"], data["meta"])

    # querying
    def search(self, query, k=10):
        # Query goes through the same pipeline and weighting as the documents
        q = self.vectorizer.transform([query])
        n_docs = self.index.shape[0]
        scores = np.zeros(n_docs, dtype=np.float32)

        # Term-at-a-time evaluation: only the postings of the query terms are touched
        ptr, ids, weights = self.index.indptr, self.index.indices, self.index.data
        for term, q_weight in zip(q.indices, q.data):
            start, end = ptr[term], ptr[term + 1]
            scores[ids[start:end]] += q_weight * weights[start:end]

        k = min(k, n_docs)
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(scores[top])[::-1]]   # best first
        top = top[scores[top] > 0]                 # drop documents with no match
        result = self.meta.iloc[top].copy()
        result["score"] = scores[top]
        return result



#download + build the TF-IDF index + save everything locally (once)
#redownload=True fetches the online data again, else only rebuilds index.
def build(top_n=DL_LIMIT, token=HF_TOKEN, redownload=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if redownload or not RAW_FILE.exists():
        print(f"Downloading the top {top_n} games by Peak CCU ...")
        df = load_data(top_n=top_n, token=token)
        df.to_parquet(RAW_FILE)
    else:
        print(f"Using the data already saved in {RAW_FILE}")
        df = pd.read_parquet(RAW_FILE)

    print(f"Building the TF-IDF index for {len(df)} games ...")
    engine = SearchEngine.train(df)
    engine.save()
    print(f"Saved to {DATA_DIR}/  ({engine.index.shape[1]} terms)")
    return engine


#load the saved index (or creates new one) and answer queries
def main():
    if not INDEX_FILE.exists():
        print("No local index found - building it once ...")
        build()
    engine = SearchEngine.load()
    print(f"Loaded index: {engine.index.shape[0]} games, {engine.index.shape[1]} terms.")

    while True:
        query = input("\nSearch (empty line to quit): ").strip()
        if not query:
            break
        results = engine.search(query)
        if results.empty:
            print("No results.")
            continue
        for rank, row in enumerate(results.itertuples(), start=1):
            print(f"{rank:>2}. {row.Name}  https://store.steampowered.com/app/{row.AppID}  score={row.score:.3f}")

"""
if __name__ == "__main__":
    if "build" in sys.argv[1:]:
        build(redownload="--redownload" in sys.argv)
    else:
        main()
"""


# ---------- Connection to the study: server.py imports READY and search_tfidf ----------
from build_index import DATA

READY = True  # False: the page shows a test notice and answers are saved with demo = true

# Same games as SBERT, so the comparison is fair. build() and load_data() are not used here.
engine = SearchEngine.train(pd.read_parquet(DATA / "games.parquet"))


def search_tfidf(query, k):
    """Return the AppIDs of the k best games, best first. Fewer if fewer games match."""
    return engine.search(query, k)["AppID"].tolist()
