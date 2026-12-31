"""Manual search with tfidf, the index is built by build_index

    uv run tfidf.py

"""

import joblib
import numpy as np
import re
from functools import lru_cache
from pathlib import Path
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from build_index import DATA

# the path of the TF-IDF index
INDEX_FILE = DATA / "index.joblib"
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
        # Combine "Name", "About the game", "Tags" and "Genres" into one document per game
        docs = df["Name"] + " " + df["About the game"] + " " + df["Tags"] + " " + df["Genres"]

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
        # pickle/joblib can cause problems when vectorizer with own preprocess gets imported by web app, so temporarely set params to default (check if applies to us)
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

# raises exception if index isnt built
@lru_cache(maxsize=1)
def get_engine():
    if not INDEX_FILE.exists():
        raise SystemExit("No TF-IDF index found - run build_index.py first")
    return SearchEngine.load()

# called in build_index.py
def build_tfidf(games):
    print(f"Building the TF-IDF index for {len(games)} games ...")
    engine = SearchEngine.train(games)
    engine.save()
    print(f"Saved to {INDEX_FILE}/  ({engine.index.shape[1]} terms)")
    print("Building the TF-IDF index completed")
    return engine

def search_tfidf(query, k=10):
    engine = get_engine()
    return engine.search(query, k)["AppID"].tolist()

# only run this file directly to test tfidf with prebuilt index
def main():
    engine = get_engine()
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


if __name__ == "__main__":
    main()
