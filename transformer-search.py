import sys
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from build_index import load_vectors

MODEL = "sentence-transformers/multi-qa-mpnet-base-cos-v1"
games = pd.read_parquet("data/games.parquet")
emb = load_vectors()  # fused description, tags and genres
model = SentenceTransformer(MODEL)

def search(query, k=10):
    q = model.encode_query(query, normalize_embeddings=True)
    scores = emb @ q  # weighted sum of the similarity of each field
    top = np.argsort(-scores)[:k]
    return games.iloc[top][["AppID", "Name"]].assign(score=scores[top])

print(search(sys.argv[1]))