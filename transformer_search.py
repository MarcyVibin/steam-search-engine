"""Transformer (SBERT) search. The vectors are built by build_index.py.
 
    Dont run this file on its own
"""

import numpy as np
import pandas as pd
import threading
from sentence_transformers import SentenceTransformer
from functools import lru_cache
from build_index import DATA, MODEL, WEIGHTS

model = SentenceTransformer(MODEL)
model_lock = threading.Lock()

# runs only once
# loads the index that was created by build_sbert
@lru_cache(maxsize=1)
def load_index():
    if not (DATA / "games.parquet").exists():
        raise SystemExit("No games found - run build_index.py first")

    games = pd.read_parquet(DATA / "games.parquet")
    embeddings = load_vectors()
    if len(games) != len(embeddings):
        raise SystemExit("games.parquet and the vectors don't match - run build_index.py again.")

    return games, embeddings


# Fuses the field vectors into one vector per game (weighted average)
def load_vectors(weights=WEIGHTS):
    total = weight_used = 0
    for field, weight in weights.items():
        vectors = np.load(DATA / f"vectors_{field}.npy")
        has_field = vectors.any(axis=1, keepdims=True).astype(np.float32)
        total = total + weight * vectors
        weight_used = weight_used + weight * has_field
    return total / np.maximum(weight_used, 1e-9)


def build_sbert(games):
    print(f"Encoding vectors on {model.device}")

    # split into fields, remove title from description
    fields = {
        "description": [
            text.replace(name, "This game") for name, text in zip(games["Name"], games["About the game"])
        ],
        "tags": games["Tags"].str.replace(",", ", ").tolist(),
        "genres": games["Genres"].str.replace(",", ", ").tolist(),
    }

    # encode 1 vector per field
    for field, texts in fields.items():
        vectors = model.encode_document(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)

        # nothing to compare with, load_vectors skips these
        empty = np.array([not text.strip() for text in texts])
        vectors[empty] = 0

        # save as file data/vectors_tags.npy
        np.save(DATA / f"vectors_{field}.npy", vectors)

    # save games
    games.to_parquet(DATA / "games.parquet")
    print("Encoding vectors completed")


def search_sbert(query, k=10):
    games, embeddings = load_index()
    with model_lock:
        q = model.encode_query(query, normalize_embeddings=True)
    scores = embeddings @ q  # weighted sum of the similarity of each field
    top = np.argsort(-scores)[:k]
    return games["AppID"].iloc[top].tolist()


if __name__ == "__main__":
    raise SystemExit("Don't run this file on its own")
