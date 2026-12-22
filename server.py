"""Step 2: the search server and the study website.

    uv run server.py      then open http://localhost:8000

Needs the files made by build_index.py. Study answers go to data/answers.db (SQLite).
"""
import json
import os
import sqlite3
import threading
import time
from contextlib import closing
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sentence_transformers import SentenceTransformer

from build_index import DATA, MODEL, ROOT, WEIGHTS, load_vectors
from tfidf import READY as TFIDF_READY, search_tfidf

games = pd.read_parquet(DATA / "games.parquet")
embeddings = load_vectors()  # one fused vector per game, see WEIGHTS in build_index.py
if len(games) != len(embeddings):
    raise SystemExit("games.parquet and the vectors don't match. Run build_index.py again.")
print("Field weights:", WEIGHTS, flush=True)
if not TFIDF_READY:
    print("TF-IDF is still a placeholder: its list is random and answers are saved as demo.", flush=True)
games_by_id = games.set_index("AppID", drop=False)
model = SentenceTransformer(MODEL, device="cpu")  # one short query at a time doesn't need a GPU
model_lock = threading.Lock()  # requests run in parallel threads, the model should not

ANSWERS = DATA / "answers.db"
with closing(sqlite3.connect(ANSWERS)) as db, db:
    db.execute("CREATE TABLE IF NOT EXISTS answers (id TEXT PRIMARY KEY, answer TEXT NOT NULL)")


def search(query, k):
    """The k games whose vectors point in the direction closest to the query's."""
    with model_lock:
        q = model.encode_query(query, normalize_embeddings=True, show_progress_bar=False)
    scores = embeddings @ q  # same as 0.7 * (description @ q) + 0.2 * (tags @ q) + ...
    best = np.argsort(-scores)[:k]
    return games.iloc[best]


def for_website(results):
    return [
        {
            "appid": int(game["AppID"]),
            "name": game["Name"],
            "image": game["Header image"],
            "tags": game["Tags"],
            "description": game["About the game"][:600],
        }
        for _, game in results.iterrows()
    ]


Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]
ShortText = Annotated[str, Field(max_length=64)]
System = Literal["tfidf", "sbert"]
GameList = Annotated[list[int], Field(max_length=40)]


class SearchRequest(BaseModel):
    query: Query
    k: int = Field(default=5, ge=1, le=20)


class Answer(BaseModel):
    """One finished comparison in the study. Leave out rows with demo = true when evaluating."""
    model_config = ConfigDict(extra="forbid")

    id: ShortText
    participant: ShortText
    round: int
    query_type: Literal["vibe", "feature"]
    query: Query
    k: int
    left_system: System
    right_system: System
    preference: System | Literal["tie"]
    tfidf_results: GameList
    sbert_results: GameList
    seconds: int
    saved_at: ShortText
    demo: bool


app = FastAPI(title="Steam game search")
# Lets the study page work when it is hosted on a different site than this server.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.get("/")
def website():
    return FileResponse(ROOT / "study" / "index.html")


@app.post("/search")
def search_games(request: SearchRequest):
    start = time.perf_counter()
    sbert = search(request.query, request.k)
    middle = time.perf_counter()
    tfidf = games_by_id.loc[search_tfidf(request.query, request.k)]
    end = time.perf_counter()
    print(f"SBERT took {(middle - start) * 1000:.0f} ms, TF-IDF {(end - middle) * 1000:.0f} ms", flush=True)
    return {"tfidf": for_website(tfidf), "sbert": for_website(sbert), "tfidf_ready": TFIDF_READY}


@app.post("/results", status_code=204)
def save_answer(answer: Answer):
    # The page resends after a lost connection, so the same id can arrive twice.
    with closing(sqlite3.connect(ANSWERS)) as db, db:
        db.execute("INSERT OR IGNORE INTO answers VALUES (?, ?)", (answer.id, json.dumps(answer.model_dump())))


if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
