"""The search server and the study website.

    uv run server.py      then open http://localhost:8000

Needs the files made by build_index.py. Study answers go to data/answers.db
"""

import json
import os
import sqlite3
import time
from contextlib import closing
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from build_index import DATA, ROOT, WEIGHTS
from tfidf import get_engine, search_tfidf
from transformer_search import load_index, search_sbert

ANSWERS = DATA / "answers.db"


# Startup

def startup():

    # tfidf and transformer must have the same game dict
    games, _ = load_index()
    if (get_engine().meta["AppID"].tolist() != games["AppID"].tolist()):
        raise SystemExit("TF-IDF index and games.parquet dont match - run build_index.py")

    # create answers db
    with closing(sqlite3.connect(ANSWERS)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS answers (id TEXT PRIMARY KEY, answer TEXT NOT NULL)")

    print(f"{len(games)} games loaded. Field weights: {WEIGHTS}")
    return games.set_index("AppID", drop=False)

games_by_id = startup()

app = FastAPI(title="Steam game search")
# Lets the study page work when it is hosted on a different site than this server.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


# Search

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]

def for_website(appids):
    return [
        {
            "appid": int(game["AppID"]),
            "name": game["Name"],
            "image": game["Header image"],
            "tags": game["Tags"],
            "description": game["About the game"][:600],
        }
        for _, game in games_by_id.loc[appids].iterrows()
    ]

class SearchRequest(BaseModel):
    query: Query
    k: int = Field(default=5, ge=1, le=20)


# Study answers

ShortText = Annotated[str, Field(max_length=64)]
System = Literal["tfidf", "sbert"]
GameList = Annotated[list[int], Field(max_length=40)]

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


# Web API

@app.get("/")
def website():
    return FileResponse(ROOT / "study" / "index.html")


@app.post("/search")
def search_games(request: SearchRequest):
    start = time.perf_counter()
    sbert = search_sbert(request.query, request.k)
    middle = time.perf_counter()
    tfidf = search_tfidf(request.query, request.k)
    end = time.perf_counter()
    print(f"SBERT took {(middle - start) * 1000:.0f} ms, TF-IDF {(end - middle) * 1000:.0f} ms", flush=True)
    return {"tfidf": for_website(tfidf), "sbert": for_website(sbert), "tfidf_ready": True} # TODO: was soll tfidf_ready sein?


@app.post("/results", status_code=204)
def save_answer(answer: Answer):
    # The page resends after a lost connection, so the same id can arrive twice.
    with closing(sqlite3.connect(ANSWERS)) as db, db:
        db.execute("INSERT OR IGNORE INTO answers VALUES (?, ?)", (answer.id, json.dumps(answer.model_dump())))


if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
