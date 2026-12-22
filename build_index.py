"""Builds everything the server needs

    uv run --env-file .env build_index.py

Writes these files:
    data/games.parquet          (for sbert)
    data/vectors_<field>.npy    (for sbert, one per field so that weights can be adjusted without rerunning this file)
    data/index.joblib           (for tfidf)

Changing DL_LIMIT needs a rerun
"""

from pathlib import Path
import duckdb
import os
from huggingface_hub import snapshot_download

MODEL = "sentence-transformers/multi-qa-mpnet-base-cos-v1"
ROOT = Path(__file__).parent
DATA = ROOT / "data"
WEIGHTS = {"description": 0.7, "tags": 0.2, "genres": 0.1} # they dont have to add up to 1
# TODO: brauchen wir die alle beim server? das hab ich mir nicht angeschaut
COLUMNS = [
    "AppID", "Name", "About the game", "Genres", "Tags", "Header image",
    "Positive", "Negative", "Content descriptors"
]

# TODO: anpassen vor dem usertest oder soft constraint für popularity machen
DL_LIMIT = 1000


# Downloads the dataset once into data/raw, then picks the n top rows by "Peak CCU"
def load_data(top_n=DL_LIMIT, token=None, columns=COLUMNS):
    print("Downloading the dataset (only the first time) ...")

    # 1) download snapshot into raw folder
    raw = DATA / "raw"
    snapshot_download(
        "FronkonGames/steam-games-dataset",
        repo_type="dataset",
        revision="refs/convert/parquet",
        allow_patterns="default/train/*.parquet",
        local_dir=raw,
        token=token,
    )

    # 2) SQL the snapshot
    selected = ", ".join(f'"{column}"' for column in columns)
    limit = ""
    if top_n: limit =  f"LIMIT {int(top_n)}"
    files = (raw / "default" / "train" / "*.parquet").as_posix().replace("'", "''")

    df = duckdb.sql(f"""
        SELECT {selected}
        FROM read_parquet('{files}')
        WHERE Name IS NOT NULL AND "About the game" IS NOT NULL
        ORDER BY "Peak CCU" DESC
        {limit}
    """).df()

    if df.empty:
        raise SystemExit("No games found - build_index.py failed")
    print(f"{len(df)} games selected")

    # empty text instead of missing values so build_sbert() doesnt crash
    return df.fillna({"Genres": "", "Tags": "", "Header image": ""})

def main():
    # imports here because of circular import
    from tfidf import build_tfidf
    from transformer_search import build_sbert

    games = load_data(token=os.environ.get("HF_TOKEN"))
    DATA.mkdir(exist_ok=True)
    build_tfidf(games)
    build_sbert(games)

if __name__ == "__main__":
    main()
