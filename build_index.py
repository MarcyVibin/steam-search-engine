"""Builds everything the server needs

    uv run --env-file .env build_index.py

    or without a token:

    uv run build_index.py

Writes these files:
    data/games.parquet          (for sbert and server)
    data/vectors_<field>.npy    (for sbert, one per field so that weights can be adjusted without rerunning this file)
    data/index.joblib           (for tfidf)

Changing DL_LIMIT or MODEL needs a rerun
"""

from pathlib import Path
import duckdb
import os
from huggingface_hub import snapshot_download

# TODO: anpassen vor dem usertest oder soft constraint für popularity machen
DL_LIMIT = 1000
ROOT = Path(__file__).parent
DATA = ROOT / "data"

MODEL = "sentence-transformers/multi-qa-mpnet-base-cos-v1"
WEIGHTS = {"name": 0.3, "description": 0.6, "tags": 0.2, "genres": 0.1} # they dont have to add up to 1, can be changed without rerunning build_index
COLUMNS = ["AppID", "Name", "About the game", "Genres", "Tags", "Header image"]


# Downloads the dataset once into data/raw, then picks the top_n rows by "Peak CCU" and saves them to DATA / "games.parquet", returns the games df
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
        token=token
    )

    # 2) SQL the snapshot
    selected = ", ".join(f'"{column}"' for column in columns)
    limit =  f"LIMIT {int(top_n)}"
    files = (raw / "default" / "train" / "*.parquet").as_posix().replace("'", "''")

    df = duckdb.sql(f"""
        SELECT {selected}
        FROM read_parquet('{files}')
        WHERE Name IS NOT NULL AND "About the game" IS NOT NULL
        ORDER BY "Peak CCU" DESC
        {limit}
    """).df()

    # empty string instead of missing values so build_sbert() and server dont crash
    df = df.fillna({"Genres": "", "Tags": "", "Header image": ""})

    # 3) Save to file
    df.to_parquet(DATA / "games.parquet")
    print(f"{len(df)} games saved to: {DATA / "games.parquet"}")

    return df

def main():
    from tfidf import build_tfidf
    from transformer_search import build_sbert

    DATA.mkdir(exist_ok=True)
    games = load_data(token=os.environ.get("HF_TOKEN"))

    build_tfidf(games)
    build_sbert(games)

if __name__ == "__main__":
    main()
