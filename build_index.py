"""Step 1: turn the Steam dataset into searchable vectors.

    uv run build_index.py

Reads games.csv and writes files that belong together:
    data/games.parquet        one row per game
    data/vectors_<field>.npy  one vector per game and field, in the same order
Run it again whenever you change the filters, the texts or the model.
Changing WEIGHTS needs no rebuild, only a restart of the server.
"""
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/multi-qa-mpnet-base-cos-v1"
ROOT = Path(__file__).parent
DATA = ROOT / "data"
CSV = ROOT / "games.csv"
CSV_URL = "https://huggingface.co/datasets/FronkonGames/steam-games-dataset/resolve/main/games.csv"

# How much each field counts. They don't have to add up to 1.
# Reviews are off: only a quarter of the games have press quotes, and quotes like
# "9/10 - IGN" rarely match a search, so they push exactly those games down.
WEIGHTS = {"description": 0.7, "tags": 0.2, "genres": 0.1, "reviews": 0.0}

MIN_REVIEWS = 50
# Players also add "Hentai" as a joke (Cookie Clicker has it), so one tag alone proves nothing.
ADULT_TAGS = {"Hentai", "NSFW"}
SEXUAL_TAGS = {"Sexual Content", "Nudity"}
ADULT_DESCRIPTORS = {"3", "4"}  # Steam's own codes: adults only, frequent sexual content
SOFTWARE_GENRES = {
    "Utilities", "Design & Illustration", "Animation & Modeling", "Video Production",
    "Game Development", "Education", "Audio Production", "Software Training",
    "Web Publishing", "Photo Editing", "Accounting", "Movie",
}
COLUMNS = [
    "AppID", "Name", "About the game", "Genres", "Tags", "Header image",
    "Positive", "Negative", "Content descriptors", "Reviews",
]


def has_any(column, unwanted):
    """True for each row whose comma-separated values include an unwanted one."""
    return column.map(lambda value: not unwanted.isdisjoint(value.split(",")))


def is_mostly_latin(text):
    """The model only knows English. This catches Chinese, Russian, etc., but not French or German."""
    return sum(char.isascii() for char in text) / len(text) >= 0.8


def load_games():
    df = pd.read_csv(CSV if CSV.exists() else CSV_URL, usecols=COLUMNS, dtype={"Content descriptors": str, "Reviews": str})
    print(f"{len(df):6} rows in the dataset")

    def keep(rows, reason):
        nonlocal df
        df = df[rows]
        print(f"{len(df):6} left after dropping {reason}")

    keep(df["Name"].notna() & df["About the game"].notna(), "games without a name or description")
    df = df.fillna({"Genres": "", "Tags": "", "Header image": "", "Content descriptors": "", "Reviews": ""})
    for column in ("Name", "About the game", "Genres", "Reviews"):
        df[column] = df[column].map(unescape)  # "&amp;" -> "&"
    df["reviews"] = df["Positive"] + df["Negative"]
    keep(df["reviews"] >= MIN_REVIEWS, f"games with fewer than {MIN_REVIEWS} reviews")
    keep(~df["Name"].str.contains(r"\b(?:Demo|Playtest|Soundtrack)$", regex=True), "demos, playtests and soundtracks")
    keep(~has_any(df["Genres"], SOFTWARE_GENRES), "software and videos")
    adult = has_any(df["Tags"], ADULT_TAGS) & has_any(df["Tags"], SEXUAL_TAGS)
    keep(~(adult | has_any(df["Content descriptors"], ADULT_DESCRIPTORS)), "adult games")
    keep(df["About the game"].map(is_mostly_latin), "descriptions in other alphabets")
    df = df.sort_values("reviews", ascending=False)  # so the best-known copy survives
    keep(~df["About the game"].duplicated(), "repeated descriptions")
    return df.reset_index(drop=True)


def field_texts(games):
    """What the model reads for each field. It cuts off after 512 tokens.

    The title is left out on purpose: with it, "a game that makes me cry" finds games
    called "Cry", and "metal music" finds Metal Slug.
    """
    def without_title(column):
        return [text.replace(name, "This game") for name, text in zip(games["Name"], games[column])]

    return {
        "description": without_title("About the game"),
        "tags": games["Tags"].str.replace(",", ", ").tolist(),
        "genres": games["Genres"].str.replace(",", ", ").tolist(),
        "reviews": without_title("Reviews"),  # press quotes, most games have none
    }


def load_vectors(weights=WEIGHTS):
    """Fuse the field vectors into one vector per game: a weighted average.

    (0.5 * description + 0.2 * tags + ...) @ q  is the same number as
    0.5 * (description @ q) + 0.2 * (tags @ q) + ...
    so the weights set how much each field's similarity counts in the final score.
    A game without, say, reviews is averaged over the fields it does have.
    """
    total = weight_used = 0
    for field, weight in weights.items():
        vectors = np.load(DATA / f"vectors_{field}.npy")
        has_field = vectors.any(axis=1, keepdims=True).astype(np.float32)
        total = total + weight * vectors
        weight_used = weight_used + weight * has_field
    return total / np.maximum(weight_used, 1e-9)


def main():
    games = load_games()
    model = SentenceTransformer(MODEL)
    print(f"Encoding on {model.device}")

    DATA.mkdir(exist_ok=True)
    for field, texts in field_texts(games).items():
        vectors = model.encode_document(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
        empty = np.array([not text.strip() for text in texts])
        vectors[empty] = 0  # nothing to compare with, load_vectors skips these
        np.save(DATA / f"vectors_{field}.npy", vectors)
        print(f"{field}: {(~empty).sum()} of {len(texts)} games have it")
    games.to_parquet(DATA / "games.parquet")


if __name__ == "__main__":
    main()
