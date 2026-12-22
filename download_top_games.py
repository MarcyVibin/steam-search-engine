"""Download only the 1000 games with the most concurrent players.

    uv run download_top_games.py

Hugging Face sorts the dataset on its side, so the full 540 MB file is never downloaded.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

GAMES = 1000
OUTPUT = "games.csv"
API = "https://datasets-server.huggingface.co/filter"
PAGE = 100  # the most the API sends at once


def download_page(offset, length):
    query = urllib.parse.urlencode({
        "dataset": "FronkonGames/steam-games-dataset",
        "config": "default",
        "split": "train",
        "where": '"Peak CCU">0',
        "orderby": '"Peak CCU" DESC',
        "offset": offset,
        "length": length,
    })
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=60) as response:
                return [row["row"] for row in json.load(response)["rows"]]
        except (urllib.error.URLError, TimeoutError) as error:
            print(f"  {error}, trying again")
            time.sleep(5 * (attempt + 1))
    raise SystemExit("Hugging Face did not answer. Try again in a few minutes.")


rows = []
while len(rows) < GAMES:
    page = download_page(len(rows), min(PAGE, GAMES - len(rows)))
    if not page:
        break
    rows += page
    print(f"{len(rows)} of {GAMES} games")

df = pd.DataFrame(rows).drop_duplicates("AppID")
df.to_csv(OUTPUT, index=False)
print(f"Saved {len(df)} games to {OUTPUT}")
print(df[["Name", "Peak CCU"]].head(10).to_string(index=False))
