# Steam Game Search Engine

Compares a TF-IDF model against a transformer model for searching Steam games.

## Setup

1. Install [uv](https://docs.astral.sh/uv/).
2. Create a free Hugging Face token with Read access at <https://huggingface.co/settings/tokens>.
3. Create a file called `.env` in the project folder:
```
HF_TOKEN=your_hf_token
```

## How to run it

**1. Download the dataset with:**

```bash
uv run --env-file .env build_index.py
```

Run this again after changing `DL_LIMIT`, `MODEL` or for keeping the database up to date.

**2. Start the server with:**

```bash
uv run server.py
```

Then open <http://localhost:8000>.
