# Steam Game Search Engine

Compares a TF-IDF model against a transformer-based model for searching Steam games.

## Setup

1. Install [uv](https://docs.astral.sh/uv/). The other required packages are installed the first time you run a command below.
2. Optional, but recommended: create a free Hugging Face token with **Read** access at <https://huggingface.co/settings/tokens>. It raises the download limits, so the download is less likely to be blocked.
3. If you created a token, save it in a file called `.env` in the project folder:
    ```
    HF_TOKEN=your_hf_token
    ```

## How to run it

**1. Download the dataset and build the search indices with:**

```bash
uv run --env-file .env build_index.py
```
Without a Hugging Face token, use `uv run build_index.py` instead.

Run this again after changing `DL_LIMIT`, `MODEL` or for keeping the dataset up to date. Changing `WEIGHTS` only needs a server restart.

**2. Start the server with:**

```bash
uv run server.py
```

Then open <http://localhost:8000>.
