# 🍽️ Restaurant Chatbot (Agentic RAG)

A conversational concierge for a restaurant. Guests ask about the **menu, prices, dietary options, opening hours, reservations and policies**, and the chatbot answers from the restaurant's own PDF documents instead of guessing.

Built with **LangChain agents**, **Gemini 3.5 Flash-Lite**, **ChromaDB**, **FastAPI** and a single-file HTML chat UI (no frontend build step).

---

## How it works

```
restaurant_briefing.pdf ─┐
                         ├─► split (500 / 100 overlap) ─► embed (all-mpnet-base-v2) ─► ChromaDB
restaurant_menu.pdf ─► Gemini translates PT → EN ─┘                                         ▲
                                                                                           │ similarity_search (k=4)
Browser (index.html) ─► POST /chat ─► LangChain agent (Gemini) ─► tool: retrieve_restaurant_info
        ▲                                   │
        └───────────── JSON { "reply" } ◄───┘
```

1. On startup the two PDFs are read with `pypdf` (one document per page) and the Portuguese menu is translated to English with Gemini (original dish names kept in parentheses, prices untouched).
2. All documents are chunked, embedded locally with `sentence-transformers/all-mpnet-base-v2`, and stored in a Chroma collection.
3. A tool-calling agent decides when to call `retrieve_restaurant_info`, reads the top matches, and replies conversationally.
4. FastAPI serves `index.html` at `/` and exposes `POST /chat`. The page keeps the conversation history in the browser and sends it with each request.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the chat UI (`index.html`) |
| `POST` | `/chat` | Body: `{"message": "...", "history": [{"role": "user" \| "assistant", "content": "..."}]}`. Returns `{"reply": "..."}` |
| `GET` | `/health` | Returns `{"status": "ok"}` |

Errors return JSON `{"detail": "..."}` with `400` (empty message), `422` (invalid payload) or `502` (the model/agent failed). The server keeps running either way.

## Project structure

Put your own PDFs next to `app.py`, using exactly these file names:

```
.
├── app.py
├── index.html
├── restaurant_briefing.pdf   # your briefing document
├── restaurant_menu.pdf       # your menu (Portuguese)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Run locally

Requires **Python 3.12** and a free [Google AI Studio API key](https://aistudio.google.com/apikey).

```bash
git clone <your-repo-url>
cd <your-repo>

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then paste your GOOGLE_API_KEY into .env
python app.py
```

Open <http://localhost:8000>. The first start downloads the embedding model (~420 MB) and can take a few minutes. The server only starts listening after the documents are indexed.

## Deploy on Render (manual Web Service)

1. Push the project (including both PDFs) to GitHub. `.env` is git-ignored, so your key stays private.
2. In Render choose **New → Web Service** and connect the repo.
3. Use these settings:

   | Setting | Value |
   | --- | --- |
   | Language / Runtime | Python 3 |
   | Build Command | `pip install -r requirements.txt` |
   | Start Command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
   | Instance type | 2 GB RAM (Standard) |

4. Under **Environment**, add:

   | Key | Value |
   | --- | --- |
   | `GOOGLE_API_KEY` | your Google AI Studio key |
   | `PYTHON_VERSION` | `3.12.8` |

5. Deploy. Optionally set the service's **Health Check Path** to `/health`.

**Instance size matters.** PyTorch plus the `all-mpnet-base-v2` model likely needs more than 512 MB of RAM, so the free and Starter plans may run out of memory. For a smaller plan, switch the embedding model in `app.py` to a lighter one such as `sentence-transformers/all-MiniLM-L6-v2`.

## Things to know

- **Startup cost.** On every start the app translates the menu (one Gemini call), re-embeds the documents, and runs the sample query at the end of the backend section (a second Gemini call, printed to the logs). Cold starts take a few minutes, and Render will show the service as "deploying" until the port opens.
- **Single worker.** Keep one `uvicorn` worker (the default). Each extra worker would repeat the whole indexing step and use more RAM.
- **Ephemeral storage.** Render's disk is wiped on each deploy/restart, so `restaurant_chroma_db/` is rebuilt every time. Locally, or with a persistent disk, `add_documents` inserts duplicates on each start; delete `restaurant_chroma_db/` between runs.
- **Updating content.** Replace the two PDFs and redeploy. No code changes needed.
- **Never commit** `.env` or real API keys.

## Troubleshooting

- **`page_content ... Input should be a valid string` / replies shown as a list of dicts.** Gemini 3.x models return `message.content` as a list of content blocks (text plus a thought signature), not a string. `app.py` normalises this with `_extract_text()` everywhere a reply is read. If you add new code that reads model output, use that helper (or `message.text`) instead of `message.content`.
- **`langchain-community` deprecation warning.** This project no longer uses `langchain-community` (it has been sunset). PDFs are loaded with `pypdf` through the small `load_pdf()` helper in `app.py`, and `langchain-community` is not in `requirements.txt`. If you still see the warning, you are running an old copy of `app.py`.
- **`FileNotFoundError` for a PDF.** Keep `restaurant_briefing.pdf` and `restaurant_menu.pdf` in the same folder as `app.py` with exactly these names.
- **Duplicate answers after several local runs.** Delete the `restaurant_chroma_db/` folder and start again (see "Ephemeral storage" above).
- **Python version.** Use Python 3.12 (what Render uses via `PYTHON_VERSION`). Brand-new Python releases can lack prebuilt wheels for `torch` or `chromadb`.

## Tech stack

| Layer | Choice |
| --- | --- |
| LLM | Gemini 3.5 Flash-Lite (`langchain-google-genai`) |
| Agent | `langchain.agents.create_agent` with one retrieval tool |
| Embeddings | `sentence-transformers/all-mpnet-base-v2` (local, CPU) |
| Vector store | ChromaDB |
| Backend | FastAPI + Uvicorn |
| Frontend | One self-contained `index.html` (HTML, CSS, vanilla JS) |
