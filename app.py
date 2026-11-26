import os
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain.tools import tool
from langchain.agents import create_agent

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


def _extract_text(content) -> str:
    """Gemini 3.x returns a list of content blocks (text + signature metadata)
    instead of a plain string; normalise either shape to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def load_pdf(path: str):
    """Load a PDF as one Document per page (same shape PyPDFLoader returned).

    Reads with pypdf directly because langchain-community, which hosted
    PyPDFLoader, has been sunset. Relative paths are resolved next to this file,
    so it works no matter which folder the server is started from.
    """
    full_path = path if os.path.isabs(path) else os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    reader = PdfReader(full_path)
    return [
        Document(page_content=(page.extract_text() or "").strip(), metadata={"source": path, "page": index})
        for index, page in enumerate(reader.pages)
    ]


model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite",
    api_key=GOOGLE_API_KEY,
)

briefing_docs = load_pdf("restaurant_briefing.pdf")
menu_pages = load_pdf("restaurant_menu.pdf")

menu_text = "\n".join([page.page_content for page in menu_pages])
translation_prompt =  "Translate this restaurant menu from Portuguese to English. Keep original names in parentheses and keep all prices as-is"

translated_response = model.invoke([{"role": "system", "content": translation_prompt}, {"role": "user", "content": menu_text}])
translated_menu_doc = Document(
    page_content=_extract_text(translated_response.content),
    metadata={"source": "translated_menu"},
)

all_docs = briefing_docs + [translated_menu_doc]
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
all_splits = text_splitter.split_documents(all_docs)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

vector_store = Chroma(
    collection_name="restaurant_collection",
    embedding_function=embeddings,
    persist_directory="./restaurant_chroma_db",
)
vector_store.add_documents(documents=all_splits)


@tool
def retrieve_restaurant_info(query: str) -> str:
    """Retrieve information about the restaurant menu, prices, hours, and policies."""
    retrieved_docs = vector_store.similarity_search(query, k=4)
    docs_content = ""
    for doc in retrieved_docs:
        docs_content += f"Source: {doc.metadata}\n"
        docs_content += f"Content: {doc.page_content}\n\n"
    return docs_content


system_prompt = """You are a helpful restaurant chatbot. 
Answer customer questions about the menu, prices, dietary options, hours, reservations, and policies. 
Always use retrieve_restaurant_info to look up answers before responding. 
Keep answers short, friendly and conversational.. Be warm and welcoming."""

agent = create_agent(
    model=model,
    tools=[retrieve_restaurant_info],
    system_prompt=system_prompt,
)

query = "What are your opening hours and do you have any vegan options?"
response = agent.invoke({"messages": [{"role": "user", "content": query}]})
print(_extract_text(response["messages"][-1].content))


# ═══════════════════════════════════════════════════════════════════════════
#  WEB LAYER (FastAPI): wrapper only, everything above is the RAG backend
# ═══════════════════════════════════════════════════════════════════════════

import logging
from pathlib import Path
from typing import List, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("restaurant-chatbot")

BASE_DIR = Path(__file__).resolve().parent
MAX_HISTORY_TURNS = 20  # most recent messages forwarded to the agent


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=2000)
    history: List[ChatTurn] = Field(default_factory=list, max_length=100)


class ChatResponse(BaseModel):
    reply: str


app = FastAPI(
    title="Restaurant Chatbot",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.get("/", include_in_schema=False)
def index():
    page = BASE_DIR / "index.html"
    if not page.is_file():
        raise HTTPException(status_code=500, detail="index.html is missing from the server.")
    return FileResponse(page, media_type="text/html")


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    # Plain `def` on purpose: FastAPI runs it in a worker thread, so the blocking
    # agent.invoke() call never stalls the event loop.
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Please type a question first.")

    messages = [
        {"role": turn.role, "content": turn.content}
        for turn in req.history[-MAX_HISTORY_TURNS:]
        if turn.content.strip()
    ]
    messages.append({"role": "user", "content": message})

    try:
        result = agent.invoke({"messages": messages})
        reply = _extract_text(result["messages"][-1].content).strip()
    except Exception:
        logger.exception("Agent invocation failed")
        raise HTTPException(
            status_code=502,
            detail="The chatbot is temporarily unavailable. Please try again in a moment.",
        )

    if not reply:
        reply = "Sorry, I couldn't find an answer to that. Could you rephrase?"
    return ChatResponse(reply=reply)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
