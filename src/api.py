from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from typing import Dict, List
import time

from src.retrieve import retrieve
from src.answer import generate_answer

app = FastAPI()

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Set up templates
templates = Jinja2Templates(directory="templates")

@app.post("/ask")
async def ask(
    query: str = Form(...),
    mode: str = Form("dense")
) -> Dict:
    """Handle /ask endpoint with query and retrieval mode.

    Args:
        query: User's question.
        mode: Retrieval mode (dense, hybrid, rerank).

    Returns:
        Dict with answer, sources, and latency_ms.
    """
    start_time = time.time()

    # Retrieve chunks
    chunks = retrieve(query, mode=mode)

    # Generate answer
    result = generate_answer(query, chunks)

    latency_ms = int((time.time() - start_time) * 1000)

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "latency_ms": latency_ms
    }

@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    """Render minimal web UI for testing.

    Args:
        request: FastAPI Request object.

    Returns:
        HTMLResponse with the UI.
    """
    return templates.TemplateResponse(
        "index.html", {"request": request}
    )