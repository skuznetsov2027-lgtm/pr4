from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .schema import ChatRequest, ChatResponsePayload
from .llm import process_chat_turn, reset_session_data

app = FastAPI(title="ПР4: Діалоговий помічник служби підтримки")

INDEX_HTML_PATH = Path(__file__).resolve().parent / "templates" / "index.html"


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.post("/api/chat", response_model=ChatResponsePayload)
async def chat(payload: ChatRequest):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Повідомлення не може бути порожнім.")
    return process_chat_turn(payload.session_id, payload.message)


@app.post("/api/reset/{session_id}")
async def reset(session_id: str):
    reset_session_data(session_id)
    return {"status": "ok"}