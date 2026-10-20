"""HTTP API for PalmPal's text RAG chat."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from cli import chat_a

app = FastAPI(title="PalmPal RAG API")


class ChatRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        return chat_a(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        print(f"RAG chat error: {exc}")
        raise HTTPException(
            status_code=503,
            detail="RAG service is currently unavailable.",
        ) from exc
