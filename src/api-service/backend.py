
"""PalmPal FastAPI backend with Vision inference."""
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import requests

from vision_adapter import predict_palm
# from rag_adapter import ask_rag

RAG_API_URL = os.getenv("RAG_API_URL", "http://rag-api:8001/api/chat")

app = FastAPI(title="PalmPal API")


class ChatRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "mode": "vision-integration"}


@app.post("/api/identify")
async def identify(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty."
        )

    try:
        return predict_palm(image_bytes)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc



@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        response = requests.post(
            RAG_API_URL,
            json={"question": request.question},
            timeout=60,
        )
    except requests.RequestException as exc:
        print(f"RAG API connection error: {exc}")
        raise HTTPException(
            status_code=503,
            detail="RAG service is currently unavailable."
        ) from exc

    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise HTTPException(
            status_code=response.status_code,
            detail=detail,
        )

    return response.json()


@app.get("/api/species")
def species():
    return {
        "species": [
            "Cocos nucifera",
            "Sabal palmetto",
            "Serenoa repens",
            "Sabal minor",
            "Washingtonia robusta",
            "Chamaerops humilis",
            "Phoenix canariensis",
            "Washingtonia filifera",
            "Arenga engleri",
            "Rhopalostylis sapida"
        ],
        "mock": True
    }
