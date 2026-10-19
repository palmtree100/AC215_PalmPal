
"""PalmPal FastAPI backend with Vision inference."""

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from vision_adapter import predict_palm
from rag_adapter import ask_rag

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
        return ask_rag(request.question)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        print(f"RAG integration error: {exc}")
        raise HTTPException(
            status_code=503,
            detail="RAG service is currently unavailable."
        ) from exc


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
