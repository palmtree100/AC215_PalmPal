
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

app = FastAPI(title="PalmPal Mock API")

SPECIES = [
    "Cocos nucifera",
    "Sabal palmetto",
    "Serenoa repens",
    "Sabal minor",
    "Washingtonia robusta",
    "Chamaerops humilis",
    "Phoenix canariensis",
    "Washingtonia filifera",
    "Arenga engleri",
    "Rhopalostylis sapida",
]


class ChatRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "mode": "mock"}


@app.get("/api/species")
def get_species():
    return {"species": SPECIES, "mock": True}


@app.post("/api/chat")
def chat(request: ChatRequest):
    return {
        "answer": (
            "This is a mock response. "
            "The RAG pipeline has not been connected yet."
        ),
        "sources": [],
        "question": request.question,
        "mock": True,
    }


@app.post("/api/identify")
async def identify(file: UploadFile = File(...)):
    image_bytes = await file.read()

    if not image_bytes:
        return {"error": "Empty image file", "mock": True}

    return {
        "species": None,
        "confidence": None,
        "message": (
            "Image received successfully. "
            "Vision model integration is pending."
        ),
        "filename": file.filename,
        "mock": True,
    }
