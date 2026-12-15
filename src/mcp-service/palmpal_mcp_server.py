import base64
import binascii
import os
from typing import Any

import requests
from mcp.server.fastmcp import FastMCP


API_BASE_URL = os.getenv(
    "PALMPAL_API_URL", "http://host.docker.internal:8805"
).rstrip("/")
mcp = FastMCP("PalmPal")


@mcp.tool()
def identify(image_base64: str, mime_type: str = "image/jpeg") -> dict[str, Any]:
    """Identify a palm species from a base64-encoded JPEG or PNG image."""
    if mime_type not in {"image/jpeg", "image/png"}:
        raise ValueError("mime_type must be image/jpeg or image/png")

    try:
        image_bytes = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, UnicodeEncodeError, ValueError) as exc:
        raise ValueError("image_base64 must be valid base64") from exc
    if not image_bytes:
        raise ValueError("The uploaded image is empty")

    extension = "jpg" if mime_type == "image/jpeg" else "png"
    response = requests.post(
        f"{API_BASE_URL}/api/identify",
        files={"file": (f"palm.{extension}", image_bytes, mime_type)},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


@mcp.tool()
def chat(question: str) -> dict[str, Any]:
    """Ask PalmPal a question about palm trees."""
    if not question.strip():
        raise ValueError("question must not be empty")

    response = requests.post(
        f"{API_BASE_URL}/api/chat",
        json={"question": question},
        timeout=90,
    )
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    mcp.run(transport="stdio")