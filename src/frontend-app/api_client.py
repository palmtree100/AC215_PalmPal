
import os
import requests

API_BASE_URL = os.getenv("PALMPAL_API_URL", "http://localhost:8000")


def identify_palm(image_bytes, filename="palm.jpg"):
    import mimetypes

    content_type = mimetypes.guess_type(filename)[0] or "image/jpeg"

    response = requests.post(
        f"{API_BASE_URL}/api/identify",
        files={"file": (filename, image_bytes, content_type)},
        timeout=30,
    )

    if not response.ok:
        raise RuntimeError(
            f"Backend returned {response.status_code}: {response.text}"
        )

    return response.json()

def ask_palmpal(question):
    response = requests.post(
        f"{API_BASE_URL}/api/chat",
        json={"question": question},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def get_species():
    response = requests.get(
        f"{API_BASE_URL}/api/species",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()
