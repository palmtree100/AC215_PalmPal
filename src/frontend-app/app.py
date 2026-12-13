import io
import re

import streamlit as st
from PIL import Image, UnidentifiedImageError
from api_client import identify_palm, ask_palmpal


st.set_page_config(
    page_title="PalmPal | Palm Tree Explorer",
    page_icon="🌴",
    layout="wide",
)

# Colours (light and dark themes) are set in .streamlit/config.toml.


MAX_MESSAGES = 20
CONTEXT_MESSAGES = 6
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


def pretty_species(slug):
    return slug.replace("_", " ").capitalize()


def build_contextual_query(question, history):
    recent = history[-CONTEXT_MESSAGES:]
    species = None

    for message in reversed(recent):
        if message.get("predictions") and not message.get("mock"):
            species = pretty_species(
                message["predictions"][0]["species"]
            )
            break

    if not recent:
        return question

    if species:
        return (
            f"{question} "
            f"Context: the palm was tentatively identified as {species}. "
            f"Answer specifically about {species} using retrieved evidence. "
            "If evidence is insufficient, say so."
        )

    context = "\\n".join(
        f"{m['role']}: {m['content'][:300]}"
        for m in recent
        if not m.get("mock")
    )

    return (
        f"Current question: {question}\\n"
        f"Previous conversation: {context}"
    )


def identification_only(question):
    normalized = re.sub(r"[^a-z0-9 ]", "", question.lower())
    return normalized.strip() in {
        "whats this plant",
        "what is this plant",
        "what is this",
        "whats this",
        "what palm is this",
        "what type of palm is this",
        "what species is this",
        "identify this palm",
        "identify this plant",
        "identify this",
        "identify",
    }


def make_thumbnail(data):
    with Image.open(io.BytesIO(data)) as image:
        image.thumbnail((320, 320))
        buffer = io.BytesIO()
        image.convert("RGB").save(
            buffer, format="JPEG", quality=75
        )
        return buffer.getvalue()


def display_sources(sources):
    if sources:
        with st.expander("📚 Retrieved Sources"):
            for index, source in enumerate(sources, 1):
                st.caption(f"{index}. {source}")
    else:
        st.caption("No sources were returned.")


def save_message(role, content, **extra):
    st.session_state.messages.append({
        "role": role,
        "content": content,
        **extra,
    })

    st.session_state.messages = (
        st.session_state.messages[-MAX_MESSAGES:]
    )


def render_message(message):
    with st.chat_message(message["role"]):
        if message.get("thumbnail"):
            st.image(message["thumbnail"], width=250)

        st.markdown(message["content"])

        if message.get("mock"):
            st.warning("This is a demonstration response.")

        if message.get("predictions"):
            with st.expander("Top Predictions"):
                for prediction in message["predictions"]:
                    species = pretty_species(prediction["species"])
                    score = float(prediction["confidence"])
                    st.write(f"{species}: {score:.1%}")
                    st.progress(min(1.0, max(0.0, score)))

        if "sources" in message:
            display_sources(message["sources"])


def validate_image(upload):
    data = upload.getvalue()

    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Please upload an image smaller than 5 MB.")

    with Image.open(io.BytesIO(data)) as image:
        if image.format not in ("JPEG", "PNG"):
            raise ValueError("Please upload a JPG or PNG image.")

        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("The image dimensions are too large.")

        image.verify()

    return data


if "messages" not in st.session_state:
    st.session_state.messages = []


st.title("🌴 PalmPal")
st.caption("Identify palm trees and ask questions in one conversation.")

with st.sidebar:
    st.header("Explore PalmPal")
    st.write("📷 Upload a palm image for identification.")
    st.write("💬 Ask questions about palm trees.")
    st.write("🌿 Continue with follow-up questions.")

    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "Conversation history is stored temporarily "
        "in your current session."
    )


if not st.session_state.messages:
    st.info(
        "Try asking: What are the characteristics of a date palm? "
        "Or attach a palm image to identify its species."
    )


for message in st.session_state.messages:
    render_message(message)


prompt = st.chat_input(
    "Ask about palm trees or upload an image...",
    accept_file=True,
    file_type=["jpg", "jpeg", "png"],
)


if prompt is not None:
    question = prompt.text.strip()
    files = prompt.files

    if not question and not files:
        st.warning("Please enter a valid question or upload an image.")

    else:
        previous_history = list(st.session_state.messages)
        user_content = question

        if files:
            user_content += (
                f"\n\n📎 Attached image: {files[0].name}"
            )

        thumbnail = None

        if files:
            try:
                thumbnail = make_thumbnail(
                    validate_image(files[0])
                )
            except (UnidentifiedImageError, OSError, ValueError):
                pass

        save_message(
            "user",
            user_content.strip(),
            thumbnail=thumbnail,
        )

        with st.chat_message("user"):
            if thumbnail:
                st.image(thumbnail, width=250)
            st.markdown(user_content.strip())

        vision_context = []
        vision_ok = not files

        if files:
            upload = files[0]

            image_validated = False

            try:
                image_bytes = validate_image(upload)
                image_validated = True

                with st.chat_message("assistant"):
                    with st.spinner("Analyzing your palm image..."):
                        result = identify_palm(
                            image_bytes,
                            upload.name,
                        )

                    predictions = result.get("top5") or []

                    if predictions:
                        best = predictions[0]
                        species = pretty_species(best["species"])
                        confidence = float(best["confidence"])

                        answer = (
                            f"**Predicted species: {species}**\n\n"
                            f"Prediction confidence: {confidence:.1%}\n\n"
                            "This is a model estimate and may be incorrect."
                        )

                        message = {
                            "role": "assistant",
                            "content": answer,
                            "predictions": predictions,
                            "mock": result.get("mock", False),
                        }

                        st.markdown(answer)

                        if message["mock"]:
                            st.warning("This is a demonstration response.")

                        with st.expander("Top Predictions"):
                            for prediction in predictions:
                                name = pretty_species(
                                    prediction["species"]
                                )
                                score = float(prediction["confidence"])
                                st.write(f"{name}: {score:.1%}")
                                st.progress(
                                    min(1.0, max(0.0, score))
                                )

                        save_message(
                            "assistant",
                            answer,
                            predictions=predictions,
                            mock=message["mock"],
                        )

                        if not message["mock"]:
                            vision_context.append(message)
                            vision_ok = True

                    else:
                        st.warning("No predictions were returned.")

            except (UnidentifiedImageError, OSError, ValueError) as exc:
                if image_validated:
                    st.error(
                        "Image identification is currently unavailable. "
                        "Please try again later."
                    )
                else:
                    st.error(f"Invalid image. {exc}")

            except Exception:
                st.error(
                    "Image identification is currently unavailable. "
                    "Please try again later."
                )

        if question and vision_ok and not (
            files and identification_only(question)
        ):
            query = build_contextual_query(
                question,
                previous_history + vision_context,
            )

            with st.chat_message("assistant"):
                try:
                    with st.spinner(
                        "Searching the palm knowledge base..."
                    ):
                        result = ask_palmpal(query)

                    answer = (
                        result.get("answer")
                        or "No answer was returned."
                    )

                    sources = result.get("sources") or []
                    mock = result.get("mock", False)

                    st.markdown(answer)

                    if mock:
                        st.warning("This is a demonstration response.")

                    display_sources(sources)

                    save_message(
                        "assistant",
                        answer,
                        sources=sources,
                        mock=mock,
                    )

                except Exception:
                    st.error(
                        "PalmPal is currently unavailable. "
                        "Please try again later."
                    )

        elif question and files and not vision_ok:
            st.warning(
                "Please retry the image identification "
                "before asking a question about the image."
            )


st.divider()
st.caption("PalmPal — Harvard Applied Data Science Project")
