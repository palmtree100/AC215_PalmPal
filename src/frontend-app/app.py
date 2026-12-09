
import re
import time

import streamlit as st
from PIL import Image, UnidentifiedImageError
from requests.exceptions import HTTPError
from api_client import identify_palm, ask_palmpal


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="PalmPal | Palm Tree Explorer",
    page_icon="🌴",
    layout="wide",
)

st.markdown("""
<style>
    .stApp {
        background-color: #F8F7F2;
    }
    h1, h2, h3 {
        color: #24513B;
    }
    div.stButton > button {
        background-color: #24513B;
        color: white;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. Helper Functions
# ==========================================

def pretty_species(slug):
    return slug.replace("_", " ").capitalize()


def typed_response(answer):
    for chunk in re.findall(r"\S+\s*|\s+", answer):
        yield chunk
        time.sleep(0.02)


def display_sources(sources):
    if sources:
        with st.expander("📚 Retrieved Sources"):
            for index, source in enumerate(sources, 1):
                st.caption(f"{index}. {source}")
    else:
        st.caption("No sources were returned.")


# ==========================================
# 3. Session State
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 4. Navigation
# ==========================================

st.title("🌴 PalmPal")
st.caption("Discover, identify, and learn about palm trees.")

page = st.sidebar.radio(
    "Explore PalmPal",
    [
        "🏠 Home",
        "📷 Identify a Palm",
        "💬 Ask PalmPal",
        "🌿 Palm Library",
    ],
)


# ==========================================
# 5. Home Page
# ==========================================

if page == "🏠 Home":

    st.header("Welcome to PalmPal")

    st.write(
        "Explore palm trees through artificial intelligence "
        "and an educational knowledge base."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 Identify a Palm")
        st.write(
            "Upload a palm image to discover its predicted "
            "species and classification confidence."
        )

    with col2:
        st.subheader("💬 Ask PalmPal")
        st.write(
            "Ask questions about palm trees and explore "
            "answers supported by retrieved sources."
        )

    st.info("Choose a feature from the sidebar to get started.")


# ==========================================
# 6. Vision Classification
# ==========================================

elif page == "📷 Identify a Palm":

    st.header("Identify a Palm Tree")

    uploaded_file = st.file_uploader(
        "Upload a palm image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.info("Upload a JPG or PNG image to get started.")

    else:
        try:
            image = Image.open(uploaded_file)
            image.load()

        except (UnidentifiedImageError, OSError, ValueError):
            st.error("Invalid image. Please upload a valid image.")

        else:
            st.image(
                image,
                caption="Uploaded palm image",
                width=400,
            )

            if st.button("Identify Palm"):
                try:
                    with st.spinner("Analyzing your palm image..."):
                        result = identify_palm(
                            uploaded_file.getvalue(),
                            uploaded_file.name,
                        )

                    if result.get("mock"):
                        st.warning("This is a demonstration result.")

                    predictions = result.get("top5", [])

                    if predictions:
                        best = predictions[0]

                        st.success("Image analysis completed.")

                        st.subheader(
                            pretty_species(best["species"])
                        )

                        confidence = float(best["confidence"])

                        st.metric(
                            "Prediction Confidence",
                            f"{confidence:.1%}",
                        )

                        st.progress(
                            min(1.0, max(0.0, confidence))
                        )

                        st.subheader("Top Predictions")

                        for prediction in predictions:
                            species = pretty_species(
                                prediction["species"]
                            )
                            score = float(
                                prediction["confidence"]
                            )

                            st.write(f"{species}: {score:.1%}")
                            st.progress(
                                min(1.0, max(0.0, score))
                            )

                        st.caption(
                            "Predictions are model estimates "
                            "and may not always be correct."
                        )

                    else:
                        st.warning(
                            "No predictions were returned. "
                            "Please try another image."
                        )

                except HTTPError as exc:
                    try:
                        detail = exc.response.json().get("detail")
                    except (AttributeError, ValueError):
                        detail = None
                    st.error(
                        f"Image identification failed: {detail or exc}"
                    )

                except Exception:
                    st.error(
                        "Image identification is currently "
                        "unavailable. Please try again later."
                    )


# ==========================================
# 7. RAG Chat Interface
# ==========================================

elif page == "💬 Ask PalmPal":

    st.header("Ask PalmPal")

    st.caption(
        "Ask questions about palm trees, their characteristics, "
        "habitats, and care."
    )

    if st.sidebar.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    if not st.session_state.messages:
        st.info(
            "Try asking: What are the characteristics "
            "of a date palm?"
        )

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant":
                if message.get("mock"):
                    st.warning("This is a demonstration response.")
                display_sources(message.get("sources", []))

    # Accept a new question
    question = st.chat_input("Ask a question about palm trees...")

    if question is not None:

        question = question.strip()

        if not question:
            st.warning("Please enter a valid question.")

        else:
            st.session_state.messages.append({
                "role": "user",
                "content": question,
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                try:
                    with st.spinner("Searching the palm knowledge base..."):
                        result = ask_palmpal(question)

                    answer = (
                        result.get("answer")
                        or "No answer was returned."
                    )

                    sources = result.get("sources") or []

                    if result.get("mock"):
                        st.warning("This is a demonstration response.")

                    st.write_stream(typed_response(answer))

                    display_sources(sources)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "mock": result.get("mock", False),
                    })

                except Exception:
                    st.error(
                        "PalmPal is currently unavailable. "
                        "Please try again later."
                    )


# ==========================================
# 8. Palm Library
# ==========================================

elif page == "🌿 Palm Library":

    st.header("Palm Library")

    st.info(
        "Explore palm species using the Ask PalmPal feature."
    )

    st.caption(
        "The dedicated botanical library is under development."
    )


# ==========================================
# 9. Footer
# ==========================================

st.divider()
st.caption("PalmPal — Harvard Applied Data Science Project")
