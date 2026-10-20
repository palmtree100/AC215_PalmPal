
import streamlit as st
from PIL import Image

from api_client import identify_palm, ask_palmpal, get_species


def pretty_species(slug: str) -> str:
    """Slug -> display name, e.g. 'acrocomia_aculeata' -> 'Acrocomia aculeata'."""
    return slug.replace("_", " ").capitalize()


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

st.title("🌴 PalmPal")
st.caption("Discover, identify, and learn about palm trees.")

page = st.sidebar.radio(
    "Explore PalmPal",
    ["🏠 Home", "📷 Identify a Palm", "💬 Ask PalmPal", "🌿 Palm Library"]
)

if page == "🏠 Home":
    st.header("Every palm has a story.")
    st.write(
        "Welcome to PalmPal, your AI-powered palm tree "
        "identification and learning companion."
    )
    st.info("Upload a palm photo, explore species, or ask botanical questions.")

elif page == "📷 Identify a Palm":
    st.header("Identify a Palm")
    st.write("Upload a photo to identify its palm species.")

    uploaded_file = st.file_uploader(
        "Choose a palm tree image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded palm image", width=400)

        if st.button("Identify Palm"):
            try:
                result = identify_palm(
                    uploaded_file.getvalue(),
                    uploaded_file.name,
                )

                if result.get("mock"):
                    st.info("Demo backend response — not a real prediction.")
                species = result.get("species")
                top5 = result.get("top5") or []
                if species:
                    name = pretty_species(species)
                    confidence = result.get("confidence")
                    if confidence is not None:
                        st.success(f"**{name}** — {confidence:.1%} confidence")
                    else:
                        st.success(f"**{name}**")
                    # Palms look alike, so the right answer is often in #2–5.
                    others = top5[1:] if len(top5) > 1 else []
                    if others:
                        st.markdown("**Other likely matches:**")
                        for cand in others:
                            st.write(
                                f"- {pretty_species(cand['species'])} — "
                                f"{cand.get('confidence', 0):.1%} confidence"
                            )
                else:
                    st.write(result.get("message", "Response received."))
            except Exception as e:
                st.error(f"Backend connection failed: {e}")


elif page == "💬 Ask PalmPal":
    st.header("Ask PalmPal")
    st.write("Ask questions about palm trees and their characteristics.")

    question = st.text_input(
        "Your question",
        placeholder="How do I care for a coconut palm?",
    )

    if st.button("Ask"):
        if question.strip():
            try:
                result = ask_palmpal(question)
                if result.get("mock"):
                    st.info("Demo backend response — RAG not connected yet.")
                st.write(result.get("answer", "No answer returned."))
                for source in result.get("sources", []):
                    st.caption(str(source))
            except Exception as e:
                st.error(f"Backend connection failed: {e}")
        else:
            st.warning("Please enter a question.")


elif page == "🌿 Palm Library":
    st.header("Palm Species Library")

    species = [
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

    selected = st.selectbox("Select a palm species", species)

    st.subheader(selected)
    st.info(
        "Detailed botanical information and RAG source "
        "integration will be added here."
    )

st.divider()
st.caption("PalmPal | Harvard Applied Data Science Project")
