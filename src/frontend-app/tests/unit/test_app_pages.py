"""Page tests for app.py using Streamlit's AppTest (the backend calls are faked).

Each test drives the page the way a user would (sidebar navigation, file upload,
button click, chat input) and checks what is displayed.
"""
import pytest

from tests.conftest import PREDICTION, png_bytes, texts


# --- navigation ------------------------------------------------------------

@pytest.mark.parametrize("page, header", [
    ("home", "Welcome to PalmPal"),
    ("identify", "Identify a Palm Tree"),
    ("chat", "Ask PalmPal"),
    ("library", "Palm Library"),
])
def test_each_sidebar_page_renders_without_errors(open_page, page, header):
    at = open_page(page)

    assert not at.exception
    assert texts(at.title) == ["🌴 PalmPal"]
    assert header in texts(at.header)
    assert "PalmPal — Harvard Applied Data Science Project" in texts(at.caption)   # footer


# --- identify a palm -------------------------------------------------------

def test_identify_page_prompts_for_an_upload(open_page):
    at = open_page("identify")
    assert "Upload a JPG or PNG image to get started." in texts(at.info)
    assert len(at.button) == 0                      # no "Identify" button before an upload


def test_uploaded_photo_is_previewed_before_identifying(open_page, fake_api):
    at = open_page("identify")
    at.file_uploader[0].upload("my_palm.png", png_bytes(), "image/png").run()

    assert not at.exception
    images = at.get("image")
    assert len(images) == 1                                          # the photo is shown back
    assert at.button[0].label == "Identify Palm"
    assert fake_api.identify_calls == []                             # nothing sent until the click


def upload_and_identify(at, content=None, name="my_palm.png"):
    at.file_uploader[0].upload(name, content if content is not None else png_bytes(), "image/png").run()
    if len(at.button):
        at.button[0].click().run()
    return at


def test_identify_shows_top1_confidence_and_ranked_top5(open_page, fake_api):
    at = upload_and_identify(open_page("identify"))

    assert fake_api.identify_calls[0][1] == "my_palm.png"            # the uploaded file is sent
    assert "Image analysis completed." in texts(at.success)
    assert "Sabal palmetto" in texts(at.subheader)                   # slug shown as a readable name
    assert at.metric[0].value == "62.0%"
    shown = [m for m in texts(at.markdown) if "%" in m]
    assert shown == ["Sabal palmetto: 62.0%", "Sabal minor: 21.0%", "Serenoa repens: 9.0%"]
    assert not at.warning                                            # real prediction: no demo banner


def test_identify_flags_demonstration_results(open_page, fake_api):
    fake_api.identify_result = {**PREDICTION, "mock": True}
    at = upload_and_identify(open_page("identify"))
    assert "This is a demonstration result." in texts(at.warning)


def test_identify_with_no_predictions(open_page, fake_api):
    fake_api.identify_result = {"top5": [], "mock": False}
    at = upload_and_identify(open_page("identify"))
    assert any("No predictions were returned" in w for w in texts(at.warning))


def test_identify_when_backend_is_down(open_page, fake_api):
    fake_api.identify_result = ConnectionError("api-service unreachable")
    at = upload_and_identify(open_page("identify"))

    assert not at.exception                         # the page handles it instead of crashing
    assert any("currently unavailable" in e for e in texts(at.error))


def test_invalid_image_is_rejected_before_calling_the_backend(open_page, fake_api):
    at = upload_and_identify(open_page("identify"), content=b"not really a png")

    assert "Invalid image. Please upload a valid image." in texts(at.error)
    assert fake_api.identify_calls == []


# --- ask PalmPal (chat) ----------------------------------------------------

def test_chat_starts_with_an_example_question(open_page):
    at = open_page("chat")
    assert any("Try asking" in i for i in texts(at.info))


def ask(at, question):
    at.chat_input[0].set_value(question).run()
    return at


def test_chat_answer_sources_and_history(open_page, fake_api):
    at = ask(open_page("chat"), "  What is a cabbage palm?  ")

    assert fake_api.chat_calls == ["What is a cabbage palm?"]        # whitespace trimmed
    messages = at.session_state["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == "Sabal palmetto is the state tree of Florida."
    assert messages[1]["sources"] == ["palm_01_sabal_palmetto.txt"]
    assert "1. palm_01_sabal_palmetto.txt" in texts(at.caption)      # listed under Retrieved Sources


@pytest.mark.parametrize("result, expected_caption, expect_demo_warning", [
    ({"answer": "Yes.", "sources": []}, "No sources were returned.", False),
    ({"answer": "Yes.", "sources": None, "mock": True}, "No sources were returned.", True),
    ({"answer": "", "sources": ["a.txt"]}, "1. a.txt", False),       # empty answer -> fallback text
])
def test_chat_answer_variants(open_page, fake_api, result, expected_caption, expect_demo_warning):
    fake_api.chat_result = result
    at = ask(open_page("chat"), "Is it cold hardy?")

    assert expected_caption in texts(at.caption)
    assert ("This is a demonstration response." in texts(at.warning)) is expect_demo_warning
    if not result["answer"]:
        assert at.session_state["messages"][-1]["content"] == "No answer was returned."


def test_blank_question_is_not_sent(open_page, fake_api):
    at = ask(open_page("chat"), "   ")

    assert "Please enter a valid question." in texts(at.warning)
    assert fake_api.chat_calls == [] and at.session_state["messages"] == []


def test_chat_when_backend_is_down(open_page, fake_api):
    fake_api.chat_result = TimeoutError("rag-api timed out")
    at = ask(open_page("chat"), "Hello?")

    assert not at.exception
    assert any("currently unavailable" in e for e in texts(at.error))
    assert [m["role"] for m in at.session_state["messages"]] == ["user"]   # no fake assistant reply


def test_history_is_redrawn_and_can_be_cleared(open_page, fake_api):
    at = ask(open_page("chat"), "First question")
    at = ask(at, "Second question")
    assert len(at.session_state["messages"]) == 4
    assert len(at.chat_message) == 4                  # earlier turns are redrawn on every rerun

    at.sidebar.button[0].click().run()                # "Clear Conversation"

    assert at.session_state["messages"] == []
    assert any("Try asking" in i for i in texts(at.info))
