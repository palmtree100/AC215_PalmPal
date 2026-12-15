import pytest

from tests.conftest import PREDICTION, png_bytes, texts


def test_unified_interface(open_page):
    at = open_page()
    assert not at.exception
    assert "🌴 PalmPal" in texts(at.title)
    assert len(at.chat_input) == 1
    assert any("Try asking" in i for i in texts(at.info))


def test_text_chat(open_page, fake_api, submit_prompt):
    at = submit_prompt(open_page(), "What is a cabbage palm?")
    assert not at.exception
    assert fake_api.chat_calls == ["What is a cabbage palm?"]
    messages = at.session_state["messages"]
    assert len(messages) == 2
    assert messages[-1]["sources"] == [
        "palm_01_sabal_palmetto.txt"
    ]


@pytest.mark.parametrize("question", [
    "",
    "What is this plant?",
    "What's this plant?",
])
def test_identification_only(
    open_page, fake_api, submit_prompt, question
):
    at = submit_prompt(open_page(), question, png_bytes())
    assert not at.exception
    assert len(fake_api.identify_calls) == 1
    assert fake_api.chat_calls == []

    messages = at.session_state["messages"]
    assert messages[0]["thumbnail"]
    assert messages[-1]["predictions"] == PREDICTION["top5"]
    assert "62.0%" in messages[-1]["content"]


def test_image_and_question(
    open_page, fake_api, submit_prompt
):
    at = submit_prompt(
        open_page(), "How should I water it?", png_bytes()
    )
    assert not at.exception
    assert len(fake_api.identify_calls) == 1
    assert len(fake_api.chat_calls) == 1
    assert "Sabal palmetto" in fake_api.chat_calls[-1]


def test_contextual_followup(
    open_page, fake_api, submit_prompt
):
    at = submit_prompt(
        open_page(), "What is this plant?", png_bytes()
    )
    at = submit_prompt(at, "How often should I water it?")
    assert not at.exception
    assert "Sabal palmetto" in fake_api.chat_calls[-1]
    assert "How often should I water it?" in fake_api.chat_calls[-1]
    assert at.session_state["messages"][0]["thumbnail"]


def test_text_history(
    open_page, fake_api, submit_prompt
):
    at = submit_prompt(open_page(), "What is a cabbage palm?")
    at = submit_prompt(at, "Where does it grow?")
    assert "What is a cabbage palm?" in fake_api.chat_calls[-1]
    assert "Where does it grow?" in fake_api.chat_calls[-1]
    # Real line breaks between turns, not a literal backslash-n
    assert "\\n" not in fake_api.chat_calls[-1]
    assert "\nPrevious conversation:" in fake_api.chat_calls[-1]


def test_invalid_image(
    open_page, fake_api, submit_prompt
):
    at = submit_prompt(open_page(), "", b"invalid image")
    assert any("Invalid image" in e for e in texts(at.error))
    assert fake_api.identify_calls == []


def test_no_predictions(
    open_page, fake_api, submit_prompt
):
    fake_api.identify_result = {"top5": []}
    at = submit_prompt(open_page(), "", png_bytes())
    assert any(
        "No predictions" in w for w in texts(at.warning)
    )


def test_mock_prediction(
    open_page, fake_api, submit_prompt
):
    fake_api.identify_result = {**PREDICTION, "mock": True}
    at = submit_prompt(open_page(), "", png_bytes())
    assert any("demonstration" in w for w in texts(at.warning))


def test_vision_failure(
    open_page, fake_api, submit_prompt
):
    fake_api.identify_result = ConnectionError("Unavailable")
    at = submit_prompt(open_page(), "", png_bytes())
    assert not at.exception
    assert any(
        "currently unavailable" in e for e in texts(at.error)
    )


def test_rag_failure(
    open_page, fake_api, submit_prompt
):
    fake_api.chat_result = TimeoutError("Unavailable")
    at = submit_prompt(open_page(), "Hello")
    assert not at.exception
    assert any(
        "currently unavailable" in e for e in texts(at.error)
    )


def test_clear_history(
    open_page, fake_api, submit_prompt
):
    at = submit_prompt(open_page(), "Hello")
    at.sidebar.button[0].click().run()
    assert at.session_state["messages"] == []


def test_empty_input(
    open_page, fake_api, submit_prompt
):
    at = submit_prompt(open_page(), "   ")
    assert fake_api.chat_calls == []
    assert fake_api.identify_calls == []
    assert at.session_state["messages"] == []


@pytest.mark.parametrize("result, caption", [
    ({"answer": "Yes.", "sources": []},
     "No sources were returned."),
    ({"answer": "Yes.", "sources": None},
     "No sources were returned."),
    ({"answer": "", "sources": ["a.txt"]},
     "1. a.txt"),
])
def test_answer_variants(
    open_page, fake_api, submit_prompt, result, caption
):
    fake_api.chat_result = result
    at = submit_prompt(open_page(), "Tell me about palms")
    assert caption in texts(at.caption)
    if not result["answer"]:
        assert at.session_state["messages"][-1]["content"] == (
            "No answer was returned."
        )
