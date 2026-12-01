from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import api
import cli


@pytest.mark.integration
def test_chat_endpoint_runs_retrieval_and_returns_grounded_answer(monkeypatch):
    collection = Mock()
    collection.count.return_value = 2
    collection.query.return_value = {
        "documents": [["Manila palms grow up to about ten meters."]],
        "metadatas": [[{"source": "manila-palm-guide.txt"}]],
    }
    chroma_client = Mock(get_collection=Mock(return_value=collection))
    monkeypatch.setattr(
        cli.chromadb,
        "HttpClient",
        Mock(return_value=chroma_client),
    )
    monkeypatch.setattr(
        cli,
        "generate_query_embedding",
        Mock(return_value=[0.1, 0.2]),
    )
    generate_content = Mock(
        return_value=SimpleNamespace(text="They can grow to about ten meters.")
    )
    monkeypatch.setattr(
        cli.llm_client.models,
        "generate_content",
        generate_content,
    )

    response = TestClient(api.app).post(
        "/api/chat",
        json={"question": "How tall can Manila palms grow?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "They can grow to about ten meters.",
        "sources": ["manila-palm-guide.txt"],
        "mock": False,
    }
    collection.query.assert_called_once_with(
        query_embeddings=[[0.1, 0.2]],
        n_results=2,
        include=["documents", "metadatas"],
    )
    assert "Manila palms grow up to about ten meters." in (
        generate_content.call_args.kwargs["contents"]
    )
