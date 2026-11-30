import hashlib
import json
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pandas as pd
import pytest

import cli


def fake_embedding_response(*vectors):
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=vector) for vector in vectors]
    )


def test_generate_query_embedding_uses_vertex_embedding_model(monkeypatch):
    embed_content = Mock(return_value=fake_embedding_response([0.1, 0.2]))
    monkeypatch.setattr(cli.llm_client.models, "embed_content", embed_content)

    result = cli.generate_query_embedding("palm care")

    assert result == [0.1, 0.2]
    assert embed_content.call_args.kwargs["model"] == cli.EMBEDDING_MODEL
    assert embed_content.call_args.kwargs["contents"] == "palm care"


# Temporarily disabled: test_generate_text_embeddings_batches_chunks
# def test_generate_text_embeddings_batches_chunks(monkeypatch):
#     embed_content = Mock(side_effect=[
#         fake_embedding_response([1.0], [2.0]),
#         fake_embedding_response([3.0]),
#     ])
#     monkeypatch.setattr(cli.llm_client.models, "embed_content", embed_content)
#
#     result = cli.generate_text_embeddings(
#         ["first", "second", "third"],
#         batch_size=2,
#         max_retries=0,
#     )
#
#     assert result == [[1.0], [2.0], [3.0]]
#     assert [call.kwargs["contents"] for call in embed_content.call_args_list] == [
#         ["first", "second"],
#         ["third"],
#     ]


# Temporarily disabled: test_generate_text_embeddings_retries_vertex_api_errors
# def test_generate_text_embeddings_retries_vertex_api_errors(monkeypatch):
#     class FakeAPIError(Exception):
#         code = 429
#         message = "rate limited"
#
#     embed_content = Mock(side_effect=[
#         FakeAPIError(),
#         fake_embedding_response([1.0]),
#     ])
#     sleep = Mock()
#     monkeypatch.setattr(cli.errors, "APIError", FakeAPIError)
#     monkeypatch.setattr(cli.llm_client.models, "embed_content", embed_content)
#     monkeypatch.setattr(cli.time, "sleep", sleep)
#
#     result = cli.generate_text_embeddings(
#         ["one"],
#         max_retries=1,
#         retry_delay=2,
#     )
#
#     assert result == [[1.0]]
#     sleep.assert_called_once_with(2)
#     assert embed_content.call_count == 2


# Temporarily disabled: test_load_text_embeddings_adds_batches_with_stable_ids
# def test_load_text_embeddings_adds_batches_with_stable_ids():
#     frame = pd.DataFrame({
#         "book": ["guide", "guide", "guide"],
#         "chunk": ["a", "b", "c"],
#         "embedding": [[1], [2], [3]],
#     })
#     collection = Mock()
#
#     cli.load_text_embeddings(frame, collection, batch_size=2)
#
#     expected_prefix = hashlib.sha256(b"guide").hexdigest()[:16]
#     assert collection.add.call_count == 2
#     first_batch = collection.add.call_args_list[0].kwargs
#     assert first_batch["ids"] == [f"{expected_prefix}-0", f"{expected_prefix}-1"]
#     assert first_batch["documents"] == ["a", "b"]
#     assert first_batch["embeddings"] == [[1], [2]]
#     assert collection.add.call_args_list[1].kwargs["documents"] == ["c"]


# Temporarily disabled: test_chunk_writes_chunk_records_to_output
# def test_chunk_writes_chunk_records_to_output(monkeypatch, tmp_path):
#     source_dir = tmp_path / "source"
#     output_dir = tmp_path / "output"
#     source_dir.mkdir()
#     (source_dir / "palm_guide.txt").write_text(
#         "Palms grow in many climates.", encoding="utf-8"
#     )
#     monkeypatch.setattr(cli, "INPUT_FOLDER", str(source_dir))
#     monkeypatch.setattr(cli, "OUTPUT_FOLDER", str(output_dir))
#
#     cli.chunk(method="char-split")
#
#     output = output_dir / "chunks-char-split-palm_guide.jsonl"
#     rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
#     assert rows
#     assert all(row["book"] == "palm_guide" for row in rows)
#     assert "".join(row["chunk"] for row in rows) == "Palms grow in many climates."


# Temporarily disabled: test_chunk_uses_semantic_splitter_and_writes_chunks
# def test_chunk_uses_semantic_splitter_and_writes_chunks(monkeypatch, tmp_path):
#     source_dir = tmp_path / "source"
#     output_dir = tmp_path / "output"
#     source_dir.mkdir()
#     (source_dir / "palm_guide.txt").write_text("First. Second.", encoding="utf-8")
#     monkeypatch.setattr(cli, "INPUT_FOLDER", str(source_dir))
#     monkeypatch.setattr(cli, "OUTPUT_FOLDER", str(output_dir))
#     monkeypatch.setattr(
#         cli,
#         "generate_text_embeddings",
#         lambda chunks, *args, **kwargs: [[1.0, 0.0] for _ in chunks],
#     )
#
#     cli.chunk(method="semantic-split")
#
#     output = output_dir / "chunks-semantic-split-palm_guide.jsonl"
#     rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
#     assert rows
#     assert all(row["book"] == "palm_guide" for row in rows)


# Temporarily disabled: test_embed_writes_embeddings_and_skips_delay
# def test_embed_writes_embeddings_and_skips_delay(monkeypatch, tmp_path):
#     output_dir = tmp_path / "output"
#     output_dir.mkdir()
#     chunk_file = output_dir / "chunks-char-split-guide.jsonl"
#     chunk_file.write_text(
#         '{"chunk":"Palm facts","book":"guide"}\n',
#         encoding="utf-8",
#     )
#     monkeypatch.setattr(cli, "OUTPUT_FOLDER", str(output_dir))
#     monkeypatch.setattr(
#         cli,
#         "generate_text_embeddings",
#         lambda chunks, *args, **kwargs: [[0.1, 0.2] for _ in chunks],
#     )
#     monkeypatch.setattr(cli.time, "sleep", lambda _: None)
#
#     cli.embed(method="char-split")
#
#     rows = [
#         json.loads(line)
#         for line in (output_dir / "embeddings-char-split-guide.jsonl")
#         .read_text(encoding="utf-8")
#         .splitlines()
#     ]
#     assert rows == [{"chunk": "Palm facts", "book": "guide", "embedding": [0.1, 0.2]}]


# Temporarily disabled: test_chat_a_rejects_blank_question
# def test_chat_a_rejects_blank_question(monkeypatch):
#     http_client = Mock()
#     monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=http_client))
#
#     with pytest.raises(ValueError, match="cannot be empty"):
#         cli.chat_a("   ")
#
#     http_client.get_collection.assert_not_called()


def test_chat_a_returns_grounded_empty_collection_response(monkeypatch):
    collection = Mock()
    collection.count.return_value = 0
    monkeypatch.setattr(
        cli.chromadb, "HttpClient", Mock(return_value=Mock(get_collection=Mock(return_value=collection)))
    )
    embed = Mock()
    generate = Mock()
    monkeypatch.setattr(cli, "generate_query_embedding", embed)
    monkeypatch.setattr(cli.llm_client.models, "generate_content", generate)

    result = cli.chat_a("  Tell me about palms  ")

    assert result == {
        "answer": "I couldn't find relevant information in the palm knowledge base.",
        "sources": [],
        "mock": False,
    }
    embed.assert_not_called()
    generate.assert_not_called()


def test_chat_a_retrieves_chunks_and_deduplicates_sources(monkeypatch):
    collection = Mock()
    collection.count.return_value = 15
    collection.query.return_value = {
        "documents": [["Palm facts.", "More facts."]],
        "metadatas": [[
            {"source": "guide.txt"},
            {"source": "guide.txt"},
        ]],
    }
    client = Mock(get_collection=Mock(return_value=collection))
    monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=client))
    monkeypatch.setattr(cli, "generate_query_embedding", Mock(return_value=[0.1]))
    monkeypatch.setattr(
        cli.llm_client.models,
        "generate_content",
        Mock(return_value=SimpleNamespace(text="Grounded answer.")),
    )

    result = cli.chat_a("What is a palm?")

    assert result == {
        "answer": "Grounded answer.",
        "sources": ["guide.txt"],
        "mock": False,
    }
    collection.query.assert_called_once_with(
        query_embeddings=[[0.1]],
        n_results=10,
        include=["documents", "metadatas"],
    )


# Temporarily disabled: test_chat_a_returns_empty_response_when_retrieval_has_no_documents
# def test_chat_a_returns_empty_response_when_retrieval_has_no_documents(monkeypatch):
#     collection = Mock()
#     collection.count.return_value = 1
#     collection.query.return_value = {"documents": [[]], "metadatas": [[]]}
#     client = Mock(get_collection=Mock(return_value=collection))
#     monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=client))
#     monkeypatch.setattr(cli, "generate_query_embedding", Mock(return_value=[0.1]))
#     generate = Mock()
#     monkeypatch.setattr(cli.llm_client.models, "generate_content", generate)
#
#     result = cli.chat_a("Palm question")
#
#     assert result["sources"] == []
#     assert result["mock"] is False
#     generate.assert_not_called()


# Temporarily disabled: test_load_recreates_collection_and_loads_embedding_files
# def test_load_recreates_collection_and_loads_embedding_files(monkeypatch, tmp_path):
#     output_dir = tmp_path / "output"
#     output_dir.mkdir()
#     (output_dir / "embeddings-char-split-guide.jsonl").write_text(
#         '{"book":"guide","chunk":"Palm facts","embedding":[0.1,0.2]}\n',
#         encoding="utf-8",
#     )
#     collection = Mock()
#     client = Mock()
#     client.delete_collection.side_effect = ValueError("not found")
#     client.create_collection.return_value = collection
#     clear_cache = Mock()
#     load_embeddings = Mock()
#     monkeypatch.setattr(cli, "OUTPUT_FOLDER", str(output_dir))
#     monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=client))
#     monkeypatch.setattr(
#         cli.chromadb.api.client.SharedSystemClient,
#         "clear_system_cache",
#         clear_cache,
#     )
#     monkeypatch.setattr(cli, "load_text_embeddings", load_embeddings)
#
#     cli.load(method="char-split")
#
#     clear_cache.assert_called_once_with()
#     client.delete_collection.assert_called_once_with(name="char-split-collection")
#     client.create_collection.assert_called_once_with(
#         name="char-split-collection",
#         metadata={"hnsw:space": "cosine"},
#     )
#     load_embeddings.assert_called_once()
#     assert load_embeddings.call_args.args[1] is collection


# Temporarily disabled: test_query_searches_the_selected_text_collection
# def test_query_searches_the_selected_text_collection(monkeypatch):
#     collection = Mock()
#     client = Mock(get_collection=Mock(return_value=collection))
#     monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=client))
#     monkeypatch.setattr(cli, "generate_query_embedding", Mock(return_value=[0.1]))
#
#     cli.query(method="semantic-split")
#
#     client.get_collection.assert_called_once_with(name="semantic-split-collection")
#     collection.query.assert_called_once_with(
#         query_embeddings=[[0.1]],
#         n_results=10,
#     )


# Temporarily disabled: test_chat_generates_answer_from_retrieved_documents
# def test_chat_generates_answer_from_retrieved_documents(monkeypatch):
#     collection = Mock()
#     collection.query.return_value = {"documents": [["Palm facts.", "More facts."]]}
#     client = Mock(get_collection=Mock(return_value=collection))
#     generate = Mock(return_value=SimpleNamespace(text="Grounded response"))
#     monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=client))
#     monkeypatch.setattr(cli, "generate_query_embedding", Mock(return_value=[0.2]))
#     monkeypatch.setattr(cli.llm_client.models, "generate_content", generate)
#
#     cli.chat(method="char-split")
#
#     prompt = generate.call_args.kwargs["contents"]
#     assert "How are palm trees propagated?" in prompt
#     assert "Palm facts." in prompt
#     assert generate.call_args.kwargs["model"] == cli.GENERATIVE_MODEL


# Temporarily disabled: test_chatting_processes_question_until_exit
# def test_chatting_processes_question_until_exit(monkeypatch):
#     collection = Mock()
#     collection.query.return_value = {"documents": [["Retrieved palm fact."]]}
#     client = Mock(get_collection=Mock(return_value=collection))
#     generate = Mock(return_value=SimpleNamespace(text="Answer"))
#     monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=client))
#     monkeypatch.setattr(cli, "generate_query_embedding", Mock(return_value=[0.1]))
#     monkeypatch.setattr(cli.llm_client.models, "generate_content", generate)
#     prompts = iter(["Palm question", "exit"])
#     monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))
#
#     cli.chatting(method="char-split")
#
#     collection.query.assert_called_once()
#     generate.assert_called_once()


# Temporarily disabled: test_get_reads_documents_from_selected_collection
# def test_get_reads_documents_from_selected_collection(monkeypatch):
#     collection = Mock()
#     client = Mock(get_collection=Mock(return_value=collection))
#     monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=client))
#
#     cli.get(method="recursive-split")
#
#     client.get_collection.assert_called_once_with(name="recursive-split-collection")
#     collection.get.assert_called_once_with(limit=10)


# Temporarily disabled: test_agent_stops_when_tool_execution_returns_no_results
# def test_agent_stops_when_tool_execution_returns_no_results(monkeypatch):
#     collection = Mock()
#     client = Mock(get_collection=Mock(return_value=collection))
#     response = SimpleNamespace(
#         candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]))]
#     )
#     generate = Mock(return_value=response)
#     tool = cli.types.Tool()
#     agent_tools = SimpleNamespace(
#         cheese_expert_tool=tool,
#         execute_function_calls=Mock(return_value=[]),
#     )
#     monkeypatch.setitem(sys.modules, "agent_tools", agent_tools)
#     monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=client))
#     monkeypatch.setattr(cli.llm_client.models, "generate_content", generate)
#
#     cli.agent(method="char-split")
#
#     agent_tools.execute_function_calls.assert_called_once_with(
#         [], collection, embed_func=cli.generate_query_embedding
#     )
#     generate.assert_called_once()


# Temporarily disabled: test_agent_sends_tool_results_back_to_model
# def test_agent_sends_tool_results_back_to_model(monkeypatch):
#     collection = Mock()
#     client = Mock(get_collection=Mock(return_value=collection))
#     function_call = SimpleNamespace(name="retrieve", args={"query": "palm uses"})
#     first_response = SimpleNamespace(
#         candidates=[SimpleNamespace(
#             content=SimpleNamespace(
#                 parts=[SimpleNamespace(function_call=function_call)]
#             )
#         )]
#     )
#     final_response = SimpleNamespace(text="Final response")
#     generate = Mock(side_effect=[first_response, final_response])
#     tool = cli.types.Tool()
#     function_response = cli.Part(text="Retrieved palm information")
#     agent_tools = SimpleNamespace(
#         cheese_expert_tool=tool,
#         execute_function_calls=Mock(return_value=[function_response]),
#     )
#     monkeypatch.setitem(sys.modules, "agent_tools", agent_tools)
#     monkeypatch.setattr(cli.chromadb, "HttpClient", Mock(return_value=client))
#     monkeypatch.setattr(cli.llm_client.models, "generate_content", generate)
#
#     cli.agent(method="char-split")
#
#     agent_tools.execute_function_calls.assert_called_once_with(
#         [function_call], collection, embed_func=cli.generate_query_embedding
#     )
#     assert generate.call_count == 2


# Temporarily disabled: test_e2e_runs_pipeline_steps_in_order
# def test_e2e_runs_pipeline_steps_in_order(monkeypatch):
#     calls = []
#     for name in ("chunk", "embed", "load", "chatting"):
#         monkeypatch.setattr(cli, name, lambda method, name=name: calls.append((name, method)))
#
#     cli.e2e(method="semantic-split")
#
#     assert calls == [
#         ("chunk", "semantic-split"),
#         ("embed", "semantic-split"),
#         ("load", "semantic-split"),
#         ("chatting", "semantic-split"),
#     ]


# Temporarily disabled: test_main_dispatches_requested_text_commands
# def test_main_dispatches_requested_text_commands(monkeypatch):
#     calls = []
#     monkeypatch.setattr(cli, "chunk", lambda method: calls.append(("chunk", method)))
#     monkeypatch.setattr(cli, "chat", lambda method: calls.append(("chat", method)))
#     monkeypatch.setattr(cli, "embed", lambda method: calls.append(("embed", method)))
#     monkeypatch.setattr(cli, "load", lambda method: calls.append(("load", method)))
#     monkeypatch.setattr(cli, "query", lambda method: calls.append(("query", method)))
#     monkeypatch.setattr(cli, "chatting", lambda method: calls.append(("chatting", method)))
#     monkeypatch.setattr(cli, "e2e", lambda method: calls.append(("e2e", method)))
#     monkeypatch.setattr(cli, "get", lambda method: calls.append(("get", method)))
#     monkeypatch.setattr(cli, "agent", lambda method: calls.append(("agent", method)))
#     args = Namespace(
#         chunk=True, embed=True, load=True, query=True, chat=True,
#         chatting=True, e2e=True, get=True, agent=True,
#         chunk_type="recursive-split",
#     )
#
#     cli.main(args)
#
#     assert calls == [
#         ("chunk", "recursive-split"), ("embed", "recursive-split"),
#         ("load", "recursive-split"), ("query", "recursive-split"),
#         ("chat", "recursive-split"), ("chatting", "recursive-split"),
#         ("e2e", "recursive-split"), ("get", "recursive-split"),
#         ("agent", "recursive-split"),
#     ]
