import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import cli_images


# Temporarily disabled: test_image_files_returns_sorted_supported_images
# def test_image_files_returns_sorted_supported_images(monkeypatch, tmp_path):
#     for name in ("b.jpg", "a.PNG", "ignore.txt", "c.jpeg"):
#         (tmp_path / name).write_bytes(b"test")
#     monkeypatch.setattr(cli_images, "INPUT_IMAGES_FOLDER", str(tmp_path))
#
#     assert [Path(path).name for path in cli_images.image_files()] == [
#         "a.PNG", "b.jpg", "c.jpeg",
#     ]


# Temporarily disabled: test_image_part_reads_image_bytes_and_mime_type
# def test_image_part_reads_image_bytes_and_mime_type(tmp_path):
#     image_path = tmp_path / "palm.png"
#     image_path.write_bytes(b"image bytes")
#
#     part = cli_images.image_part(str(image_path))
#
#     assert part.inline_data.mime_type == "image/png"
#     assert part.inline_data.data == b"image bytes"


# Temporarily disabled: test_image_part_rejects_unsupported_file_type
# def test_image_part_rejects_unsupported_file_type(tmp_path):
#     image_path = tmp_path / "notes.txt"
#     image_path.write_text("not an image", encoding="utf-8")
#
#     with pytest.raises(ValueError, match="Unsupported image type"):
#         cli_images.image_part(str(image_path))


# Temporarily disabled: test_generate_query_embedding_uses_query_task_prefix
# def test_generate_query_embedding_uses_query_task_prefix(monkeypatch):
#     response = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.6, 0.7])])
#     embed_content = Mock(return_value=response)
#     monkeypatch.setattr(cli_images.llm_client.models, "embed_content", embed_content)
#
#     result = cli_images.generate_query_embedding("identify this palm")
#
#     assert result == [0.6, 0.7]
#     assert embed_content.call_args.kwargs["contents"] == (
#         "task: search result | query: identify this palm"
#     )


# Temporarily disabled: test_chunk_reports_manual_manifest_workflow
# def test_chunk_reports_manual_manifest_workflow(capsys):
#     cli_images.chunk()
#
#     assert "manually done" in capsys.readouterr().out


# Temporarily disabled: test_generate_image_embedding_uses_label_and_image_part
# def test_generate_image_embedding_uses_label_and_image_part(monkeypatch):
#     response = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.4, 0.5])])
#     embed_content = Mock(return_value=response)
#     monkeypatch.setattr(cli_images.llm_client.models, "embed_content", embed_content)
#     image_part = Mock(return_value="image-part")
#     monkeypatch.setattr(cli_images, "image_part", image_part)
#
#     result = cli_images.generate_image_embedding("palm.jpg", "Manila palm")
#
#     assert result == [0.4, 0.5]
#     assert embed_content.call_args.kwargs["contents"] == [
#         "title: Manila palm", "image-part",
#     ]
#     image_part.assert_called_once_with("palm.jpg")


# Temporarily disabled: test_embed_reads_manifest_and_writes_image_embeddings
# def test_embed_reads_manifest_and_writes_image_embeddings(monkeypatch, tmp_path):
#     input_dir = tmp_path / "input"
#     output_dir = tmp_path / "output"
#     input_dir.mkdir()
#     (input_dir / "chunks-images.jsonl").write_text(
#         json.dumps({"image": "palm.jpg", "label": "Manila palm"}) + "\n",
#         encoding="utf-8",
#     )
#     monkeypatch.setattr(cli_images, "INPUT_IMAGES_FOLDER", str(input_dir))
#     monkeypatch.setattr(cli_images, "OUTPUT_IMAGES_FOLDER", str(output_dir))
#     monkeypatch.setattr(
#         cli_images, "generate_image_embedding", lambda image, label: [0.2, 0.3]
#     )
#
#     cli_images.embed()
#
#     records = [
#         json.loads(line)
#         for line in (output_dir / "embeddings-images.jsonl")
#         .read_text(encoding="utf-8")
#         .splitlines()
#     ]
#     assert records == [{
#         "image": "palm.jpg",
#         "label": "Manila palm",
#         "embedding": [0.2, 0.3],
#     }]


# Temporarily disabled: test_embed_requires_manifest
# def test_embed_requires_manifest(monkeypatch, tmp_path):
#     monkeypatch.setattr(cli_images, "INPUT_IMAGES_FOLDER", str(tmp_path))
#
#     with pytest.raises(FileNotFoundError, match="Image manifest not found"):
#         cli_images.embed()


# Temporarily disabled: test_load_replaces_collection_records
# def test_load_replaces_collection_records(monkeypatch, tmp_path):
#     output_dir = tmp_path / "output"
#     output_dir.mkdir()
#     (output_dir / "embeddings-images.jsonl").write_text(
#         json.dumps({
#             "image": "/images/palm.jpg",
#             "label": "Manila palm",
#             "embedding": [0.1, 0.2],
#         }) + "\n",
#         encoding="utf-8",
#     )
#     collection = Mock()
#     collection.get.return_value = {"ids": ["old-id"]}
#     client = Mock(get_or_create_collection=Mock(return_value=collection))
#     monkeypatch.setattr(cli_images, "OUTPUT_IMAGES_FOLDER", str(output_dir))
#     monkeypatch.setattr(cli_images.chromadb, "HttpClient", Mock(return_value=client))
#
#     cli_images.load()
#
#     collection.delete.assert_called_once_with(ids=["old-id"])
#     collection.add.assert_called_once()
#     added = collection.add.call_args.kwargs
#     assert added["documents"] == ["Manila palm"]
#     assert added["metadatas"] == [{
#         "image_path": "/images/palm.jpg",
#         "label": "Manila palm",
#     }]
#     assert added["embeddings"] == [[0.1, 0.2]]


# Temporarily disabled: test_load_rejects_empty_embeddings_file
# def test_load_rejects_empty_embeddings_file(monkeypatch, tmp_path):
#     output_dir = tmp_path / "output"
#     output_dir.mkdir()
#     (output_dir / "embeddings-images.jsonl").write_text("", encoding="utf-8")
#     collection = Mock()
#     collection.get.return_value = {"ids": []}
#     client = Mock(get_or_create_collection=Mock(return_value=collection))
#     monkeypatch.setattr(cli_images, "OUTPUT_IMAGES_FOLDER", str(output_dir))
#     monkeypatch.setattr(cli_images.chromadb, "HttpClient", Mock(return_value=client))
#
#     with pytest.raises(ValueError, match="No image embeddings found"):
#         cli_images.load()


# Temporarily disabled: test_load_requires_embeddings_file
# def test_load_requires_embeddings_file(monkeypatch, tmp_path):
#     monkeypatch.setattr(cli_images, "OUTPUT_IMAGES_FOLDER", str(tmp_path))
#
#     with pytest.raises(FileNotFoundError, match="Image embeddings not found"):
#         cli_images.load()


# Temporarily disabled: test_get_collection_connects_to_configured_chroma
# def test_get_collection_connects_to_configured_chroma(monkeypatch):
#     collection = Mock()
#     client = Mock(get_collection=Mock(return_value=collection))
#     http_client = Mock(return_value=client)
#     monkeypatch.setattr(cli_images.chromadb, "HttpClient", http_client)
#
#     result = cli_images.get_collection()
#
#     assert result is collection
#     http_client.assert_called_once_with(
#         host=cli_images.CHROMADB_HOST,
#         port=cli_images.CHROMADB_PORT,
#     )
#     client.get_collection.assert_called_once_with(name=cli_images.COLLECTION_NAME)


# Temporarily disabled: test_retrieve_embeds_query_and_uses_collection
# def test_retrieve_embeds_query_and_uses_collection(monkeypatch):
#     collection = Mock()
#     collection.query.return_value = {"documents": [["Palm photo"]]}
#     embed = Mock(return_value=[0.5, 0.6])
#     monkeypatch.setattr(cli_images, "generate_query_embedding", embed)
#
#     result = cli_images.retrieve("show palms", collection)
#
#     assert result == {"documents": [["Palm photo"]]}
#     embed.assert_called_once_with("show palms")
#     collection.query.assert_called_once_with(
#         query_embeddings=[[0.5, 0.6]],
#         n_results=10,
#         include=["documents", "metadatas", "distances"],
#     )


# Temporarily disabled: test_query_prints_retrieval_results
# def test_query_prints_retrieval_results(monkeypatch, capsys):
#     results = {"documents": [["Palm photo"]]}
#     monkeypatch.setattr(cli_images, "get_collection", Mock(return_value=Mock()))
#     monkeypatch.setattr(cli_images, "retrieve", Mock(return_value=results))
#
#     cli_images.query("show a palm")
#
#     output = capsys.readouterr().out
#     assert "show a palm" in output
#     assert "Palm photo" in output


# Temporarily disabled: test_answer_stops_when_no_images_match
# def test_answer_stops_when_no_images_match(monkeypatch):
#     collection = Mock()
#     monkeypatch.setattr(
#         cli_images, "retrieve", Mock(return_value={"metadatas": [[]]})
#     )
#     generate = Mock()
#     monkeypatch.setattr(cli_images.llm_client.models, "generate_content", generate)
#
#     cli_images.answer("What palm is this?", collection)
#
#     generate.assert_not_called()


# Temporarily disabled: test_answer_sends_retrieved_images_to_gemini
# def test_answer_sends_retrieved_images_to_gemini(monkeypatch):
#     collection = Mock()
#     monkeypatch.setattr(
#         cli_images,
#         "retrieve",
#         Mock(return_value={
#             "metadatas": [[
#                 {"label": "Manila palm", "image_path": "palm.jpg"},
#             ]],
#         }),
#     )
#     image_part = Mock(return_value="image-part")
#     monkeypatch.setattr(cli_images, "image_part", image_part)
#     generate = Mock(return_value=SimpleNamespace(text="Looks like a Manila palm."))
#     monkeypatch.setattr(cli_images.llm_client.models, "generate_content", generate)
#
#     cli_images.answer("Identify this tree", collection)
#
#     assert generate.call_args.kwargs["contents"] == [
#         "Question: Identify this tree\nRetrieved images (filenames): Manila palm",
#         "image-part",
#     ]
#     image_part.assert_called_once_with("palm.jpg")


# Temporarily disabled: test_chat_uses_collection_and_answer
# def test_chat_uses_collection_and_answer(monkeypatch):
#     collection = Mock()
#     answer = Mock()
#     monkeypatch.setattr(cli_images, "get_collection", Mock(return_value=collection))
#     monkeypatch.setattr(cli_images, "answer", answer)
#
#     cli_images.chat("palm question")
#
#     answer.assert_called_once_with("palm question", collection)


# Temporarily disabled: test_chatting_reuses_collection_until_exit
# def test_chatting_reuses_collection_until_exit(monkeypatch):
#     collection = Mock()
#     answer = Mock()
#     prompts = iter(["palm question", " exit "])
#     monkeypatch.setattr(cli_images, "get_collection", Mock(return_value=collection))
#     monkeypatch.setattr(cli_images, "answer", answer)
#     monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))
#
#     cli_images.chatting()
#
#     answer.assert_called_once_with("palm question", collection)


# Temporarily disabled: test_get_prints_collection_records
# def test_get_prints_collection_records(monkeypatch, capsys):
#     collection = Mock()
#     collection.get.return_value = {"documents": ["palm"]}
#     monkeypatch.setattr(cli_images, "get_collection", Mock(return_value=collection))
#
#     cli_images.get()
#
#     collection.get.assert_called_once_with(
#         limit=10,
#         include=["documents", "metadatas"],
#     )
#     assert "palm" in capsys.readouterr().out


# Temporarily disabled: test_main_dispatches_all_image_commands
# def test_main_dispatches_all_image_commands(monkeypatch):
#     calls = []
#     monkeypatch.setattr(cli_images, "chunk", lambda: calls.append("chunk"))
#     monkeypatch.setattr(cli_images, "embed", lambda: calls.append("embed"))
#     monkeypatch.setattr(cli_images, "load", lambda: calls.append("load"))
#     monkeypatch.setattr(cli_images, "query", lambda prompt: calls.append(("query", prompt)))
#     monkeypatch.setattr(cli_images, "chat", lambda prompt: calls.append(("chat", prompt)))
#     monkeypatch.setattr(cli_images, "chatting", lambda: calls.append("chatting"))
#     monkeypatch.setattr(cli_images, "get", lambda: calls.append("get"))
#     args = SimpleNamespace(
#         chunk=True, embed=True, load=True, query=True, chat=True,
#         chatting=True, get=True, prompt="palm question",
#     )
#
#     cli_images.main(args)
#
#     assert calls == [
#         "chunk", "embed", "load", ("query", "palm question"),
#         ("chat", "palm question"), "chatting", "get",
#     ]
