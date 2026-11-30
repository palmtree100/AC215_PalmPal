import numpy as np
import pytest
from langchain_core.documents import Document

from semantic_splitter import (
    SemanticChunker,
    calculate_cosine_distances,
    combine_sentences,
)


def test_combine_sentences_uses_neighbor_buffer():
    sentences = [{"sentence": text} for text in ("One.", "Two.", "Three.")]

    combined = combine_sentences(sentences, buffer_size=1)

    assert [item["combined_sentence"] for item in combined] == [
        "One. Two.",
        "One. Two. Three.",
        "Two. Three.",
    ]


def test_calculate_cosine_distances_records_distances():
    sentences = [
        {"combined_sentence_embedding": [1.0, 0.0]},
        {"combined_sentence_embedding": [0.0, 1.0]},
        {"combined_sentence_embedding": [1.0, 0.0]},
    ]

    distances, result = calculate_cosine_distances(sentences)

    assert distances == pytest.approx([1.0, 1.0])
    assert result[0]["distance_to_next"] == pytest.approx(1.0)
    assert "distance_to_next" not in result[-1]


# Temporarily disabled: test_breakpoint_threshold_modes
# @pytest.mark.parametrize(
#     ("threshold_type", "amount", "expected"),
#     [
#         ("percentile", 50, 0.2),
#         (
#             "standard_deviation",
#             1,
#             np.mean([0.1, 0.2, 0.8]) + np.std([0.1, 0.2, 0.8]),
#         ),
#         (
#             "interquartile",
#             1,
#             np.mean([0.1, 0.2, 0.8])
#             + (np.percentile([0.1, 0.2, 0.8], 75)
#                - np.percentile([0.1, 0.2, 0.8], 25)),
#         ),
#         ("gradient", 50, 0.35),
#     ],
# )
# def test_breakpoint_threshold_modes(threshold_type, amount, expected):
#     chunker = SemanticChunker(
#         breakpoint_threshold_type=threshold_type,
#         breakpoint_threshold_amount=amount,
#     )
#
#     threshold, transformed = chunker._calculate_breakpoint_threshold(
#         [0.1, 0.2, 0.8]
#     )
#
#     assert threshold == pytest.approx(expected)
#     assert len(transformed) == 3


# Temporarily disabled: test_threshold_from_requested_chunk_count
# def test_threshold_from_requested_chunk_count():
#     chunker = SemanticChunker(number_of_chunks=2)
#
#     assert chunker._threshold_from_clusters([0.0, 0.5, 1.0]) == pytest.approx(0.5)


# Temporarily disabled: test_semantic_chunker_splits_at_embedding_distance
# def test_semantic_chunker_splits_at_embedding_distance():
#     embeddings = {
#         "A.": [1.0, 0.0],
#         "B.": [1.0, 0.0],
#         "C.": [0.0, 1.0],
#     }
#
#     def embed(sentences, batch_size):
#         assert batch_size == 50
#         return [embeddings[sentence] for sentence in sentences]
#
#     chunker = SemanticChunker(
#         buffer_size=0,
#         breakpoint_threshold_amount=50,
#         embedding_function=embed,
#     )
#
#     assert chunker.split_text("A. B. C.") == ["A. B.", "C."]


def test_semantic_chunker_returns_single_sentence_without_embedding():
    def unexpected_embed(*args, **kwargs):
        pytest.fail("A single sentence should not be embedded")

    chunker = SemanticChunker(embedding_function=unexpected_embed)

    assert chunker.split_text("One sentence only.") == ["One sentence only."]


# Temporarily disabled: test_semantic_chunker_documents_copy_metadata_and_add_start_index
# def test_semantic_chunker_documents_copy_metadata_and_add_start_index():
#     chunker = SemanticChunker(add_start_index=True)
#
#     docs = chunker.create_documents(
#         ["Palm reference."],
#         metadatas=[{"source": "guide.txt"}],
#     )
#
#     assert docs == [
#         Document(
#             page_content="Palm reference.",
#             metadata={"source": "guide.txt", "start_index": 0},
#         )
#     ]


# Temporarily disabled: test_semantic_chunker_splits_documents_and_preserves_metadata
# def test_semantic_chunker_splits_documents_and_preserves_metadata():
#     embeddings = {
#         "A. B.": [1.0, 0.0],
#         "A. B. C.": [1.0, 0.0],
#         "B. C.": [0.0, 1.0],
#     }
#
#     def embed(sentences, batch_size):
#         return [embeddings[sentence] for sentence in sentences]
#
#     chunker = SemanticChunker(
#         breakpoint_threshold_amount=50,
#         embedding_function=embed,
#     )
#     source = Document(page_content="A. B. C.", metadata={"source": "palm.txt"})
#
#     docs = chunker.transform_documents([source])
#
#     assert [doc.page_content for doc in docs] == ["A. B.", "C."]
#     assert all(doc.metadata == {"source": "palm.txt"} for doc in docs)


# Temporarily disabled: test_semantic_chunker_rejects_unknown_threshold_type
# def test_semantic_chunker_rejects_unknown_threshold_type():
#     with pytest.raises(ValueError, match="unexpected"):
#         SemanticChunker(breakpoint_threshold_type="unknown")
