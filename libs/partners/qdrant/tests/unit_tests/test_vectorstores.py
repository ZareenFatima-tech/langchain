import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient, models

from langchain_qdrant import QdrantVectorStore


def _make_store() -> QdrantVectorStore:
    client = QdrantClient(":memory:")
    client.create_collection(
        "test",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )
    return QdrantVectorStore(
        client=client,
        collection_name="test",
        embedding=DeterministicFakeEmbedding(size=4),
    )


@pytest.mark.parametrize("ids", [None, []])
def test_delete_without_ids_returns_false(ids: list[str] | None) -> None:
    """Deleting with no ids is a no-op returning False, not an error."""
    store = _make_store()
    assert store.delete(ids=ids) is False


def test_delete_with_ids_still_deletes() -> None:
    store = _make_store()
    ids = store.add_texts(["hello"], ids=["00000000-0000-0000-0000-000000000001"])
    assert store.delete(ids=ids) is True
