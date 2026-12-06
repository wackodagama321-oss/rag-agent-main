import csv
from pathlib import Path

import httpx
from qdrant_client import QdrantClient, models

from rag_agent.core.config import config
from rag_agent.schemas.chunk import Chunk


def load_chunks(path: Path) -> list[Chunk]:
    """Load text chunks; row numbers start at 1 after the header."""
    chunks = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "text" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: CSV must contain a text column")
        for row_number, row in enumerate(reader, start=1):
            text = (row.get("text") or "").strip()
            if not text:
                raise ValueError(f"{path}: Row {row_number} needs non-empty text")
            if None in row:
                raise ValueError(f"{path}: Row {row_number} has extra values; quote text containing commas")
            chunks.append(Chunk(row_number=row_number, text=text))
    if not chunks:
        raise ValueError(f"{path}: No text chunks found")
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    """Generate OpenRouter embeddings, preserving input order."""
    if not config.OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is not configured")
    response = httpx.post(
        "https://openrouter.ai/api/v1/embeddings",
        headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"},
        json={"model": config.EMBEDDING_MODEL, "input": texts, "encoding_format": "float"},
        timeout=60.0,
    )
    response.raise_for_status()
    items = sorted(response.json()["data"], key=lambda item: item["index"])
    if [item["index"] for item in items] != list(range(len(texts))):
        raise ValueError("Embedding response does not match the input texts")
    return [item["embedding"] for item in items]


class RAGService:
    """One vector per text chunk, stored only for the current session."""

    def __init__(self) -> None:
        self.client = QdrantClient(location=":memory:")

    def index(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("No chunks to index")
        vectors = embed([chunk.text for chunk in chunks])
        if self.client.collection_exists("chunks"):
            self.client.delete_collection("chunks")
        self.client.create_collection(
            collection_name="chunks",
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )
        self.client.upsert(
            collection_name="chunks",
            points=[
                models.PointStruct(id=chunk.row_number, vector=vector, payload=chunk.model_dump())
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )

    def search(self, question: str) -> list[Chunk]:
        if config.RAG_TOP_K < 1:
            raise ValueError("RAG_TOP_K must be positive")
        results = self.client.query_points(
            collection_name="chunks",
            query=embed([question])[0],
            limit=config.RAG_TOP_K,
            with_payload=True,
        )
        return [Chunk.model_validate(point.payload) for point in results.points]

    def close(self) -> None:
        self.client.close()
