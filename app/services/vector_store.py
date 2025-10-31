"""Vector store service using Qdrant."""

from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings


class VectorStore:
    """Vector store service using Qdrant."""

    def __init__(self) -> None:
        """Initialize vector store."""
        self._client: QdrantClient | None = None
        self._collection_name = settings.qdrant_collection_name

    async def __aenter__(self) -> "VectorStore":
        """Async context manager entry."""
        await self._initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit."""
        if self._client:
            self._client.close()

    async def _initialize(self) -> None:
        """Initialize Qdrant client."""
        self._client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
        )

        # Create collection if it doesn't exist
        await self._ensure_collection_exists()

    async def _ensure_collection_exists(self) -> None:
        """Ensure the collection exists."""
        if not self._client:
            return

        try:
            collections = self._client.get_collections()
            collection_names = [col.name for col in collections.collections]

            if self._collection_name not in collection_names:
                await self._create_collection()
        except Exception:
            # If we can't check collections, try to create
            await self._create_collection()

    async def _create_collection(self) -> None:
        """Create the collection."""
        if not self._client:
            return

        try:
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=settings.embedding_size,  # Default embedding size
                    distance=Distance.COSINE
                )
            )
        except Exception:
            # Collection might already exist
            pass

    async def add_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        """Add documents to the vector store."""
        if not self._client:
            await self._initialize()

        points = []
        for i, (doc, embedding) in enumerate(zip(documents, embeddings, strict=True)):
            point = PointStruct(
                id=i,
                vector=embedding,
                payload={
                    "content": doc.get("content", ""),
                    "metadata": doc.get("metadata", {}),
                    "source": doc.get("source", ""),
                }
            )
            points.append(point)

        if not self._client:
            raise RuntimeError("Vector store not initialized")

        try:
            self._client.upsert(
                collection_name=self._collection_name,
                points=points
            )
        except Exception as e:
            raise RuntimeError(f"Failed to add documents: {e}") from e

    async def search_similar(
        self,
        query_embedding: list[float],
        limit: int = 5,
        score_threshold: float = 0.7,
    ) -> list[dict[str, Any]]:
        """Search for similar documents."""
        if not self._client:
            await self._initialize()

        if not self._client:
            raise RuntimeError("Vector store not initialized")

        try:
            search_results = self._client.search(
                collection_name=self._collection_name,
                query_vector=query_embedding,
                limit=limit,
                score_threshold=score_threshold,
            )

            results = []
            for result in search_results:
                results.append({
                    "content": result.payload.get("content", ""),
                    "metadata": result.payload.get("metadata", {}),
                    "source": result.payload.get("source", ""),
                    "score": result.score,
                })

            return results
        except Exception as e:
            raise RuntimeError(f"Failed to search documents: {e}") from e

    async def get_collection_info(self) -> dict[str, Any]:
        """Get collection information."""
        if not self._client:
            await self._initialize()

        if not self._client:
            return {"error": "Vector store not initialized"}

        try:
            info = self._client.get_collection(self._collection_name)
            return {
                "name": info.config.params.vectors.size,
                "vectors_count": info.vectors_count,
                "status": info.status,
            }
        except Exception as e:
            return {"error": str(e)}

    async def delete_collection(self) -> None:
        """Delete the collection."""
        if not self._client:
            await self._initialize()

        if not self._client:
            raise RuntimeError("Vector store not initialized")

        try:
            self._client.delete_collection(self._collection_name)
        except Exception as e:
            raise RuntimeError(f"Failed to delete collection: {e}") from e
