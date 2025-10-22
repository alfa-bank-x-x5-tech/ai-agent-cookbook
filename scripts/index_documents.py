#!/usr/bin/env python3
"""Script to index documents in the vector store."""

import asyncio
import sys
from pathlib import Path
from typing import Any

# Add the app directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.llm_service import LLMService  # noqa: E402
from app.services.vector_store import VectorStore  # noqa: E402


def read_cookbook() -> str:
    """Read the cookbook markdown file."""
    # Try multiple paths
    cookbook_path = Path(__file__).parent.parent / "data" / "Общий кукбук.md"

    if cookbook_path.exists():
        print(f"Found cookbook at: {cookbook_path}")
        with open(cookbook_path, encoding="utf-8") as f:
            return f.read()

    raise FileNotFoundError(f"Cookbook file not found in any of these paths: {cookbook_path}")


def split_document(content: str, chunk_size: int = 400, overlap: int = 200) -> list[dict[str, Any]]:
    """Split document into chunks."""
    chunks = []
    lines = content.split('\n')

    current_chunk = ""
    current_metadata = {"section": "Unknown", "line_start": 0}

    for i, line in enumerate(lines):
        # Detect section headers
        if line.startswith('#') or line.startswith('Раздел') or line.startswith('Приложение'):
            if current_chunk.strip():
                chunks.append({
                    "content": current_chunk.strip(),
                    "metadata": current_metadata.copy(),
                })

            current_chunk = line + "\n"
            current_metadata = {
                "section": line.strip(),
                "line_start": i,
            }
        else:
            current_chunk += line + "\n"

            # If chunk is too large, split it
            if len(current_chunk) > chunk_size:
                chunks.append({
                    "content": current_chunk.strip(),
                    "metadata": current_metadata.copy(),
                })
                current_chunk = line + "\n"
                current_metadata["line_start"] = i

    # Add the last chunk
    if current_chunk.strip():
        chunks.append({
            "content": current_chunk.strip(),
            "metadata": current_metadata.copy(),
        })

    return chunks


async def index_documents() -> None:
    """Index documents in the vector store."""
    print("Reading cookbook...")
    content = read_cookbook()

    print("Splitting document into chunks...")
    chunks = split_document(content)
    print(f"Created {len(chunks)} chunks")

    print("Generating embeddings...")
    async with LLMService() as llm_service:
        # Extract content for embedding
        texts = [chunk["content"] for chunk in chunks]

        # Generate embeddings in batches
        batch_size = 10
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            print(f"Processing batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")

            batch_embeddings = await llm_service.generate_embeddings(batch)
            all_embeddings.extend(batch_embeddings)

    print("Storing in vector database...")
    async with VectorStore() as vector_store:
        # Prepare documents with metadata
        documents = []
        for chunk in chunks:
            documents.append({
                "content": chunk["content"],
                "metadata": chunk["metadata"],
                "source": "Общий кукбук.md",
            })

        await vector_store.add_documents(documents, all_embeddings)

        # Get collection info
        info = await vector_store.get_collection_info()
        print(f"Collection info: {info}")

    print("Indexing completed successfully!")


if __name__ == "__main__":
    asyncio.run(index_documents())
