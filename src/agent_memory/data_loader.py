"""Load and process the wellness knowledge base."""

from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_wellness_data_path() -> Path:
    """Get the path to HealthWellnessGuide.txt."""
    # Data is bundled within the package
    base_path = Path(__file__).parent / "data" / "HealthWellnessGuide.txt"
    if base_path.exists():
        return base_path

    # Fallback: try relative to current working directory
    fallback_path = Path("data/HealthWellnessGuide.txt")
    if fallback_path.exists():
        return fallback_path

    raise FileNotFoundError(
        f"HealthWellnessGuide.txt not found. Expected at {base_path} or {fallback_path}"
    )


def load_wellness_chunks(chunk_size: int = 500, chunk_overlap: int = 100) -> list:
    """Load and chunk the wellness document for semantic search.

    Args:
        chunk_size: Maximum size of each chunk in characters
        chunk_overlap: Number of overlapping characters between chunks

    Returns:
        List of document chunks ready for storage
    """
    # Load the document
    loader = TextLoader(str(get_wellness_data_path()))
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)

    return chunks


def load_wellness_chunks_into_store(store, namespace: tuple = ("wellness", "knowledge")) -> int:
    """Load wellness chunks directly into a store.

    Args:
        store: The InMemoryStore to populate
        namespace: The namespace tuple to use for storage

    Returns:
        Number of chunks loaded
    """
    chunks = load_wellness_chunks()

    for i, chunk in enumerate(chunks):
        store.put(
            namespace,
            f"chunk_{i}",
            {"text": chunk.page_content, "source": "HealthWellnessGuide.txt"}
        )

    return len(chunks)
