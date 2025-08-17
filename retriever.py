from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings

def get_client(persist_directory: str = ".chroma") -> chromadb.Client:
    """Create or connect to a Chroma client (local persistent DB)."""
    client = chromadb.Client(Settings(persist_directory=persist_directory, is_persistent=True))
    return client

def get_or_create_collection(client, name: str):
    """Get an existing collection or create one if it doesn’t exist."""
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

def add_documents(collection, docs: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
    """Add documents + metadata + ids to a collection."""
    collection.add(documents=docs, metadatas=metadatas, ids=ids)

def query(collection, query_texts: List[str], n_results: int = 6):
    """Query collection for nearest neighbors of query_texts."""
    return collection.query(query_texts=query_texts, n_results=n_results)
