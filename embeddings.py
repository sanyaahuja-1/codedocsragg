from typing import List
from sentence_transformers import SentenceTransformer
import re
from pathlib import Path

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embedder(model_name: str = DEFAULT_EMBED_MODEL):
    return SentenceTransformer(model_name)

# ---- File type helpers ----
CODE_EXTS = {".py", ".js", ".ts", ".tsx", ".java", ".go", ".rb", ".php", ".rs", ".cpp", ".c", ".cs"}
DOC_EXTS  = {".md", ".rst", ".txt"}

def is_code(path: str) -> bool:
    return Path(path).suffix.lower() in CODE_EXTS

def is_doc(path: str) -> bool:
    return Path(path).suffix.lower() in DOC_EXTS

# ---- Chunking helpers ----
def chunk_text_paragraphs(text: str, max_len: int = 800) -> List[str]:
    """Chunk documentation by paragraphs with a simple length guard."""
    paras = re.split(r"\n\s*\n", text.strip())
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 2 <= max_len:
            buf = (buf + "\n\n" + p).strip() if buf else p
        else:
            if buf: chunks.append(buf)
            buf = p
    if buf: chunks.append(buf)
    return chunks

def chunk_code_lines(text: str, window: int = 120, overlap: int = 40) -> List[str]:
    """Chunk code by line windows with overlap to preserve context."""
    lines = text.splitlines()
    chunks = []
    i = 0
    while i < len(lines):
        chunk = "\n".join(lines[i:i+window])
        if chunk.strip():
            chunks.append(chunk)
        i += max(1, window - overlap)
    return chunks

# ---- Embedding wrapper ----
def embed_texts(embedder, texts: List[str]):
    return embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
