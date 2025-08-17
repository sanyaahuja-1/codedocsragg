import os, hashlib
from typing import List, Dict, Any, Tuple
from embeddings import get_embedder, embed_texts, is_code, is_doc, chunk_code_lines, chunk_text_paragraphs, DEFAULT_EMBED_MODEL
from retriever import get_client, get_or_create_collection, add_documents, query as query_collection
from utils.git_utils import clone_repo, cleanup
from utils.parsing import iter_files, read_text

def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def _repo_collection_name(repo_url: str) -> str:
    base = repo_url.split("//")[-1].replace("/", "_").replace(".", "_")
    return f"repo__{base}"[:60]

def ingest_repo(repo_url: str, persist_dir: str = ".chroma", embed_model: str = DEFAULT_EMBED_MODEL) -> Dict[str, Any]:
    repo_path = clone_repo(repo_url)
    try:
        files = iter_files(repo_path)
        code_docs, meta, ids = [], [], []

        for f in files:
            txt = read_text(f)
            if is_code(f):
                chunks = chunk_code_lines(txt, window=120, overlap=40)
                kind = "code"
            elif is_doc(f):
                chunks = chunk_text_paragraphs(txt, max_len=1200)
                kind = "doc"
            else:
                continue

            for ch in chunks:
                code_docs.append(ch)
                meta.append({"path": f.replace(repo_path, "").lstrip("/"), "kind": kind})
                ids.append(_hash(f"{f}:{len(ch)}:{ch[:50]}"))

        embedder = get_embedder(embed_model)
        _ = embed_texts(embedder, ["warmup"])  # quick warmup
        vectors = embed_texts(embedder, code_docs)

        client = get_client(persist_directory=persist_dir)
        name = _repo_collection_name(repo_url)

        # reset collection to avoid id conflicts
        try:
            client.delete_collection(name)
        except Exception:
            pass
        coll = get_or_create_collection(client, name)

        B = 256
        for i in range(0, len(code_docs), B):
            add_documents(coll, docs=code_docs[i:i+B], metadatas=meta[i:i+B], ids=ids[i:i+B])

        return {"files_indexed": len(files), "chunks_indexed": len(code_docs), "collection": coll.name}
    finally:
        cleanup(repo_path)

def retrieve(repo_url: str, question: str, persist_dir: str = ".chroma", top_k: int = 6) -> List[Tuple[str, Dict[str, Any]]]:
    client = get_client(persist_directory=persist_dir)
    coll = get_or_create_collection(client, _repo_collection_name(repo_url))
    res = query_collection(coll, [question], n_results=top_k)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    return list(zip(docs, metas))

def synthesize_answer(question: str, contexts: List[str], openai_api_key: str | None = None) -> str:
    system = (
        "You are a senior software engineer. Answer with high technical accuracy. "
        "When relevant, produce concise code blocks with correct syntax highlighting. "
        "Cite file paths from the provided metadata when clarifying origins, but do not fabricate paths."
    )
    context_block = "\n\n---\n\n".join(contexts[:8]) if contexts else "No context retrieved."

    if openai_api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_api_key)
            prompt = (
                f"{system}\n\n"
                f"User question:\n{question}\n\n"
                f"Relevant repository context:\n{context_block}\n\n"
                f"Write a precise answer. If code is requested, provide a minimal runnable snippet."
            )
            resp = client.responses.create(
                model="gpt-4o-mini",
                input=prompt,
            )
            return resp.output_text
        except Exception as e:
            return f"LLM generation failed; showing retrieved context only.\n\n{context_block}\n\n[Error: {e}]"

    return (
        "## Retrieved Context (no API key provided)\n\n"
        + context_block
        + "\n\n---\n"
        + "Provide your final answer using the above snippets. Tip: set OPENAI_API_KEY for automatic synthesis."
    )
