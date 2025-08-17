import os, time
import streamlit as st
from rag_engine import ingest_repo, retrieve, synthesize_answer

st.set_page_config(page_title="Code Docs RAG", page_icon="🧠", layout="wide")
st.title("🧠 Code Documentation RAG (GitHub)")

with st.sidebar:
    st.header("Settings")
    repo_url = st.text_input("GitHub Repository URL", placeholder="https://github.com/org/repo")
    persist_dir = st.text_input("Chroma Persist Directory", value=".chroma")
    top_k = st.slider("Top-K Chunks", min_value=3, max_value=12, value=6, step=1)
    embed_model = st.text_input("Embedding Model", value="sentence-transformers/all-MiniLM-L6-v2")
    st.caption("Tip: default embedder is light & good enough for docs+code.")
    st.markdown("---")
    openai_key = st.text_input("OPENAI_API_KEY (optional)", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    st.caption("Without a key, the app returns a context-only answer.")

tab1, tab2 = st.tabs(["Ingest Repo", "Ask"])

with tab1:
    st.subheader("📥 Ingest / Rebuild Index")
    st.write("Provide a GitHub URL in the sidebar, then click ingest.")
    if st.button("Ingest Repository", type="primary", disabled=not repo_url):
        with st.spinner("Cloning, parsing, embedding, and indexing..."):
            t0 = time.time()
            result = ingest_repo(repo_url=repo_url, persist_dir=persist_dir, embed_model=embed_model)
            dt = time.time() - t0
        st.success(f"Indexed {result['chunks_indexed']} chunks from {result['files_indexed']} files into '{result['collection']}' in {dt:.1f}s.")
        st.json(result)

with tab2:
    st.subheader("❓ Ask about the codebase")
    q = st.text_area("Your question", placeholder="e.g., How do I authenticate and call the v2 API client? Provide a code example in Python.")
    if st.button("Search + Answer", type="primary", disabled=not (repo_url and q)):
        with st.spinner("Retrieving relevant chunks..."):
            pairs = retrieve(repo_url=repo_url, question=q, persist_dir=persist_dir, top_k=top_k)
        if not pairs:
            st.warning("No results. Did you ingest the repo first?")
        else:
            st.write("### Top Results")
            for i, (doc, meta) in enumerate(pairs, start=1):
                st.markdown(f"**{i}.** `{meta.get('path', 'unknown')}` • kind: `{meta.get('kind')}`")
                st.code(doc, language="")
            st.markdown("---")
            st.write("### Synthesis")
            contexts = [d for d, _ in pairs]
            answer = synthesize_answer(q, contexts, openai_api_key=openai_key or None)
            st.markdown(answer)
