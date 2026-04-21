"""
app.py — Knowledge Graph Bot
Run with: streamlit run app.py
"""

import sys
import os
import tempfile
from pathlib import Path

import streamlit as st

# ── path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent / "src"))

from vector_store    import FAISSVectorStore
from ingest          import ingest_file
from llm             import detect_intent, extract_graph, answer
from graph_renderer  import render_pyvis, render_ascii, compute_stats

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Knowledge Graph Bot",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: 030712#ff8040;
    color: #dad2ff;
  }
  
  .block-container { padding: 1.5rem 2rem; max-width: 1400px; }

  /* Header */
  .kg-header {
    display: flex; align-items: center; gap: 1rem;
    padding: 1.2rem 1.6rem;
    background: linear-gradient(135deg, #e2e8f0 0%, #1e1b4b 100%);
    border: 1px solid #312e81;
    border-radius: 12px;
    margin-bottom: 1.5rem;
  }
  .kg-header h1 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.5rem; font-weight: 600;
    color: #ff80ff; margin: 0; letter-spacing: -0.5px;
  }
  .kg-header p { color: #94a3b8; font-size: 0.85rem; margin: 0; }

  /* Intent badge */
  .intent-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
  }
  .intent-structure   { background:#ff0080; color:#60a5fa; border:1px solid #3b89f6; }
  .intent-comparison  { background:#ff80ff; color:#c084fc; border:1px solid #a855f7; }
  .intent-flow        { background:#064e3b; color:#34d399; border:1px solid #10b981; }
  .intent-dependency  { background:#450a0a; color:#f87171; border:1px solid #ef4444; }

  /* Stat cards */
  .stat-card {
    background: #80ff00; border: 1px solid #00ffff;
    border-radius: 8px; padding: 0.8rem 1rem;
    text-align: center;
  }
  .stat-card .val {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem; font-weight: 600; color: #ff80ff;
  }
  .stat-card .lbl { font-size: 0.72rem; color: #ee0030; text-transform: uppercase; letter-spacing: 0.5px; }

  /* Answer box */
  .answer-box {
    background: #e2e8f0; border: 1px solid #1e293b;
    border-left: 3px solid #6366f1;
    border-radius: 8px; padding: 1rem 1.2rem;
    font-size: 0.92rem; line-height: 1.7; color: #cbd5e1;
  }

  /* Chunk box */
  .chunk-box {
    background: #e2e8f0; border: 1px solid #ff0080;
    border-radius: 6px; padding: 0.7rem 1rem;
    font-size: 0.8rem; color: #94a3b8;
    margin-bottom: 0.5rem;
    font-family: 'IBM Plex Mono', monospace;
    line-height: 1.5;
  }
  .chunk-source { color: #6366f1; font-weight: 600; margin-bottom: 3px; }

  /* Streamlit overrides */
  .stTextInput > div > div > input {
    background-color: #ff80ff !important;
    border: 1px solid #000000 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
  }
  .stButton > button {
    background: #4f46e5 !important; color: white !important;
    border: none !important; border-radius: 8px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-weight: 600 !important; padding: 0.5rem 1.4rem !important;
    transition: background 0.2s;
  }
  .stButton > button:hover { background: #6366f1 !important; }
  .stFileUploader { background: #ff8040 !important; border-radius: 8px !important; }
  div[data-testid="stExpander"] { background: #ff8040; border: 1px solid #ff8040; border-radius: 8px; }
  .stAlert { border-radius: 8px !important; }
  [data-testid="stSidebar"] { background-color: #ff8040 !important; }
  [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'IBM Plex Mono', monospace; color: #ff80ff;
  }
</style>
""", unsafe_allow_html=True)


# ── session state ─────────────────────────────────────────────────────────────
if "store" not in st.session_state:
    backend = os.getenv("EMBED_BACKEND", "ollama")
    st.session_state.store = FAISSVectorStore(store_dir="faiss_store", backend=backend)

if "history" not in st.session_state:
    st.session_state.history = []   # list of {question, graph_data, answer_text}

store: FAISSVectorStore = st.session_state.store


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🕸️ KG Bot")
    st.markdown("---")

    # Model config
    with st.expander("⚙️ Model Config", expanded=False):
        chat_model  = st.text_input("Chat model",  value=os.getenv("OLLAMA_CHAT_MODEL",  "llama3"))
        embed_model = st.text_input("Embed model", value=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"))
        ollama_url  = st.text_input("Ollama URL",  value=os.getenv("OLLAMA_BASE_URL",    "http://localhost:11434"))
        embed_back  = st.selectbox("Embed backend", ["ollama", "sentence-transformers"],
                                   index=0 if os.getenv("EMBED_BACKEND","ollama")=="ollama" else 1)
        if st.button("Apply Config"):
            os.environ["OLLAMA_CHAT_MODEL"]  = chat_model
            os.environ["OLLAMA_EMBED_MODEL"] = embed_model
            os.environ["OLLAMA_BASE_URL"]    = ollama_url
            os.environ["EMBED_BACKEND"]      = embed_back
            st.session_state.store = FAISSVectorStore(store_dir="faiss_store", backend=embed_back)
            store = st.session_state.store
            st.success("Config updated!")

    st.markdown("### 📄 Upload Documents")
    uploaded = st.file_uploader(
        "PDF or TXT files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    chunk_size = st.slider("Chunk size (words)", 150, 800, 400, 50)
    overlap    = st.slider("Overlap (words)",    20,  200,  80, 10)

    if uploaded and st.button("🔄 Ingest Documents"):
        with st.spinner("Ingesting & embedding…"):
            total = 0
            for up_file in uploaded:
                suffix = Path(up_file.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(up_file.read())
                    tmp_path = tmp.name
                try:
                    chunks, meta = ingest_file(tmp_path, chunk_size, overlap)
                    store.add_chunks(chunks, meta)
                    total += len(chunks)
                    st.toast(f"✅ {up_file.name}: {len(chunks)} chunks", icon="📄")
                except Exception as e:
                    st.error(f"Error ingesting {up_file.name}: {e}")
                finally:
                    os.unlink(tmp_path)
        st.success(f"Added {total} chunks → {store.total_chunks} total in store.")


    st.markdown("---")
    st.markdown(f"**Chunks in store:** `{store.total_chunks}`")

    if store.total_chunks > 0 and st.button("🗑️ Clear Store", type="secondary"):
        store.clear()
        st.session_state.history = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 🗂️ Graph Types")
    st.markdown("""
- 🔵 **Structure** — parts, hierarchy
- 🟣 **Comparison** — X vs Y
- 🟢 **Flow** — steps, process
- 🔴 **Dependency** — causes, requires
    """)

    render_mode = st.radio("Render mode", ["Interactive (PyVis)", "ASCII fallback"], index=0)


# ── header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="kg-header">
  <div>
    <h1>🕸️ Knowledge Graph Bot</h1>
    <p>Ask a question → retrieve context → extract entities → visualise relationships</p>
  </div>
</div>
""", unsafe_allow_html=True)


# ── query section ─────────────────────────────────────────────────────────────
if store.total_chunks == 0:
    st.info("👈 Upload and ingest documents using the sidebar to get started.")

col_q, col_btn = st.columns([5, 1])
with col_q:
    question = st.text_input(
        "Ask a question about your documents",
        placeholder="e.g. How does TCP/IP handle packet loss? What are the components of a neural network?",
        label_visibility="collapsed",
    )
with col_btn:
    ask = st.button("Ask →", disabled=(store.total_chunks == 0))

top_k = st.slider("Chunks to retrieve", 3, 10, 5, 1, label_visibility="collapsed")

# ── processing ────────────────────────────────────────────────────────────────
if ask and question.strip():
    with st.spinner("🔍 Retrieving context…"):
        results = store.search(question, k=top_k)

    if not results:
        st.warning("No relevant chunks found. Try uploading more documents or rephrasing.")
    else:
        context = "\n\n".join([chunk for chunk, _, _ in results])

        col_intent, _ = st.columns([2, 8])
        with col_intent:
            with st.spinner("🧠 Detecting intent…"):
                graph_type = detect_intent(question)
            badge_class = f"intent-{graph_type}"
            st.markdown(
                f'<span class="intent-badge {badge_class}">⬡ {graph_type}</span>',
                unsafe_allow_html=True,
            )

        with st.spinner("🕸️ Extracting knowledge graph…"):
            try:
                graph_data = extract_graph(question, context, graph_type)
            except Exception as e:
                st.error(f"Graph extraction failed: {e}")
                graph_data = None

        with st.spinner("💬 Generating answer…"):
            try:
                answer_text = answer(question, context)
            except Exception as e:
                answer_text = f"(LLM error: {e})"

        # ── layout: graph left, answer right ─────────────────────────────────
        col_graph, col_right = st.columns([3, 2])

        with col_graph:
            st.markdown("#### Knowledge Graph")
            if graph_data and graph_data["nodes"]:
                if render_mode.startswith("Interactive"):
                    html_str = render_pyvis(graph_data, height="500px")
                    st.components.v1.html(html_str, height=520, scrolling=False)
                else:
                    ascii_html = render_ascii(graph_data)
                    st.markdown(ascii_html, unsafe_allow_html=True)
            else:
                st.warning("No graph could be extracted from the context.")

        with col_right:
            # Stats
            if graph_data:
                stats = compute_stats(graph_data)
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"""
                    <div class="stat-card">
                      <div class="val">{stats['num_nodes']}</div>
                      <div class="lbl">Nodes</div>
                    </div>""", unsafe_allow_html=True)
                with c2:
                    st.markdown(f"""
                    <div class="stat-card">
                      <div class="val">{stats['num_edges']}</div>
                      <div class="lbl">Edges</div>
                    </div>""", unsafe_allow_html=True)

                if stats["top_nodes"]:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("**Most connected:**")
                    for name, deg in stats["top_nodes"]:
                        st.markdown(f"- `{name}` ({deg} connections)")

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### Answer")
            st.markdown(f'<div class="answer-box">{answer_text}</div>', unsafe_allow_html=True)

            # Retrieved chunks
            with st.expander(f"📄 Retrieved chunks ({len(results)})"):
                for chunk, meta, score in results:
                    preview = chunk[:220] + "…" if len(chunk) > 220 else chunk
                    st.markdown(f"""
                    <div class="chunk-box">
                      <div class="chunk-source">📄 {meta.get('source','?')} · p{meta.get('page','?')} · score {score:.3f}</div>
                      {preview}
                    </div>""", unsafe_allow_html=True)

        # Save to history
        if graph_data:
            st.session_state.history.append({
                "question":   question,
                "graph_data": graph_data,
                "answer":     answer_text,
            })


# ── history ───────────────────────────────────────────────────────────────────
if st.session_state.history:
    st.markdown("---")
    st.markdown("#### 🕓 Query History")
    for i, entry in enumerate(reversed(st.session_state.history[-5:])):
        gd = entry["graph_data"]
        badge_class = f"intent-{gd.get('graph_type','structure')}"
        with st.expander(f"Q: {entry['question'][:80]}…" if len(entry['question']) > 80 else f"Q: {entry['question']}"):
            st.markdown(
                f'<span class="intent-badge {badge_class}">⬡ {gd.get("graph_type","?")}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="answer-box">{entry["answer"]}</div>', unsafe_allow_html=True)
            if render_mode.startswith("Interactive"):
                html_str = render_pyvis(gd, height="380px")
                st.components.v1.html(html_str, height=400)
            else:
                st.markdown(render_ascii(gd), unsafe_allow_html=True)


                
