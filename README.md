# 🕸️ Knowledge Graph Bot

An intent-aware RAG + Knowledge Graph app. Upload documents → ask questions → get interactive relationship graphs.

---

## Stack

| Layer | Tool |
|-------|------|
| UI | Streamlit |
| LLM + Embeddings | Groq API |
| Vector Store | FAISS |
| Graph Rendering | PyVis + NetworkX |
| PDF Parsing | pypdf |

---

## Quick Setup

### 1. Get a Groq API Key

Sign up at [https://console.groq.com](https://console.groq.com) and generate a free API key.

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your API key
```bash
# macOS / Linux
export GROQ_API_KEY=your_api_key_here

# Windows (Command Prompt)
set GROQ_API_KEY=your_api_key_here

# Windows (PowerShell)
$env:GROQ_API_KEY="your_api_key_here"
```

### 4. Run the app
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Usage

1. **Upload documents** — PDF or TXT files (technical docs, papers, notes)
2. **Click "Ingest Documents"** — chunks are embedded and stored in FAISS
3. **Ask a question** — the bot:
   - Retrieves the most relevant chunks (RAG)
   - Detects your **intent** (structure / comparison / flow / dependency)
   - Extracts a **5–10 node knowledge graph** using the LLM
   - Renders an **interactive graph** + plain-text answer

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required)* | Your Groq API key |
| `GROQ_CHAT_MODEL` | `llama3-70b-8192` | Chat/reasoning model |
| `GROQ_EMBED_MODEL` | `sentence-transformers` | Embedding backend |

Set these before running, or enter your API key directly in the app's ⚙️ Config panel.

---

## Groq Models Supported

| Model | Speed | Best For |
|-------|-------|----------|
| `llama3-70b-8192` | Fast | Complex reasoning, graph extraction |
| `llama3-8b-8192` | Ultra-fast | Quick Q&A, simple graphs |
| `mixtral-8x7b-32768` | Fast | Long documents, large context |
| `gemma2-9b-it` | Fast | Instruction-following tasks |

You can switch models live inside the app's ⚙️ Config panel.

---

## Graph Types

| Type | Triggered by | Edge labels |
|------|-------------|-------------|
| **Structure** | "what is X made of", "components of" | part of, contains, is a |
| **Comparison** | "X vs Y", "difference between" | differs from, similar to |
| **Flow** | "how does X work", "steps to" | leads to, triggers, outputs |
| **Dependency** | "what requires X", "prerequisites" | depends on, requires, enables |

---

## Project Structure

```
knowledge-graph-bot/
├── app.py                  # Streamlit UI
├── requirements.txt
└── src/
    ├── vector_store.py     # FAISS wrapper + embedding
    ├── ingest.py           # PDF/TXT chunking
    ├── llm.py              # Groq: intent, graph extraction, answer
    └── graph_renderer.py   # PyVis HTML + ASCII fallback + NetworkX stats
```

---

## Tips for Best Results

- Use **concept-rich PDFs**: textbooks, technical specs, research papers, architecture docs
- Aim for documents where terms naturally "depend on" or "lead to" each other
- Shorter chunk sizes (200–300 words) give sharper, more focused graphs
- Ask **specific** questions: "How does the TCP handshake work?" beats "Tell me about networking"
- Groq's free tier is generous — no GPU or local model setup required