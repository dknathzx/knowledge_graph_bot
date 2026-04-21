"""
llm.py — All calls to the Ollama chat endpoint.

Three jobs:
  1. detect_intent(question)          → graph_type (structure|comparison|flow|dependency)
  2. extract_graph(question, context) → {"nodes": [...], "edges": [...]}
  3. answer(question, context)        → plain-text answer string
"""

import os
import json
import re
import requests
from typing import Dict, List, Any



# ── low-level ─────────────────────────────────────────────────────────────────
import os
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
def _chat(messages: List[Dict], temperature: float = 0.0) -> str:
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def _extract_json(text: str) -> Any:
    """Extract the first JSON object/array from a string (strips markdown fences)."""
    # Strip ```json ... ``` fences
    text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    # Find the first { or [
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = text.find(start_char)
        if start != -1:
            # Find matching close bracket
            depth, end = 0, -1
            for i, ch in enumerate(text[start:], start):
                if ch == start_char:   depth += 1
                elif ch == end_char:   depth -= 1
                if depth == 0:         end = i + 1; break
            if end != -1:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
    raise ValueError(f"No valid JSON found in LLM response:\n{text[:500]}")


# ── 1. Intent detection ───────────────────────────────────────────────────────

INTENT_PROMPT = """\
You are an expert at classifying questions for knowledge graph generation.

Classify the user's question into EXACTLY ONE of these graph types:
- "structure"   : parts, components, hierarchy, what is X made of
- "comparison"  : X vs Y, differences, similarities, trade-offs
- "flow"        : steps, process, sequence, how does X work
- "dependency"  : what depends on X, prerequisites, causes/effects

Reply with ONLY the single word (no punctuation, no explanation).

Question: {question}
"""

def detect_intent(question: str) -> str:
    raw = _chat([
        {"role": "user", "content": INTENT_PROMPT.format(question=question)}
    ])
    word = raw.strip().split()[0].lower().strip(".,;:")
    if word not in ("structure", "comparison", "flow", "dependency"):
        return "structure"
    return word


# ── 2. Graph extraction ───────────────────────────────────────────────────────

GRAPH_PROMPT = """\
You are a knowledge graph extractor. Given a user question and retrieved document context,
extract a MINIMAL, HIGH-SIGNAL knowledge graph (5–10 nodes max, 5–10 edges max).

Graph type detected: {graph_type}

Guidelines by type:
- structure   : use "part of", "contains", "consists of", "is a"
- comparison  : use "differs from", "similar to", "better than", "used for"
- flow        : use "leads to", "triggers", "followed by", "outputs"
- dependency  : use "depends on", "requires", "enables", "caused by"

Rules:
- Nodes: short noun phrases (2–4 words max), no duplicates
- Edges: each has a "label" (the relationship), a "source", and a "target"
- Prefer concrete, meaningful relationships over vague ones
- 5–10 nodes and 5–10 edges ONLY — quality over quantity
- Output ONLY valid JSON, no explanation

Output format:
{{
  "nodes": [
    {{"id": "NodeA", "type": "concept"}},
    {{"id": "NodeB", "type": "concept"}}
  ],
  "edges": [
    {{"source": "NodeA", "target": "NodeB", "label": "depends on"}}
  ]
}}

User question: {question}

Retrieved context:
{context}
"""

def extract_graph(question: str, context: str, graph_type: str) -> Dict:
    prompt = GRAPH_PROMPT.format(
        question=question,
        context=context[:3000],   # guard against huge contexts
        graph_type=graph_type,
    )
    raw = _chat([{"role": "user", "content": prompt}], temperature=0.1)
    data = _extract_json(raw)

    # Normalise
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])

    # Deduplicate nodes by id
    seen, clean_nodes = set(), []
    for n in nodes:
        nid = str(n.get("id", "")).strip()
        if nid and nid not in seen:
            seen.add(nid)
            clean_nodes.append({"id": nid, "type": n.get("type", "concept")})

    # Filter edges to only use known nodes
    node_ids = {n["id"] for n in clean_nodes}
    clean_edges = []
    for e in edges:
        src = str(e.get("source", "")).strip()
        tgt = str(e.get("target", "")).strip()
        lbl = str(e.get("label",  "")).strip()
        if src in node_ids and tgt in node_ids and lbl:
            clean_edges.append({"source": src, "target": tgt, "label": lbl})

    return {"nodes": clean_nodes, "edges": clean_edges, "graph_type": graph_type}


# ── 3. Plain-text answer ──────────────────────────────────────────────────────

ANSWER_PROMPT = """\
You are a helpful assistant. Answer the user's question clearly and concisely
using ONLY the provided context. If the context is insufficient, say so.
Keep the answer to 3–5 sentences.

Context:
{context}

Question: {question}
"""

def answer(question: str, context: str) -> str:
    prompt = ANSWER_PROMPT.format(question=question, context=context[:3000])
    return _chat([{"role": "user", "content": prompt}], temperature=0.3)
