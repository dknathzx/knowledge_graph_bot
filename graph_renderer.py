"""
graph_renderer.py — Turn extracted graph data into visual HTML (PyVis)
or clean ASCII arrows (fallback).
"""

from typing import Dict, List
import html as html_lib

# ── colour palette per graph type ─────────────────────────────────────────────

TYPE_PALETTE = {
    "structure":  {"node": "#4F86C6", "edge": "#2563EB", "bg": "#0f172a"},
    "comparison": {"node": "#7C3AED", "edge": "#A855F7", "bg": "#0f172a"},
    "flow":       {"node": "#059669", "edge": "#10B981", "bg": "#0f172a"},
    "dependency": {"node": "#DC2626", "edge": "#F87171", "bg": "#0f172a"},
}

DEFAULT_PALETTE = {"node": "#64748B", "edge": "#94A3B8", "bg": "#0f172a"}


# ── PyVis renderer ────────────────────────────────────────────────────────────

def render_pyvis(graph_data: Dict, height: str = "520px") -> str:
    """
    Return an HTML string with an interactive PyVis network.
    Falls back to ASCII if pyvis is unavailable.
    """
    try:
        from pyvis.network import Network
    except ImportError:
        return render_ascii(graph_data)

    nodes  = graph_data.get("nodes", [])
    edges  = graph_data.get("edges", [])
    gtype  = graph_data.get("graph_type", "structure")
    pal    = TYPE_PALETTE.get(gtype, DEFAULT_PALETTE)

    net = Network(
        height=height,
        width="100%",
        bgcolor=pal["bg"],
        font_color="#e2e8f0",
        directed=True,
    )
    net.set_options(f"""
    {{
      "nodes": {{
        "shape": "box",
        "borderWidth": 2,
        "color": {{
          "background": "{pal['node']}",
          "border": "{pal['edge']}",
          "highlight": {{ "background": "#F59E0B", "border": "#FBBF24" }}
        }},
        "font": {{ "size": 13, "face": "monospace", "color": "#f8fafc" }},
        "margin": 10,
        "widthConstraint": {{ "maximum": 180 }}
      }},
      "edges": {{
        "color": {{ "color": "{pal['edge']}", "highlight": "#FBBF24" }},
        "font": {{ "size": 11, "color": "#cbd5e1", "align": "middle" }},
        "arrows": {{ "to": {{ "enabled": true, "scaleFactor": 0.8 }} }},
        "smooth": {{ "type": "curvedCW", "roundness": 0.2 }}
      }},
      "physics": {{
        "barnesHut": {{ "gravitationalConstant": -8000, "springLength": 180 }},
        "stabilization": {{ "iterations": 200 }}
      }},
      "interaction": {{ "hover": true, "zoomView": true, "dragNodes": true }}
    }}
    """)

    for node in nodes:
        nid   = node["id"]
        ntype = node.get("type", "concept")
        net.add_node(nid, label=nid, title=f"Type: {ntype}")

    for edge in edges:
        net.add_edge(edge["source"], edge["target"], label=edge["label"], title=edge["label"])

    # Generate HTML string
    html_str = net.generate_html(notebook=False)
    return html_str


# ── ASCII fallback ────────────────────────────────────────────────────────────

def render_ascii(graph_data: Dict) -> str:
    """
    Return a clean text representation for environments without PyVis.
    Wrapped in a <pre> block styled for dark mode.
    """
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])
    gtype = graph_data.get("graph_type", "structure")

    lines = [f"Graph type: {gtype.upper()}", "=" * 50, ""]
    lines.append("NODES:")
    for n in nodes:
        lines.append(f"  • {n['id']}  [{n.get('type','concept')}]")
    lines.append("")
    lines.append("RELATIONSHIPS:")
    for e in edges:
        lines.append(f"  {e['source']}  ──[{e['label']}]──▶  {e['target']}")

    text = "\n".join(lines)
    escaped = html_lib.escape(text)
    return (
        f'<pre style="background:#0f172a;color:#e2e8f0;padding:1.2rem;'
        f'border-radius:8px;font-family:monospace;font-size:13px;'
        f'line-height:1.6;overflow-x:auto;">{escaped}</pre>'
    )


# ── NetworkX stats (sidebar) ──────────────────────────────────────────────────

def compute_stats(graph_data: Dict) -> Dict:
    """Return basic graph statistics using NetworkX."""
    try:
        import networkx as nx
        G = nx.DiGraph()
        for n in graph_data.get("nodes", []):
            G.add_node(n["id"])
        for e in graph_data.get("edges", []):
            G.add_edge(e["source"], e["target"], label=e["label"])

        # Most connected nodes
        degree    = dict(G.degree())
        top_nodes = sorted(degree.items(), key=lambda x: -x[1])[:3]

        return {
            "num_nodes":    G.number_of_nodes(),
            "num_edges":    G.number_of_edges(),
            "top_nodes":    top_nodes,
            "is_dag":       nx.is_directed_acyclic_graph(G),
        }
    except Exception:
        nodes = graph_data.get("nodes", [])
        edges = graph_data.get("edges", [])
        return {
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "top_nodes": [],
            "is_dag":    None,
        }
