"""GUI back-end logic: turn graph views and engine answers into JSON.

Pure Python (no HTTP) so it can be tested directly.  The web server in
``webapp.py`` only forwards requests to the functions here.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable

import networkx as nx

from src import graph_engine as ge
from src import visualizer as vz
from src.common import find_nodes, search_datasets
from src.graph_builder import dataset_nodes, normalize_text, out_by_rel

VIEWS = ("overview", "map", "dataset", "community", "field", "search")
ACTIONS = ("profile", "recommend", "path", "compare", "bridges", "field", "search")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _num(params: dict, key: str, default: float, lo: float, hi: float) -> float:
    """Read a number from request parameters, clamped to [lo, hi]."""
    try:
        value = float(params.get(key, default))
    except (TypeError, ValueError):
        value = float(default)
    return max(lo, min(hi, value))


def scene_to_json(scene: vz.Scene, spacing: float = 1.0) -> dict[str, Any]:
    """Convert a visualizer Scene into the JSON the browser feeds to vis-network."""
    show_labels = len(scene.edges) <= 60
    nodes = [{"id": nid, **spec} for nid, spec in scene.nodes.items()]
    edges = []
    for e in scene.edges:
        d = {k: v for k, v in e.items() if k not in ("src", "dst")}
        d["from"], d["to"] = e["src"], e["dst"]
        if not show_labels:
            d.pop("label", None)
        edges.append(d)
    return {"title": scene.title, "nodes": nodes, "edges": edges, "groups": scene.groups,
            "notes": list(scene.notes), "options": vz.vis_options(scene, spacing),
            "freeze": len(scene.nodes) > 600}


def _dataset(G: nx.MultiDiGraph, args: dict, key: str, notes: list[str] | None = None) -> str:
    """Resolve args[key] (a name, number or dataset:ID) to a dataset node."""
    q = str(args.get(key) or "").strip()
    if not q:
        raise ValueError("Please name a dataset.")
    node = ge.resolve_dataset(G, q, verbose=False)
    label = G.nodes[node]["label"]
    if notes is not None and not q.startswith("dataset:") \
            and normalize_text(q) != normalize_text(label):
        notes.append(f"Interpreted '{q}' as the dataset '{label}' [{node}].")
    return node


def app_meta(G: nx.MultiDiGraph, H: nx.Graph) -> dict[str, Any]:
    """Counts and menu contents for the GUI (computed once at start-up)."""
    types = Counter(d["type"] for _, d in G.nodes(data=True))
    fields = sorted(({"label": d["label"], "n": G.in_degree(n)}
                     for n, d in G.nodes(data=True) if d["type"] == "Field"),
                    key=lambda f: -f["n"])
    members: dict[int, list[str]] = {}
    for d in dataset_nodes(G):
        members.setdefault(G.nodes[d].get("community", -1), []).append(d)
    communities = []
    for cid, ds in members.items():
        if cid < 0:
            continue
        top = max(ds, key=lambda d: G.nodes[d]["n_papers"])
        communities.append({"id": cid, "n": len(ds), "name": G.nodes[top]["label"][:32]})
    communities.sort(key=lambda c: -c["n"])
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
            "types": dict(types), "fields": fields, "communities": communities,
            "isolated": len(members.get(-1, []))}


def suggest_datasets(G: nx.MultiDiGraph, q: str, limit: int = 8) -> list[dict[str, Any]]:
    """Autocomplete: datasets whose title resembles ``q``."""
    q = q.strip()
    if len(q) < 2:
        return []
    return [{"id": n, "label": G.nodes[n]["label"], "papers": G.nodes[n].get("n_papers", 0)}
            for n, _ in find_nodes(G, q, "Dataset", limit=limit)]


# --------------------------------------------------------------------------- #
# Graph views
# --------------------------------------------------------------------------- #
def build_scene(G: nx.MultiDiGraph, H: nx.Graph, view: str, params: dict) -> dict[str, Any]:
    """Build one of the graph views described by ``params`` (all optional strings)."""
    spacing = _num(params, "spacing", 1.0, 0.3, 4.0)
    if view == "overview":
        sc = vz.scene_overview(G, H)
    elif view == "map":
        sc = vz.scene_map(G, H)
    elif view == "dataset":
        notes: list[str] = []
        node = _dataset(G, {"d": params.get("query")}, "d", notes)
        sc = vz.scene_dataset(G, H, node, int(_num(params, "neighbors", 12, 1, 40)),
                              int(_num(params, "papers", 10, 0, 40)))
        sc.notes[:0] = notes
    elif view == "community":
        sc = vz.scene_community(G, H, int(_num(params, "id", 0, 0, 10_000)),
                                int(_num(params, "top", 60, 5, 200)))
    elif view == "field":
        sc = vz.scene_field(G, H, str(params.get("name") or ""),
                            int(_num(params, "top", 40, 5, 200)))
    elif view == "search":
        text = str(params.get("text") or "").strip()
        if not text:
            raise ValueError("Type some keywords to search for.")
        sc = vz.scene_search(G, H, text, int(_num(params, "top", 25, 5, 100)))
    else:
        raise ValueError(f"Unknown view '{view}'.")
    return scene_to_json(sc, spacing)


# --------------------------------------------------------------------------- #
# Query actions (shared by the question box and the offline/AI parsers)
# --------------------------------------------------------------------------- #
def _result(action: str, title: str, graph: vz.Scene | None, spacing: float, *,
            text: str = "", table: dict | None = None, notes: list[str] | None = None
            ) -> dict[str, Any]:
    return {"ok": True, "action": action, "title": title, "text": text, "table": table,
            "notes": notes or [], "graph": scene_to_json(graph, spacing) if graph else None}


def _act_profile(G, H, a: dict, spacing: float) -> dict:
    notes: list[str] = []
    node = _dataset(G, a, "dataset", notes)
    prof = ge.analyze_dataset_profile(G, H, node)
    return _result("profile", f"Profile: {G.nodes[node]['label']}",
                   vz.scene_dataset(G, H, node), spacing,
                   text=ge.format_profile(prof), notes=notes)


def _act_recommend(G, H, a: dict, spacing: float) -> dict:
    notes: list[str] = []
    node = _dataset(G, a, "dataset", notes)
    novel = bool(a.get("novel"))
    recs = ge.recommend_datasets(G, H, node, top=int(_num(a, "top", 10, 1, 30)),
                                 novel_only=novel)
    label = G.nodes[node]["label"]
    kind = "Predicted new links for" if novel else "Datasets similar to"
    if not recs:
        return _result("recommend", f"{kind} {label}", vz.scene_dataset(G, H, node), spacing,
                       text="No recommendations found for this dataset.", notes=notes)
    table = {"columns": ["#", "Dataset", "Score", "Shared papers", "Shared fields",
                         "Shared keywords", "Papers"],
             "rows": [[i, r.title, round(r.total_score, 1), r.cocite_weight,
                       ", ".join(r.shared_fields[:3]), ", ".join(r.shared_keywords[:3]),
                       r.n_papers] for i, r in enumerate(recs, 1)],
             "ids": [r.node for r in recs]}
    sc = vz.scene_from_datasets(G, H, [node] + [r.node for r in recs], f"{kind} {label}",
                                "community", min_field_links=2)
    return _result("recommend", f"{kind} {label}", sc, spacing, table=table, notes=notes)


def _act_path(G, H, a: dict, spacing: float) -> dict:
    notes: list[str] = []
    src, dst = _dataset(G, a, "dataset", notes), _dataset(G, a, "dataset2", notes)
    res = ge.find_cross_domain_paths(G, H, src, dst)
    return _result("path", f"How {G.nodes[src]['label']} connects to {G.nodes[dst]['label']}",
                   ge.scene_path(G, H, res), spacing,
                   text=ge.format_path_result(G, res), notes=notes)


def _act_compare(G, H, a: dict, spacing: float) -> dict:
    notes: list[str] = []
    d1, d2 = _dataset(G, a, "dataset", notes), _dataset(G, a, "dataset2", notes)
    title = f"{G.nodes[d1]['label']} vs {G.nodes[d2]['label']}"
    sc = vz.scene_from_datasets(G, H, [d1, d2], title, "community", min_field_links=1)
    return _result("compare", title, sc, spacing, text=ge.compare_datasets(G, H, d1, d2),
                   notes=notes)


def _act_bridges(G, H, a: dict, spacing: float) -> dict:
    field = str(a.get("field") or "").strip() or None
    rows = ge.find_bridge_datasets(G, H, field_query=field, top=int(_num(a, "top", 10, 1, 30)))
    title = f"Bridge datasets{' in ' + field if field else ''}"
    if not rows:
        return _result("bridges", title, None, spacing, text="No bridge datasets found.")
    table = {"columns": ["#", "Dataset", "Betweenness", "Communities linked",
                         "Co-cited datasets", "Fields"],
             "rows": [[i, r["label"], round(r["betweenness"], 4), r["n_communities_linked"],
                       r["degree_H"], r["fields"]] for i, r in enumerate(rows, 1)],
             "ids": [r["node"] for r in rows]}
    sc = vz.scene_from_datasets(G, H, [r["node"] for r in rows], title, "community")
    return _result("bridges", title, sc, spacing, table=table)


def _act_field(G, H, a: dict, spacing: float) -> dict:
    name = str(a.get("field") or "").strip()
    hits = find_nodes(G, name, "Field", limit=1) if name else []
    if not hits:
        labels = sorted(d["label"] for _, d in G.nodes(data=True) if d["type"] == "Field")
        raise ValueError(f"No field matches '{name}'. Available fields: {', '.join(labels)}")
    fid = hits[0][0]
    ds = sorted((u for u, _, k in G.in_edges(fid, keys=True) if k == "HAS_THEME"),
                key=lambda d: -G.nodes[d]["n_papers"])
    label = G.nodes[fid]["label"]
    table = {"columns": ["#", "Dataset", "Papers", "PageRank", "Community"],
             "rows": [[i, G.nodes[d]["label"], G.nodes[d]["n_papers"],
                       round(G.nodes[d]["pagerank"], 5), G.nodes[d]["community"]]
                      for i, d in enumerate(ds[:15], 1)],
             "ids": ds[:15]}
    return _result("field", f"Top datasets in {label} ({len(ds)} in total)",
                   vz.scene_field(G, H, label, 40), spacing, table=table)


def _act_search(G, H, a: dict, spacing: float) -> dict:
    text = str(a.get("text") or "").strip()
    hits = search_datasets(G, text, limit=15) if text else []
    if not hits:
        raise ValueError(f"No datasets match '{text}'. Try different keywords.")
    table = {"columns": ["#", "Dataset", "Papers", "Fields", "Match score"],
             "rows": [[i, G.nodes[d]["label"], G.nodes[d]["n_papers"],
                       ", ".join(G.nodes[f]["label"] for f in out_by_rel(G, d, "HAS_THEME")),
                       round(s, 1)] for i, (d, s) in enumerate(hits, 1)],
             "ids": [d for d, _ in hits]}
    return _result("search", f"Datasets matching '{text}'",
                   vz.scene_search(G, H, text, 25), spacing, table=table)


_HANDLERS: dict[str, Callable[..., dict]] = {
    "profile": _act_profile, "recommend": _act_recommend, "path": _act_path,
    "compare": _act_compare, "bridges": _act_bridges, "field": _act_field,
    "search": _act_search}


def run_action(G: nx.MultiDiGraph, H: nx.Graph, action: str, args: dict) -> dict[str, Any]:
    """Execute one query action; errors come back as ``{"ok": False, "error": ...}``."""
    handler = _HANDLERS.get(action)
    if handler is None:
        return {"ok": False, "error": "I couldn't work out what to look up. Try naming a "
                                      "dataset (e.g. ImageNet) or a field (e.g. Biology)."}
    try:
        return handler(G, H, args, _num(args, "spacing", 1.0, 0.3, 4.0))
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
