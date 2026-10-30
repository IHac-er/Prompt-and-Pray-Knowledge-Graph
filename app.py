"""Unified Single-Entry GUI Application for the DSKG Knowledge Graph.

Combines Pillar 2 (Interactive PyVis Graph Visualization) and Pillar 3
(Profile, Recommendation, Pathfinding, Bridge Detection, Comparison & AI Graph-RAG)
into a single interactive desktop/browser dashboard.

Run via double-click on `run_app.bat` (Windows) / `run_app.command` (Mac/Linux)
or from terminal:
    streamlit run app.py
"""
from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.graph_builder import dataset_nodes, load_graph
from src.graph_engine import (
    analyze_dataset_profile,
    compare_datasets,
    find_bridge_datasets,
    find_cross_domain_paths,
    format_bridges,
    format_path_result,
    format_profile,
    format_recommendations,
    recommend_datasets,
    scene_path,
)
from src.llm_rag import ask_graph_with_llm
from src.visualizer import (
    Scene,
    _build_net,
    inject_controls,
    scene_community,
    scene_dataset,
    scene_field,
    scene_map,
    scene_overview,
    scene_search,
)

st.set_page_config(
    page_title="DSKG Explorer & AI Query Engine",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading Knowledge Graph (kg.pkl) into memory...")
def get_graphs(graph_path: str = "data/processed/kg.pkl"):
    G, H = load_graph(Path(graph_path))
    ds_list = sorted(dataset_nodes(G), key=lambda d: -G.nodes[d].get("n_papers", 0))
    ds_options = [
        f"{G.nodes[d]['label']} [{d}] ({G.nodes[d].get('n_papers', 0):,} papers)"
        for d in ds_list
    ]
    ds_map = dict(zip(ds_options, ds_list))

    fields = sorted(
        [(n, d["label"], G.in_degree(n)) for n, d in G.nodes(data=True) if d.get("type") == "Field"],
        key=lambda x: -x[2],
    )
    communities = sorted({G.nodes[d].get("community", -1) for d in ds_list} - {-1})
    return G, H, ds_options, ds_map, fields, communities


def render_scene_inline(scene: Scene, spacing: float = 1.0, height: int = 700) -> None:
    """Render a visualizer Scene directly inside the GUI window."""
    try:
        net = _build_net(scene, "in_line", spacing)
        raw_html = net.generate_html()
    except UnicodeDecodeError:
        net = _build_net(scene, "remote", spacing)
        raw_html = net.generate_html()
    page_html = inject_controls(raw_html, scene)
    for note in scene.notes:
        st.caption(f"ℹ️ {note}")
    st.caption(f"Showing **{len(scene.nodes):,}** nodes and **{len(scene.edges):,}** edges.")
    components.html(page_html, height=height, scrolling=False)


def main() -> None:
    kg_path = Path("data/processed/kg.pkl")
    if not kg_path.exists():
        st.error(f"`{kg_path}` not found! Run `python -m src.graph_builder` first.")
        st.stop()

    G, H, ds_options, ds_map, fields, communities = get_graphs(str(kg_path))

    # ---- Sidebar: Global Stats, Navigation & Free LLM Key ----
    with st.sidebar:
        st.title("🕸️ DSKG Studio")
        st.caption("Interactive Knowledge Graph Explorer & AI Query Workbench")

        col1, col2 = st.columns(2)
        col1.metric("Total Nodes", f"{G.number_of_nodes():,}")
        col2.metric("Total Edges", f"{G.number_of_edges():,}")
        col3, col4 = st.columns(2)
        col3.metric("Datasets", f"{H.number_of_nodes():,}")
        col4.metric("Co-Citations", f"{H.number_of_edges():,}")

        st.divider()
        app_mode = st.radio(
            "Select Workspace",
            [
                "💬 AI Natural Language Q&A",
                "🌐 Visual Graph Explorer",
                "🔍 Dataset Profile & Impact",
                "🎯 Hybrid Recommender",
                "🛤️ Cross-Domain Path Finder",
                "🌉 Interdisciplinary Bridges",
                "⚖️ Compare Datasets",
            ],
        )
        st.divider()
        spacing = st.slider("Graph Node Spacing", min_value=0.8, max_value=2.5, value=1.2, step=0.1)

        st.divider()
        st.markdown("### 🤖 AI Engine Settings")
        default_key = os.environ.get("GROQ_API_KEY", "")
        groq_key = st.text_input(
            "Groq API Key (Free at console.groq.com)",
            value=default_key,
            type="password",
            help="Leave blank to use the built-in offline Graph-RAG engine, or paste a free Groq key for Llama-3.3-70B natural language understanding.",
        )

    # ======================================================================= #
    # 1. AI NATURAL LANGUAGE Q&A (Agentic Graph-RAG + Auto-Visualization)
    # ======================================================================= #
    if app_mode == "💬 AI Natural Language Q&A":
        st.header("💬 AI-Powered Natural Language Graph Q&A")
        st.caption(
            "Ask any question in natural human language. The engine routes your intent to the exact NetworkX graph algorithms, synthesizes a grounded answer, and visualizes the matching subgraph."
        )

        sample_q = st.selectbox(
            "Quick Demo Questions (or type anything below):",
            [
                "(Type a custom question below)",
                "How are ImageNet and GenBank connected across disciplines?",
                "What would happen to the graph if ImageNet were removed, and what are its top co-cited datasets?",
                "Compare ImageNet and CIFAR-10 in terms of impact, community, and shared citations.",
                "Can you recommend some novel, unconnected datasets that complement ImageNet?",
                "Which datasets act as the strongest interdisciplinary bridges in Biology?",
                "What are the most influential datasets in Computer science?",
                "Find datasets related to protein structure prediction and summarize the top match.",
            ],
        )

        user_q = st.text_input(
            "Ask Anything About the Knowledge Graph:",
            value="" if sample_q == "(Type a custom question below)" else sample_q,
            placeholder="e.g., Which datasets bridge Medicine and Computer Science?",
        )

        if st.button("🚀 Query Knowledge Graph", type="primary") or user_q:
            if user_q.strip():
                with st.spinner("Analyzing intent, traversing knowledge graph & synthesizing answer..."):
                    res = ask_graph_with_llm(G, H, user_q.strip(), api_key=groq_key)

                # Show AI / Grounded Response
                st.subheader("🧠 Answer")
                st.markdown(res["answer"])

                # Show Executed Graph Tool & Raw Verified Data
                with st.expander("🔎 View Graph-RAG Tool Plan & Verified Subgraph Data (Zero-Hallucination Proof)"):
                    st.json(res["plan"])
                    st.code(res["raw_context"], language="text")

                # Automatically render the interactive graph if the query produced a Scene!
                if res["scene"] is not None:
                    st.subheader("🕸️ Automatically Generated Interactive Subgraph")
                    render_scene_inline(res["scene"], spacing=spacing, height=650)

    # ======================================================================= #
    # 2. VISUAL GRAPH EXPLORER (All Pillar 2 Views in One Place)
    # ======================================================================= #
    elif app_mode == "🌐 Visual Graph Explorer":
        st.header("🌐 Interactive Knowledge Graph Explorer")

        view_type = st.selectbox(
            "Choose Graph View Mode",
            [
                "Community Overview (Whole Graph Summary)",
                "Dataset Neighborhood (Ego Graph + Shared Papers)",
                "Field of Study Subgraph",
                "Community Cluster Subgraph",
                "Keyword / Topic Search Subgraph",
                "Full Dataset Map (All Datasets & Connecting Entities)",
            ],
        )

        if view_type == "Community Overview (Whole Graph Summary)":
            withFields = st.checkbox("Include Field-of-Study Bridge Nodes (Orange Diamonds)", value=True)
            scene = scene_overview(G, H, with_fields=withFields)
            render_scene_inline(scene, spacing=spacing)

        elif view_type == "Dataset Neighborhood (Ego Graph + Shared Papers)":
            c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
            chosen_label = c1.selectbox("Select or Type Dataset", ds_options)
            neighbors = c2.slider("Co-cited Neighbors", 3, 35, 12)
            papers = c3.slider("Shared Papers", 0, 30, 10)
            rank_by = c4.selectbox("Rank Neighbors By", ["weight", "jaccard"])

            ds_node = ds_map[chosen_label]
            scene = scene_dataset(G, H, ds_node, neighbors=neighbors, papers=papers, rank=rank_by)
            render_scene_inline(scene, spacing=spacing)

        elif view_type == "Field of Study Subgraph":
            c1, c2 = st.columns([3, 1])
            field_names = [f"{label} ({deg} datasets)" for _, label, deg in fields]
            chosen_field_idx = c1.selectbox(
                "Select Field of Study", range(len(field_names)), format_func=lambda i: field_names[i]
            )
            top_n = c2.slider("Max Datasets to Display", 10, 150, 50)

            field_label = fields[chosen_field_idx][1]
            scene = scene_field(G, H, field_label, top=top_n)
            render_scene_inline(scene, spacing=spacing)

        elif view_type == "Community Cluster Subgraph":
            c1, c2 = st.columns([3, 1])
            cid = c1.selectbox("Select Louvain Community ID", communities)
            top_n = c2.slider("Max Datasets to Display", 10, 150, 60)

            scene = scene_community(G, H, cid, top=top_n)
            render_scene_inline(scene, spacing=spacing)

        elif view_type == "Keyword / Topic Search Subgraph":
            c1, c2 = st.columns([3, 1])
            query_text = c1.text_input("Search Keyword / Topic", value="machine learning")
            top_n = c2.slider("Max Datasets", 5, 80, 25)
            if query_text.strip():
                try:
                    scene = scene_search(G, H, query_text.strip(), top=top_n)
                    render_scene_inline(scene, spacing=spacing)
                except ValueError as e:
                    st.warning(str(e))

        elif view_type == "Full Dataset Map (All Datasets & Connecting Entities)":
            st.warning(
                "The Full Dataset Map renders all datasets and shared entities simultaneously. "
                "Click the button below to generate and render it (takes ~15-30 seconds to stabilize)."
            )
            if st.button("🚀 Render Full Knowledge Graph Map", type="primary"):
                with st.spinner("Constructing full map scene..."):
                    scene = scene_map(G, H)
                    render_scene_inline(scene, spacing=spacing)

    # ======================================================================= #
    # 3. DATASET PROFILE & REMOVAL IMPACT
    # ======================================================================= #
    elif app_mode == "🔍 Dataset Profile & Impact":
        st.header("🔍 Dataset Semantic Profile & Removal Impact Analysis")
        chosen_label = st.selectbox("Select Dataset", ds_options)
        ds_node = ds_map[chosen_label]

        prof = analyze_dataset_profile(G, H, ds_node)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Referencing Papers", f"{prof['n_papers']:,}", f"{prof['shared_papers']:,} co-citing")
        m2.metric("Co-Cited Datasets", f"{prof['co_cited_count']:,}", f"Weight: {prof['weighted_degree']:,}")
        m3.metric("PageRank", f"{prof['pagerank']:.6f}")
        m4.metric("Louvain Community", f"C{prof['community']}")

        tab_profile, tab_graph = st.tabs(["📋 Detailed Profile & Impact", "🕸️ Interactive Neighborhood Graph"])
        with tab_profile:
            col_a, col_b = st.columns([1, 1])
            with col_a:
                st.subheader("Metadata & Attribution")
                st.markdown(
                    f"**Node ID:** `{prof['node']}` | **Origin:** `{prof['origin']}` | **Issued:** `{prof['issued'] or 'N/A'}`"
                )
                if prof["identifier"]:
                    st.markdown(f"**Identifier:** {prof['identifier']}")
                if prof["fields"]:
                    st.markdown(f"**Fields of Study:** {', '.join(prof['fields'])}")
                if prof["creators"]:
                    st.markdown(f"**Creators:** {', '.join(prof['creators'][:10])}")
                if prof["keywords"]:
                    st.markdown(f"**Keywords:** {', '.join(prof['keywords'][:15])}")
                if prof["description"]:
                    st.markdown("**Description:**")
                    st.info(prof["description"])

            with col_b:
                st.subheader("Removal Impact Analysis (Criticality)")
                st.markdown(
                    f"- **Co-citation edges lost if removed:** `{prof['co_cited_count']:,}` edges "
                    f"(total shared-paper weight `{prof['weighted_degree']:,}`)\n"
                    f"- **External communities bridged:** `{len(prof['impact_bridged_communities'])}` "
                    f"(`{prof['impact_bridged_communities']}`)\n"
                    f"- **Datasets isolated if removed:** `{len(prof['impact_isolated_datasets'])}`"
                )
                if prof["impact_isolated_datasets"]:
                    st.caption(
                        "Datasets that would lose their only co-citation link: "
                        + ", ".join(prof["impact_isolated_datasets"][:8])
                    )

                if prof["top_cocited"]:
                    st.subheader("Top Co-Cited Datasets")
                    df_cocite = pd.DataFrame(prof["top_cocited"])
                    st.dataframe(df_cocite, use_container_width=True, hide_index=True)

            with st.expander("View Raw Formatted CLI Report"):
                st.code(format_profile(prof), language="text")

        with tab_graph:
            scene = scene_dataset(G, H, ds_node, neighbors=15, papers=10)
            render_scene_inline(scene, spacing=spacing)

    # ======================================================================= #
    # 4. HYBRID RECOMMENDER
    # ======================================================================= #
    elif app_mode == "🎯 Hybrid Recommender":
        st.header("🎯 Multi-Signal Dataset Recommendation Engine")
        c1, c2, c3 = st.columns([3, 1, 1])
        chosen_label = c1.selectbox("Target Dataset", ds_options)
        top_k = c2.slider("Top N Results", 5, 30, 10)
        novel_only = c3.checkbox("Novel Only (Unconnected Link Prediction)", value=False)

        ds_node = ds_map[chosen_label]
        recs = recommend_datasets(G, H, ds_node, top=top_k, novel_only=novel_only)

        if recs:
            rows = []
            for r in recs:
                rows.append({
                    "Node ID": r.node,
                    "Title": r.title,
                    "Hybrid Score": r.total_score,
                    "Co-Citations": r.cocite_weight,
                    "Jaccard": round(r.jaccard, 4),
                    "Adamic-Adar": r.adamic_adar,
                    "Papers": r.n_papers,
                    "Community": f"C{r.community}",
                    "Shared Fields": ", ".join(r.shared_fields[:3]),
                    "Shared Keywords": ", ".join(r.shared_keywords[:3]),
                    "Shared Creators": ", ".join(r.shared_agents[:2]),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            with st.expander("View Formatted Text Report"):
                st.code(format_recommendations(G, ds_node, recs, novel_only=novel_only), language="text")
        else:
            st.info("No recommendations found for this configuration.")

    # ======================================================================= #
    # 5. CROSS-DOMAIN PATH FINDER
    # ======================================================================= #
    elif app_mode == "🛤️ Cross-Domain Path Finder":
        st.header("🛤️ Cross-Domain Co-Citation & Semantic Path Finder")
        c1, c2 = st.columns(2)
        src_label = c1.selectbox("Source Dataset", ds_options, index=0)
        dst_label = c2.selectbox("Target Dataset", ds_options, index=min(1, len(ds_options) - 1))

        src_node = ds_map[src_label]
        dst_node = ds_map[dst_label]

        res = find_cross_domain_paths(G, H, src_node, dst_node)
        st.code(format_path_result(G, res), language="text")

        st.subheader("Interactive Path Graph")
        sc = scene_path(G, H, res)
        render_scene_inline(sc, spacing=spacing, height=650)

    # ======================================================================= #
    # 6. INTERDISCIPLINARY BRIDGES
    # ======================================================================= #
    elif app_mode == "🌉 Interdisciplinary Bridges":
        st.header("🌉 Interdisciplinary Bridge Datasets (Betweenness & Cross-Community)")
        c1, c2 = st.columns([2, 1])
        field_filter_options = ["All Fields (Global)"] + [label for _, label, _ in fields]
        chosen_field = c1.selectbox("Filter by Field of Study", field_filter_options)
        top_k = c2.slider("Number of Bridge Datasets", 5, 50, 15)

        fq = None if chosen_field == "All Fields (Global)" else chosen_field
        rows = find_bridge_datasets(G, H, field_query=fq, top=top_k)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        with st.expander("View Formatted Text Table"):
            st.code(format_bridges(rows, field_query=fq), language="text")

    # ======================================================================= #
    # 7. COMPARE DATASETS
    # ======================================================================= #
    elif app_mode == "⚖️ Compare Datasets":
        st.header("⚖️ Side-by-Side Structural & Semantic Dataset Comparison")
        c1, c2 = st.columns(2)
        a_label = c1.selectbox("Dataset A", ds_options, index=0)
        b_label = c2.selectbox("Dataset B", ds_options, index=min(1, len(ds_options) - 1))

        ds_a = ds_map[a_label]
        ds_b = ds_map[b_label]
        st.code(compare_datasets(G, H, ds_a, ds_b), language="text")


if __name__ == "__main__":
    main()