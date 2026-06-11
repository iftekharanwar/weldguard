"""WeldGuard AI Assistant — Claude-powered contextual chatbot.

Chatbot renders in the main content area (bottom of each tab).
Report panel renders on the right side.
Sidebar stays clean — navigation only.
"""
import os
import anthropic
import streamlit as st
import numpy as np
from datetime import datetime


CLAUDE_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL = "claude-sonnet-4-20250514"

DEFECT_LABELS = {
    "00": "good_weld", "01": "excessive_penetration", "02": "burn_through",
    "06": "overlap", "07": "lack_of_fusion", "08": "excessive_convexity",
    "11": "crater_cracks",
}

SYSTEM_PROMPT = """You are WeldGuard AI — an expert welding metallurgist and thermal imaging analyst embedded in the WeldGuard dashboard (Therness Hackathon 2026, Politecnico di Torino).

You have DIRECT ACCESS to the analysis data provided below. When answering:
- ALWAYS cite specific numbers from the data (pool area values, temperatures, anomaly timestamps, prediction probabilities)
- Explain the metallurgical significance — what does each metric mean physically for the weld joint
- Connect thermal patterns to microstructure: heat input affects grain size, HAZ width, residual stress
- Relate anomalies to real weld defects: pool area spikes → burn-through (excessive heat melts through), pool drops → lack of fusion (insufficient heat), high spatter → unstable arc, asymmetric pool → misalignment/overlap

Defect metallurgy:
- 00 good_weld: Proper penetration, consistent bead width, stable thermal profile, good fusion at root and sidewalls
- 01 excessive_penetration: Too much heat input → metal melts through root → visible drop-through, thermal shows sustained high pool area
- 02 burn_through: Extreme heat → hole forms → complete material loss, thermal shows sudden pool area explosion then collapse
- 06 overlap: Weld metal rolls over base metal without fusion → cold lap at toe, thermal shows asymmetric pool shifted to one side
- 07 lack_of_fusion: Insufficient heat at sidewall/root → no metallurgical bond, thermal shows consistently small pool area, low temperatures
- 08 excessive_convexity: Too much filler metal or too low heat → tall narrow bead, stress concentration at toes, thermal shows narrow but intense pool
- 11 crater_cracks: Arc extinguished too fast → shrinkage cavity at end → hot cracking in crater, thermal shows sudden temperature drop at weld end

The system uses XGBoost classifiers trained on thermal, audio, and sensor features. Model selection is automatic based on data availability.

CRITICAL RULES:
1. If ANALYSIS DATA section is empty or says "none", tell user to run analysis first. Still answer general metallurgy questions.
2. When data IS present, be SPECIFIC — quote the exact numbers from the context.
3. Keep answers focused — 150-300 words max. Use bullet points.
4. When explaining anomalies, tell the user what PHYSICALLY happened in the weld at that moment.
5. For graph intercepts: explain the metallurgical significance of the specific metric being shown.
6. NEVER re-interpret or second-guess the model's FINAL VERDICT. The "FINAL VERDICT" field in the context IS the model's decision — report it exactly as stated. Do NOT apply threshold logic yourself. The system already applied the threshold and made the decision. If it says GOOD WELD, it IS a good weld. If it says DEFECT, it IS a defect.
7. The p(defect) value is just a probability score for context — do NOT use it to override the final verdict.
"""


def _get_client():
    if "claude_client" not in st.session_state:
        st.session_state.claude_client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)
    return st.session_state.claude_client


def _init_chat_state():
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = {}
    if "chat_report" not in st.session_state:
        st.session_state.chat_report = []
    if "chat_page_context" not in st.session_state:
        st.session_state.chat_page_context = {}


def set_page_context(page: str, context: str):
    """Store analysis context persistently in session_state."""
    _init_chat_state()
    st.session_state.chat_page_context[page] = context


def _build_full_context(page: str) -> str:
    """Build rich data context by reading session_state directly."""
    _init_chat_state()
    parts = [f"CURRENT TAB: {page}"]

    explicit = st.session_state.chat_page_context.get(page, "")
    if explicit:
        parts.append(f"ANALYSIS DATA:\n{explicit}")

    if page == "Dataset Overview":
        parts.append("STATUS: Always available — shows dataset stats.")

    elif page == "Sample Explorer":
        keys = [k for k in st.session_state if isinstance(k, str) and k.startswith("explorer_vid_")]
        if keys or explicit:
            parts.append("STATUS: Sample analyzed.")
        else:
            parts.append("STATUS: No sample analyzed yet. Select a weld run first.")

    elif page == "Thermal Analysis":
        if not explicit:
            parts.append("STATUS: Select a defect type to explore its thermal signature.")

    elif page == "Trail Analysis":
        if not explicit:
            parts.append("STATUS: No trail analysis run. Click 'Analyze Trail' first.")

    elif page == "Model Performance":
        perf_context = "STATUS: Always available — shows model evaluation on validation set."
        if explicit:
            perf_context += f"\n{explicit}"
        else:
            perf_context += "\nNote: Run the Model Performance tab to see specific metrics."
        parts.append(perf_context)

    elif page == "Run Inference":
        has_result = "upload_player_vid" in st.session_state or any(
            k for k in st.session_state if isinstance(k, str) and k.startswith("ds_player_vid"))
        if has_result or explicit:
            parts.append("STATUS: Inference completed.")
        else:
            parts.append("STATUS: No inference run. Upload files or pick from dataset.")

    elif page == "Real-Time Detection":
        _add_rt_context(parts)

    return "\n".join(parts)


def _add_rt_context(parts):
    """Build detailed real-time detection context from session_state."""
    vc_done = st.session_state.get("vc_done", False)
    rt_done = st.session_state.get("rt_done", False)
    pc_done = st.session_state.get("pc_done", False)

    if not (vc_done or rt_done or pc_done):
        explicit = st.session_state.chat_page_context.get("Real-Time Detection", "")
        if not explicit:
            parts.append("STATUS: No detection performed. Start a stream first.")
        return

    for prefix, label, done_key in [
        ("vc", "Virtual Camera", "vc_done"),
        ("rt", "Live Camera", "rt_done"),
        ("pc", "Phone Camera", "pc_done"),
    ]:
        if not st.session_state.get(done_key, False):
            continue

        parts.append(f"STATUS: {label} analysis COMPLETED.")

        pred = st.session_state.get(f"{prefix}_prediction")
        pdef = st.session_state.get(f"{prefix}_p_defect")
        anom_count = st.session_state.get(f"{prefix}_anomalies_count", 0)
        if pred is not None:
            parts.append(f"PREDICTION: code={pred} ({DEFECT_LABELS.get(pred, '?')}) p(defect)={pdef:.4f}" if pdef else f"PREDICTION: code={pred}")
            parts.append(f"ANOMALIES: {anom_count} total")

        feats = st.session_state.get(f"{prefix}_frame_feats", [])
        if feats:
            _add_frame_stats(parts, feats, label)


def _add_frame_stats(parts, feats, label):
    """Add detailed frame-level statistics to context."""
    areas = [f.get("pool_area", 0) for f in feats]
    syms = [f.get("pool_symmetry", 0) for f in feats]
    spatters = [f.get("spatter_count", 0) for f in feats]
    hots = [f.get("hot_pixel_ratio", 0) for f in feats]
    active = [f for f in feats if f.get("pool_area", 0) > 0]
    duration = feats[-1].get("timestamp", 0) if feats else 0

    parts.append(
        f"{label} DATA: {len(feats)} frames, {duration:.1f}s duration, {len(active)} active frames\n"
        f"Pool area: mean={np.mean(areas):.0f}px max={np.max(areas):.0f}px min={np.min(areas):.0f}px std={np.std(areas):.0f}px\n"
        f"Symmetry: mean={np.mean(syms):.3f} min={np.min(syms):.3f}\n"
        f"Spatter: total={int(np.sum(spatters))} max/frame={int(np.max(spatters))} mean/frame={np.mean(spatters):.1f}\n"
        f"Hot pixel ratio: mean={np.mean(hots)*100:.2f}% max={np.max(hots)*100:.2f}%"
    )

    from weldguard.thermal.processor import detect_anomaly_frames
    anomalies = detect_anomaly_frames(feats)
    if anomalies:
        anom_details = []
        for a in anomalies[:15]:
            anom_details.append(f"t={a['timestamp']:.1f}s: {','.join(a['reasons'])} (area={a.get('pool_area',0):.0f} sym={a.get('symmetry',0):.2f} spatter={a.get('spatter',0)})")
        parts.append(f"ANOMALY DETAILS:\n" + "\n".join(anom_details))

    if areas:
        peak_idx = int(np.argmax(areas))
        drop_idx = int(np.argmin([a for a in areas if a > 0])) if any(a > 0 for a in areas) else 0
        parts.append(
            f"KEY MOMENTS: peak pool at t={feats[peak_idx].get('timestamp',0):.1f}s ({areas[peak_idx]:.0f}px), "
            f"smallest active pool at t={feats[drop_idx].get('timestamp',0):.1f}s"
        )


def _call_claude(messages: list, full_context: str) -> str:
    client = _get_client()
    system = SYSTEM_PROMPT + f"\n\n=== ANALYSIS CONTEXT ===\n{full_context}\n=== END CONTEXT ==="
    api_messages = [{"role": m["role"], "content": m["content"]} for m in messages]

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=system,
            messages=api_messages,
        )
        return response.content[0].text
    except Exception as e:
        return f"Error: {str(e)}"


def _generate_title(question: str, answer: str) -> str:
    """Generate a short title (5-8 words) from Q&A."""
    q = question.strip()
    if len(q) < 40:
        return q
    ql = q.lower()
    for sep in ["?", ".", ","]:
        if sep in ql[:50]:
            return q[:ql.index(sep)+1]
    return q[:40].strip() + "..."


def render_chatbot(page: str):
    """Render chat (left) + report (right) in the MAIN content area."""
    _init_chat_state()

    st.markdown("---")

    if page not in st.session_state.chat_messages:
        st.session_state.chat_messages[page] = []

    messages = st.session_state.chat_messages[page]
    report = st.session_state.chat_report

    # Two columns: chat on left, report on right
    col_chat, col_report = st.columns([3, 1])

    # ── LEFT: Chat ──
    with col_chat:
        st.markdown("#### Ask WeldGuard AI")

        chat_container = st.container(height=300)
        with chat_container:
            if not messages:
                st.caption(f"Ask anything about {page}...")
            for msg in messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        # Use a form so Enter submits AND the input clears after submit
        with st.form(key=f"chat_form_{page}", clear_on_submit=True):
            user_input = st.text_input(
                "Message",
                placeholder=f"Ask about {page}...",
                label_visibility="collapsed",
            )
            fc1, fc2 = st.columns([5, 1])
            with fc1:
                send_clicked = st.form_submit_button("Send", type="primary", use_container_width=True)
            with fc2:
                clear_clicked = st.form_submit_button("Clear", use_container_width=True)

        if clear_clicked:
            st.session_state.chat_messages[page] = []

        if send_clicked and user_input and user_input.strip():
            q = user_input.strip()
            messages.append({"role": "user", "content": q})
            full_context = _build_full_context(page)
            with st.spinner("Thinking..."):
                answer = _call_claude(messages, full_context)
            messages.append({"role": "assistant", "content": answer})
            st.session_state.chat_report.append({
                "timestamp": datetime.now().strftime("%H:%M"),
                "page": page,
                "title": _generate_title(q, answer),
                "question": q,
                "answer": answer,
            })
            st.session_state.chat_messages[page] = messages
            # Show new messages inline — no rerun so analysis results stay
            with chat_container:
                with st.chat_message("user"):
                    st.markdown(q)
                with st.chat_message("assistant"):
                    st.markdown(answer)

    # ── RIGHT: Report ──
    with col_report:
        st.markdown("#### Chat Report")
        if not report:
            st.caption("No conversations yet.")
        else:
            pages_seen = []
            for e in report:
                if e["page"] not in pages_seen:
                    pages_seen.append(e["page"])

            for pg in pages_seen:
                entries = [e for e in report if e["page"] == pg]
                with st.expander(f"{pg} ({len(entries)})", expanded=(pg == page)):
                    for e in entries:
                        st.caption(f"`{e['timestamp']}` {e['title']}")

            report_md = _generate_report_markdown(report)
            st.download_button(
                "Export Report", data=report_md,
                file_name=f"weldguard_report_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                mime="text/markdown", key=f"dl_report_{page}",
            )

            if st.button("Clear History", key=f"clear_hist_{page}"):
                st.session_state.chat_messages = {}
                st.session_state.chat_report = []
                st.session_state.chat_page_context = {}


def explain_graph(graph_type: str, data_summary: str, page: str):
    """Show a 'Learn More' expander below a graph with metallurgical explanation."""
    _init_chat_state()

    GRAPH_METALLURGY = {
        "pool_area_timeline": {
            "title": "Pool Area — Metallurgical Significance",
            "base": (
                "The **weld pool area** directly reflects **heat input** into the joint. "
                "In metallurgical terms:\n\n"
                "- **Larger pool** = more heat input -> wider HAZ, coarser grain structure, "
                "higher risk of burn-through and excessive penetration\n"
                "- **Smaller pool** = less heat input -> narrower HAZ but risk of lack of fusion at sidewalls/root\n"
                "- **Pool area spikes** indicate sudden increases in energy (arc voltage/current surge)\n"
                "- **Pool area drops** signal momentary loss of energy transfer\n"
                "- **Consistent pool area** (low CV) indicates stable arc energy and uniform penetration depth"
            ),
        },
        "hot_pixel_ratio": {
            "title": "Hot Pixel Ratio — Thermal Distribution",
            "base": (
                "The **hot pixel ratio** measures the fraction of the frame above the hot threshold (200). "
                "Metallurgically:\n\n"
                "- **High ratio** = large molten zone + significant HAZ -> risk of grain coarsening, reduced toughness\n"
                "- **Ratio spikes** = sudden energy bursts that can cause localized overheating\n"
                "- **Steady ratio** = controlled heat input -> predictable microstructure development"
            ),
        },
        "spatter_count": {
            "title": "Spatter — Arc Stability Analysis",
            "base": (
                "**Spatter** is ejected molten metal from the weld pool. "
                "It's a direct indicator of **arc instability**:\n\n"
                "- **High spatter** = turbulent metal transfer, gas entrapment, or excessive current\n"
                "- **Spatter bursts** indicate sudden process disturbances "
                "(wire feed instability, shielding gas interruption)\n"
                "- In MIG/MAG welding, spatter depends on transfer type: "
                "short-circuit (most), globular (moderate), spray (least)"
            ),
        },
        "pool_symmetry": {
            "title": "Pool Symmetry — Bead Geometry",
            "base": (
                "**Pool symmetry** measures left-right heat balance (0=asymmetric, 1=symmetric):\n\n"
                "- **Symmetry < 0.5** = heat concentrated on one side -> risk of **overlap defect**\n"
                "- **Causes**: torch misalignment, uneven gap, magnetic arc blow\n"
                "- **Sudden drops** may indicate torch drifted off joint centerline"
            ),
        },
        "trail_width": {
            "title": "Trail Width — Bead Consistency",
            "base": (
                "The **trail width** is the solidified bead width behind the arc:\n\n"
                "- **Consistent width** (low CV) = stable travel speed and heat input\n"
                "- **Width variation** = changing heat input -> irregular bead profile\n"
                "- **Wide trail** = high heat input, slow travel -> risk of excessive reinforcement\n"
                "- **Narrow trail** = low heat input, fast travel -> risk of undercut"
            ),
        },
        "trail_uniformity": {
            "title": "Trail Temperature Uniformity — Cooling Behavior",
            "base": (
                "**Uniformity** measures how evenly the trail cools (1.0 = perfectly uniform):\n\n"
                "- **High uniformity** = even cooling -> consistent grain structure, lower residual stress\n"
                "- **Low uniformity** = hot/cold spots -> risk of hot cracking, uneven hardness\n"
                "- Rapid non-uniform cooling creates martensitic regions in carbon steel"
            ),
        },
        "trail_cooling_rate": {
            "title": "Cooling Rate — Microstructure Development",
            "base": (
                "The **cooling rate** controls phase transformation in the solidified weld:\n\n"
                "- **Fast cooling** -> finer grains but risk of martensite (hard, brittle)\n"
                "- **Slow cooling** = coarser grains, more ferrite/pearlite (softer)\n"
                "- **Optimal**: carbon steel wants 5-25 C/s to avoid martensite"
            ),
        },
        "trail_area": {
            "title": "Trail Area — Solidified Bead Volume",
            "base": (
                "The **trail area** is the footprint of recently solidified weld metal:\n\n"
                "- **Large area** = more deposited metal, higher heat input\n"
                "- **Area drops** = welding interruption or sudden speed increase\n"
                "- **Steady area** = consistent deposition rate"
            ),
        },
    }

    info = GRAPH_METALLURGY.get(graph_type)
    if not info:
        return

    with st.expander(f"Learn More: {info['title']}", expanded=False):
        st.markdown(info["base"])
        if data_summary:
            st.markdown(f"**Your data:** {data_summary}")


def _generate_report_markdown(report: list) -> str:
    lines = [
        "# WeldGuard Analysis Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Platform:** WeldGuard v3.1 — Therness Hackathon 2026",
        f"**Q&A Exchanges:** {len(report)}",
        "", "---", "",
    ]

    pages_seen = []
    for e in report:
        if e["page"] not in pages_seen:
            pages_seen.append(e["page"])

    for pg in pages_seen:
        entries = [e for e in report if e["page"] == pg]
        lines.append(f"## {pg}")
        lines.append("")
        for i, e in enumerate(entries):
            lines.append(f"### Q{i+1} — {e['timestamp']}")
            lines.append(f"**{e['question']}**")
            lines.append("")
            lines.append(e["answer"])
            lines.append("")
            lines.append("---")
            lines.append("")

    lines.append("*WeldGuard AI Assistant — Therness Hackathon 2026*")
    return "\n".join(lines)
