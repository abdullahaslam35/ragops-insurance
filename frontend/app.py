import os
import time
import uuid
from typing import Any

import httpx
import pandas as pd
import streamlit as st

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")
INGESTION_URL = os.getenv("INGESTION_URL", "http://localhost:8004")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "insurance_policies")

st.set_page_config(
    page_title="Insurance policy RAGOps",
    page_icon=":material/shield:",
    layout="wide",
)

SUGGESTIONS: dict[str, str] = {
    ":blue[:material/medical_services:] International medical emergencies": (
        "Does international travel insurance cover medical emergencies?"
    ),
    ":green[:material/flight_takeoff:] Flight delay coverage": (
        "What risks and flight delays are covered under domestic air travel insurance?"
    ),
    ":orange[:material/gavel:] Baggage & policy exclusions": (
        "What are the major exclusions for checked-in baggage and dangerous activities?"
    ),
    ":violet[:material/currency_bitcoin:] Out-of-domain abstention test": (
        "What is the price of Bitcoin today?"
    ),
}


@st.cache_data(ttl=10, max_entries=8)
def fetch_service_health(url: str) -> dict[str, Any]:
    try:
        resp = httpx.get(url, timeout=2.5)
        return {"ok": resp.status_code == 200, "code": resp.status_code}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@st.cache_data(ttl=10, max_entries=4)
def fetch_qdrant_stats() -> dict[str, Any]:
    try:
        resp = httpx.get(f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}", timeout=3.0)
        resp.raise_for_status()
        res = resp.json().get("result", {})
        return {
            "ok": True,
            "status": res.get("status", "unknown"),
            "points_count": res.get("points_count", 0),
            "segments_count": res.get("segments_count", 0),
            "vector_size": (
                res.get("config", {})
                .get("params", {})
                .get("vectors", {})
                .get("size", 384)
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def query_rag(query: str, top_k: int, score_threshold: float) -> dict[str, Any]:
    resp = httpx.post(
        f"{GATEWAY_URL}/query",
        json={"query": query, "top_k": top_k, "score_threshold": score_threshold},
        timeout=45.0,
    )
    resp.raise_for_status()
    return resp.json()


# --- Session state initialization ---
chats: dict[str, list[dict[str, Any]]] = st.session_state.setdefault("chats", {})
open_id: str = st.session_state.setdefault("chat_id", uuid.uuid4().hex)
messages: list[dict[str, Any]] = chats.setdefault(open_id, [])
telemetry_log: list[dict[str, Any]] = st.session_state.setdefault("telemetry_log", [])


def open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id


def new_chat() -> None:
    if chats[st.session_state.chat_id]:
        st.session_state.chat_id = uuid.uuid4().hex


# --- Sidebar ---
with st.sidebar:
    st.markdown("### :material/shield: RAGOps Insurance")
    st.caption("Distributed RAG platform with Qdrant, Prometheus & Loki")

    st.button(
        "New conversation",
        icon=":material/edit_square:",
        width="stretch",
        on_click=new_chat,
    )

    with st.container(border=True):
        st.markdown("**System health**")
        gw_h = fetch_service_health(f"{GATEWAY_URL}/health")
        ing_h = fetch_service_health(f"{INGESTION_URL}/health")
        qd_s = fetch_qdrant_stats()

        col_a, col_b = st.columns(2)
        with col_a:
            if gw_h["ok"]:
                st.badge("Gateway", icon=":material/check_circle:", color="green")
            else:
                st.badge("Gateway", icon=":material/error:", color="red")
        with col_b:
            if ing_h["ok"]:
                st.badge("Ingestion", icon=":material/check_circle:", color="green")
            else:
                st.badge("Ingestion", icon=":material/error:", color="red")

        if qd_s["ok"]:
            st.caption(
                f"Qdrant: **{qd_s['points_count']}** vectors indexed ({qd_s['status']})"
            )
        else:
            st.caption("Qdrant: unreachable")

    with st.expander("Retrieval parameters", icon=":material/tune:"):
        top_k = st.slider("Top-K chunks", min_value=1, max_value=15, value=5)
        score_threshold = st.slider(
            "Similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.58,
            step=0.02,
            help="Queries below this cosine similarity score trigger abstention.",
        )

    non_empty_chats = [(cid, c) for cid, c in reversed(chats.items()) if c]
    if non_empty_chats:
        st.caption("Recent conversations")
        with st.container(gap=None):
            for cid, chat in non_empty_chats[:10]:
                first_q = chat[0]["content"][:42]
                label = f"**{first_q}**" if cid == open_id else first_q
                st.button(
                    label,
                    type="tertiary",
                    wrap=False,
                    key=f"chat_{cid}",
                    on_click=open_chat,
                    args=(cid,),
                )


# --- Header & Navigation ---
header_left, header_right = st.columns([3, 2], vertical_alignment="center")
with header_left:
    st.title("Insurance policy assistant", icon=":material/policy:")
with header_right:
    active_view = st.segmented_control(
        "Workspace view",
        options=["Policy assistant", "Knowledge base", "Telemetry"],
        default="Policy assistant",
        label_visibility="collapsed",
        width="stretch",
    )


def render_citations_and_chunks(msg: dict[str, Any]) -> None:
    citations = msg.get("citations", [])
    chunks = msg.get("retrieved_chunks", [])
    lat = msg.get("stage_latencies_ms", {})
    total_ms = msg.get("total_latency_ms")
    cost = msg.get("estimated_cost_usd", 0.0)

    if total_ms is not None:
        st.caption(
            f"Total: **{total_ms} ms** · Embedding: {lat.get('embedding_ms', 0)} ms · "
            f"Retrieval: {lat.get('retrieval_ms', 0)} ms · "
            f"Generation: {lat.get('generation_ms', 0)} ms · "
            f"Est. cost: `${cost:.6f}`"
        )

    if citations:
        with st.expander(f"Source citations ({len(citations)})", icon=":material/menu_book:"):
            for c in citations:
                st.markdown(
                    f":blue-badge[{c['source']}] :gray-badge[Page {c['page_number']}] "
                    f":green-badge[Score {c['score']}] — *{c.get('section', 'General')}*"
                )

    if chunks:
        with st.expander(f"Retrieved policy excerpts ({len(chunks)})", icon=":material/manage_search:"):
            for i, ch in enumerate(chunks, start=1):
                with st.container(border=True):
                    st.caption(
                        f"#{i} · **{ch['source']}** · Page {ch['page_number']} · "
                        f"Similarity `{ch['score']}`"
                    )
                    st.text(ch["text"])


# === VIEW 1: POLICY ASSISTANT ===
if active_view == "Policy assistant":
    for msg in messages:
        avatar = ":material/person:" if msg["role"] == "user" else ":material/smart_toy:"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant" and msg.get("steps"):
                total_s = round(msg.get("total_latency_ms", 0) / 1000, 2)
                with st.status(
                    f"RAG pipeline completed in {total_s}s",
                    type="compact",
                    state="complete",
                ):
                    for step in msg["steps"]:
                        with st.status(step["label"], type="step", state="complete"):
                            st.markdown(step["detail"])

            if msg.get("abstained"):
                st.warning(msg["content"], title="Insufficient policy evidence", icon=":material/gpp_maybe:")
            else:
                st.markdown(msg["content"])

            if msg["role"] == "assistant":
                render_citations_and_chunks(msg)
                st.feedback("thumbs", key=f"fb_{msg['id']}", persist_state="session")

    prompt = st.chat_input(
        "Ask about coverage, exclusions, eligibility, or claim procedures...",
        submit_mode="disable",
    )

    if not messages:
        st.space("small")
        suggestions_slot = st.empty()
        selected = suggestions_slot.pills(
            "Suggested questions",
            list(SUGGESTIONS.keys()),
            label_visibility="collapsed",
        )
        if selected:
            prompt = SUGGESTIONS[selected]
        if prompt:
            suggestions_slot.empty()

    if prompt:
        user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
        messages.append(user_msg)
        chats[open_id] = chats.pop(open_id)

        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            with st.status(":shimmer[Running RAG pipeline...]", type="compact") as status:
                try:
                    t0 = time.perf_counter()
                    res = query_rag(prompt, top_k=top_k, score_threshold=score_threshold)
                    lat = res.get("stage_latencies_ms", {})
                    chunks = res.get("retrieved_chunks", [])
                    steps = [
                        {
                            "label": f"Embed query ({lat.get('embedding_ms', 0)} ms)",
                            "detail": "Encoded user query into 384-dim `BAAI/bge-small-en-v1.5` vector.",
                        },
                        {
                            "label": f"Vector retrieval ({lat.get('retrieval_ms', 0)} ms)",
                            "detail": f"Matched **{len(chunks)}** chunks above threshold `{score_threshold}` from Qdrant.",
                        },
                        {
                            "label": f"Grounded generation ({lat.get('generation_ms', 0)} ms)",
                            "detail": (
                                "Abstained due to insufficient context."
                                if res.get("abstained")
                                else f"Generated cited response ({res.get('tokens', {}).get('output', 0)} output tokens)."
                            ),
                        },
                    ]
                    for step in steps:
                        with st.status(step["label"], type="step", state="complete"):
                            st.markdown(step["detail"])
                    total_s = round(res.get("total_latency_ms", 0) / 1000, 2)
                    status.update(label=f"RAG pipeline completed in {total_s}s", state="complete")

                    assistant_msg = {
                        "id": uuid.uuid4().hex,
                        "role": "assistant",
                        "content": res["answer"],
                        "abstained": res.get("abstained", False),
                        "citations": res.get("citations", []),
                        "retrieved_chunks": chunks,
                        "stage_latencies_ms": lat,
                        "total_latency_ms": res.get("total_latency_ms", round((time.perf_counter() - t0) * 1000, 2)),
                        "estimated_cost_usd": res.get("estimated_cost_usd", 0.0),
                        "steps": steps,
                    }
                    messages.append(assistant_msg)
                    telemetry_log.append(
                        {
                            "query": prompt[:32] + ("..." if len(prompt) > 32 else ""),
                            "embedding_ms": lat.get("embedding_ms", 0.0),
                            "retrieval_ms": lat.get("retrieval_ms", 0.0),
                            "generation_ms": lat.get("generation_ms", 0.0),
                            "total_ms": assistant_msg["total_latency_ms"],
                            "abstained": assistant_msg["abstained"],
                            "cost_usd": assistant_msg["estimated_cost_usd"],
                        }
                    )
                    st.rerun()
                except Exception as exc:
                    status.update(label="Pipeline error", state="error")
                    st.error(f"Failed to query API Gateway: {exc}", title="Backend error", icon=":material/error:")


# === VIEW 2: KNOWLEDGE BASE ===
elif active_view == "Knowledge base":
    st.subheader("Offline ingestion & vector store", icon=":material/database:")
    st.caption("Upload insurance policy PDFs independently without interrupting online query serving.")

    qd = fetch_qdrant_stats()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Collection status", qd.get("status", "unknown").upper() if qd["ok"] else "OFFLINE")
    m2.metric("Indexed chunks", qd.get("points_count", 0) if qd["ok"] else 0)
    m3.metric("Vector dimension", qd.get("vector_size", 384) if qd["ok"] else 0)
    m4.metric("Qdrant segments", qd.get("segments_count", 0) if qd["ok"] else 0)

    with st.container(border=True):
        st.markdown("**Ingest new policy PDF**")
        uploaded = st.file_uploader("Select an insurance policy PDF", type=["pdf"])
        if st.button("Ingest document", icon=":material/upload_file:", type="primary", disabled=uploaded is None):
            with st.spinner("Parsing, chunking, embedding, and indexing into Qdrant..."):
                try:
                    resp = httpx.post(
                        f"{INGESTION_URL}/ingest/file",
                        files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                        timeout=120.0,
                    )
                    data = resp.json()
                    if resp.status_code == 200:
                        if data.get("status") == "duplicate_skipped":
                            st.info(f"`{uploaded.name}` was already indexed (SHA-256 duplicate skipped).", icon=":material/content_copy:")
                        else:
                            st.success(
                                f"Indexed **{data.get('chunks_indexed', 0)}** chunks from `{uploaded.name}` in {data.get('duration_ms', 0)} ms.",
                                icon=":material/check_circle:",
                            )
                            fetch_qdrant_stats.clear()
                    else:
                        st.error(data.get("detail", "Ingestion failed"), icon=":material/error:")
                except Exception as exc:
                    st.error(f"Ingestion request failed: {exc}", icon=":material/error:")


# === VIEW 3: TELEMETRY ===
else:
    st.subheader("Session telemetry & observability", icon=":material/monitoring:")
    st.caption("Live per-stage latency breakdown and quick links to Grafana, Prometheus, and Qdrant.")

    total_q = len(telemetry_log)
    avg_lat = round(sum(x["total_ms"] for x in telemetry_log) / total_q, 1) if total_q else 0.0
    abst_rate = round(100 * sum(1 for x in telemetry_log if x["abstained"]) / total_q, 1) if total_q else 0.0
    total_cost = sum(x["cost_usd"] for x in telemetry_log)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Session queries", total_q)
    k2.metric("Avg E2E latency", f"{avg_lat} ms")
    k3.metric("Abstention rate", f"{abst_rate}%")
    k4.metric("Est. session cost", f"${total_cost:.6f}")

    if telemetry_log:
        df = pd.DataFrame(telemetry_log)
        chart_option = {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"top": 0},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "name": "Latency (ms)"},
            "dataset": {"source": df[["query", "embedding_ms", "retrieval_ms", "generation_ms"]]},
            "series": [
                {"type": "bar", "stack": "latency", "name": "Embedding (ms)"},
                {"type": "bar", "stack": "latency", "name": "Retrieval (ms)"},
                {"type": "bar", "stack": "latency", "name": "Generation (ms)"},
            ],
        }
        st.echarts_chart(
            chart_option,
            height=320,
            alt="Stacked bar chart showing embedding, retrieval, and generation latency in milliseconds for each session query.",
        )
    else:
        st.info("Run one or more queries in the Policy assistant view to populate live stage-latency charts.", icon=":material/info:")

    with st.container(horizontal=True):
        st.link_button("Open Grafana dashboards", "http://localhost:3000", icon=":material/dashboard:")
        st.link_button("Open Prometheus targets", "http://localhost:9090/targets", icon=":material/analytics:")
        st.link_button("Open Qdrant console", "http://localhost:6333/dashboard", icon=":material/database:")
