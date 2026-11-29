"""
==============================================================================
🔍 StockLens: Multi-Agent Stock Research & Earnings Intelligence Platform
==============================================================================
Production Web Dashboard
"""

import uuid
import streamlit as st
from langgraph.types import Command

from src.config import (
    NIFTY_50_TICKERS,
    DEFAULT_WATCHLIST,
    CHROMA_DIR,
    COLLECTION_NAME,
    OLLAMA_LLM_MODEL,
    OLLAMA_EMBED_MODEL
)
from src.tools.market import fetch_stock_data
from src.rag.hybrid_retriever import search_transcripts, get_chroma_db
from src.rag.evaluator import execute_crag_synthesis
from src.rag.ingest import ingest_pdf_transcript
from src.rag.web_fetcher import discover_concall_transcripts, fetch_and_index_company_transcript
from src.rag.screener import NIFTY_SECTORS, run_cross_company_screener
from src.graphs.council_graph import council_app
from src.graphs.hitl_desk import trade_desk_app

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="StockLens | Multi-Agent Equity Research",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header { font-size: 2.1rem; font-weight: 700; color: #1E3A8A; margin-bottom: 2px; }
    .sub-header { font-size: 1.0rem; color: #4B5563; margin-bottom: 20px; }
    .status-badge { display: inline-block; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; }
    .badge-transcripts { background-color: #DEF7EC; color: #03543F; }
    .badge-web { background-color: #FEF08A; color: #854D0E; }
    .trace-box { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px; font-family: monospace; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# Session State Initialization
if "trade_session_id" not in st.session_state:
    st.session_state["trade_session_id"] = f"session_{uuid.uuid4().hex[:8]}"
if "pending_order" not in st.session_state:
    st.session_state["pending_order"] = None
if "trade_history" not in st.session_state:
    st.session_state["trade_history"] = []

# -----------------------------------------------------------------------------
# 1. Sidebar Controls
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 🔍 StockLens")
st.sidebar.caption("Multi-Agent Equity Research (Nifty 50)")

ticker_selection = st.sidebar.selectbox(
    "Select Nifty 50 Ticker:",
    options=NIFTY_50_TICKERS,
    index=0
)
custom_ticker = st.sidebar.text_input("Or enter symbol (e.g. INFY.NS, TATAMOTORS.NS):", "")
selected_ticker = custom_ticker.strip().upper() if custom_ticker else ticker_selection

st.sidebar.divider()
st.sidebar.markdown("### ⚙️ Engine Status")
st.sidebar.success(f"🧠 LLM: `{OLLAMA_LLM_MODEL}`")
st.sidebar.success(f"📊 Embedder: `{OLLAMA_EMBED_MODEL}`")

try:
    vector_db = get_chroma_db()
    doc_count = vector_db._collection.count()
    st.sidebar.info(f"📂 ChromaDB: `{doc_count} chunks indexed`")
except Exception:
    st.sidebar.warning("📂 ChromaDB: Connecting...")

st.sidebar.divider()
st.sidebar.caption("Sovereign Execution: 100% Offline & Private inference via Ollama.")

# -----------------------------------------------------------------------------
# 2. Main Dashboard Header & Stock Valuation
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">🔍 StockLens</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Director-Supervised Multi-Agent Equity Council & Earnings Intelligence</div>', unsafe_allow_html=True)

data = fetch_stock_data(selected_ticker)

if "error" in data:
    st.error(f"Failed to fetch market data for {selected_ticker}: {data['error']}")
else:
    # Valuation Metrics Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label=f"{data['name']} ({data['symbol']})",
            value=f"₹{data['price']:,.2f}",
            delta=f"{data['change']:,.2f} ({data['pct_change']}%)"
        )
    with col2:
        st.metric(label="Market Capitalization", value=data["market_cap"])
    with col3:
        st.metric(label="Trailing P/E Ratio", value=f"{data['pe']}x" if data["pe"] else "N/A")
    with col4:
        st.metric(label="52-Week Range", value=f"₹{data['low52']} - ₹{data['high52']}")

    st.divider()

    # Specialized Lenses Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "👔 StockLens Multi-Agent Council",
        "📑 ConfCall Intelligence (Hybrid CRAG)",
        "🏆 Nifty 50 Guidance Screener",
        "🛡️ Human-in-the-Loop Trade Desk",
        "📥 Transcript Ingestion Hub"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: StockLens Multi-Agent Council
    # -------------------------------------------------------------------------
    with tab1:
        st.markdown("### 👔 The StockLens Council (Research Team)")
        st.caption("Director coordinates Fundamental and ConfCall specialists to build a comprehensive equity brief.")

        if st.button("🚀 Convene Investment Council", type="primary"):
            progress_placeholder = st.empty()
            with st.spinner("Convening StockLens Council with sovereign Ollama agents..."):
                initial_state = {
                    "ticker": selected_ticker,
                    "messages": [],
                    "fundamental_data": None,
                    "transcript_insights": None,
                    "final_brief": None,
                    "trace_steps": []
                }
                result = council_app.invoke(initial_state)

            st.markdown("#### 📜 Council Execution Trace:")
            trace_html = "<div class='trace-box'>" + "<br>".join(result.get("trace_steps", [])) + "</div>"
            st.markdown(trace_html, unsafe_allow_html=True)

            st.markdown("#### 🎯 StockLens Strategic Verdict:")
            st.markdown(result.get("final_brief", "No brief generated."))

    # -------------------------------------------------------------------------
    # TAB 2: Hybrid CRAG Transcript Search
    # -------------------------------------------------------------------------
    with tab2:
        st.markdown("### 📑 Earnings Call Intelligence (Hybrid CRAG)")
        st.caption("Fuses BM25 Keyword Search with Dense Vector Embeddings (RRF) and automated Web Search fallback.")

        rag_col1, rag_col2 = st.columns([4, 1])
        with rag_col1:
            query = st.text_input(
                "Inquire about quarterly numbers, forward guidance, or strategic initiatives:",
                value=f"What did management highlight regarding margins, capital expenditure, and growth drivers for {selected_ticker}?"
            )
        with rag_col2:
            top_k_chunks = st.slider("Top Chunks:", min_value=2, max_value=8, value=5)

        if st.button("🔍 Search Transcripts with CRAG", type="primary"):
            with st.spinner("Executing Hybrid RRF retrieval and CRAG audit..."):
                crag_result = execute_crag_synthesis(question=query, ticker=selected_ticker, top_k=top_k_chunks)

            missing_in_db = crag_result.get("missing_in_db", False)
            is_web = crag_result.get("web_search_triggered", False)
            
            if missing_in_db:
                st.warning(f"⚠️ **No internal earnings call transcript indexed for {selected_ticker} in ChromaDB.** Corrective RAG (CRAG) safely prevented cross-company hallucination and routed to live financial news.")
                if st.button(f"🌐 1-Click Fetch & Index Official Transcript for {selected_ticker}", key="quick_fetch_tab2", type="primary"):
                    with st.spinner(f"Downloading official BSE filing and indexing {selected_ticker} into ChromaDB..."):
                        fetch_res = fetch_and_index_company_transcript(selected_ticker)
                        if fetch_res.get("status") == "SUCCESS":
                            st.success(f"🎉 Successfully indexed `{fetch_res['chunks_indexed']}` chunks from {fetch_res['file_name']} into ChromaDB!")
                            st.rerun()
                        else:
                            st.error(fetch_res.get("message", "Fetch failed"))
                st.markdown('<span class="status-badge badge-web">🌐 Sourced via Web Search Fallback (Missing from internal DB)</span>', unsafe_allow_html=True)
            elif is_web:
                st.markdown('<span class="status-badge badge-web">🌐 Sourced via Web Search Fallback (Transcripts lacked context)</span>', unsafe_allow_html=True)
            else:
                st.markdown(f'<span class="status-badge badge-transcripts">📂 Sourced via ChromaDB Verified Transcripts ({selected_ticker})</span>', unsafe_allow_html=True)

            st.markdown("#### 📊 Synthesis:")
            st.markdown(crag_result.get("answer", ""))

            with st.expander("🔍 View Retrieved Sources"):
                for i, src in enumerate(crag_result.get("sources", []), 1):
                    if src.get("type") == "transcript":
                        st.markdown(f"**Source #{i} (Page {src.get('page')} | {src.get('source')})**")
                        st.text(src.get("content", "")[:500] + "...")
                    else:
                        st.markdown(f"**Web Source #{i}: [{src.get('title')}]({src.get('url')})**")
                        st.text(src.get("content", ""))

    # -------------------------------------------------------------------------
    # TAB 3: Nifty 50 Guidance Screener
    # -------------------------------------------------------------------------
    with tab3:
        st.markdown("### 🏆 Nifty 50 Guidance Screener & Sector Leaderboard")
        st.caption("Map-Reduce RAG across 42 companies & 3,079 indexed transcript chunks combined with live valuation multiples.")

        screen_c1, screen_c2 = st.columns([3, 1])
        with screen_c1:
            screener_question = st.text_input(
                "Screening Inquiry (Revenue, Profit, Margins, Capex, Guidance):",
                value="Which company has strong future results in terms of revenue and profit growth?",
                key="screener_q_input"
            )
        with screen_c2:
            sector_options = ["All Sectors (Nifty 50 Diversified Leaders)"] + list(NIFTY_SECTORS.keys())
            chosen_sector = st.selectbox("Filter by Sector:", options=sector_options, index=0, key="screener_sector_select")

        st.caption("Quick Presets: 🚀 Future Revenue & Profit Leaders | 💻 IT Bellwethers (TCS vs INFY vs HCLTech) | 🏦 Banking NIMs & Credit Growth | 🚗 Auto Volume & EV Guidance")

        if st.button("🚀 Screen & Rank Growth Leaders", type="primary", key="btn_run_screener"):
            with st.spinner("Executing Map-Reduce screening across ChromaDB transcripts and live valuation multiples..."):
                screen_res = run_cross_company_screener(
                    question=screener_question,
                    selected_sector=chosen_sector
                )

            st.markdown(f"#### 🔍 StockLens Strategic Screening Verdict ({screen_res['sector']}):")
            st.markdown(screen_res.get("synthesis", ""))

            st.divider()
            st.markdown("#### 📊 Candidate Company Profiles & Transcript Excerpts:")
            
            # Display metrics cards in rows of 3
            digests = screen_res.get("digests", [])
            for i in range(0, len(digests), 3):
                row_cols = st.columns(min(3, len(digests) - i))
                for j, col in enumerate(row_cols):
                    comp = digests[i + j]
                    with col:
                        st.markdown(f"**{comp['name']} ({comp['ticker']})**")
                        st.caption(f"Price: ₹{comp['price']} | Mcap: {comp['market_cap']}")
                        st.caption(f"P/E: `{comp['pe']}x` | Forward P/E: `{comp['forward_pe']}x`")
                        if comp.get("extracted_analysis"):
                            with st.expander("🔍 Extracted Findings", expanded=True):
                                st.markdown(comp["extracted_analysis"])
                        with st.expander(f"📜 Raw Transcripts ({len(comp['sources'])} refs)"):
                            st.text(comp['guidance_context'])

    # -------------------------------------------------------------------------
    # TAB 4: Human-in-the-Loop Trade Desk
    # -------------------------------------------------------------------------
    with tab4:
        st.markdown("### 🛡️ Human-in-the-Loop Order Authorization Desk")
        st.caption("High-stakes order executions pause state execution via LangGraph `interrupt()`, awaiting portfolio manager authorization.")

        order_col1, order_col2, order_col3 = st.columns(3)
        with order_col1:
            action_choice = st.selectbox("Action:", ["BUY", "SELL"])
        with order_col2:
            shares_qty = st.number_input("Number of Shares:", min_value=1, value=50, step=5)
        with order_col3:
            estimated_total = round(shares_qty * data["price"], 2)
            st.metric("Estimated Trade Value", f"₹{estimated_total:,.2f}")

        config = {"configurable": {"thread_id": st.session_state["trade_session_id"]}}

        if st.button("⚡ Request Order Placement", type="secondary"):
            order_payload = {
                "order_id": f"ORD-{uuid.uuid4().hex[:6].upper()}",
                "ticker": selected_ticker,
                "action": action_choice,
                "quantity": shares_qty,
                "price": data["price"],
                "total_value": estimated_total,
                "status": "INITIATED",
                "decision_reason": None,
                "execution_message": None
            }
            # Start workflow until interrupt()
            trade_desk_app.invoke(order_payload, config=config)
            snap = trade_desk_app.get_state(config)
            if snap.next:
                # Interrupted
                interrupt_data = snap.tasks[0].interrupts[0].value if snap.tasks and snap.tasks[0].interrupts else order_payload
                st.session_state["pending_order"] = interrupt_data

        # If graph is currently interrupted and waiting for manager approval
        if st.session_state.get("pending_order"):
            po = st.session_state["pending_order"]
            st.warning(f"⏸️ **Graph Suspended (`interrupt`)**: Authorization requested for **{po['action']} {po['quantity']} shares of {po['ticker']}** at ₹{po['price']} (Total: ₹{po['total_value']:,.2f}).")
            
            auth_col1, auth_col2 = st.columns([1, 4])
            with auth_col1:
                if st.button("✅ APPROVE ORDER", type="primary"):
                    resumed = trade_desk_app.invoke(
                        Command(resume={"approved": True, "notes": "Authorized by Portfolio Manager via UI"}),
                        config=config
                    )
                    st.success(resumed.get("execution_message", "Order executed!"))
                    st.session_state["trade_history"].append({
                        "order_id": po.get("order_id"),
                        "ticker": po["ticker"],
                        "action": po["action"],
                        "qty": po["quantity"],
                        "total": po["total_value"],
                        "status": "APPROVED"
                    })
                    st.session_state["pending_order"] = None
                    st.rerun()

            with auth_col2:
                if st.button("❌ REJECT ORDER"):
                    resumed = trade_desk_app.invoke(
                        Command(resume={"approved": False, "notes": "Rejected by Portfolio Manager"}),
                        config=config
                    )
                    st.error(resumed.get("execution_message", "Order rejected."))
                    st.session_state["trade_history"].append({
                        "order_id": po.get("order_id"),
                        "ticker": po["ticker"],
                        "action": po["action"],
                        "qty": po["quantity"],
                        "total": po["total_value"],
                        "status": "REJECTED"
                    })
                    st.session_state["pending_order"] = None
                    st.rerun()

        if st.session_state["trade_history"]:
            st.markdown("#### 📜 Session Order Ledger:")
            st.table(st.session_state["trade_history"])

    # -------------------------------------------------------------------------
    # TAB 5: Transcript Ingestion Hub
    # -------------------------------------------------------------------------
    with tab5:
        st.markdown("### 📥 Transcript Ingestion Hub")
        st.caption("Acquire and index earnings call transcripts into StockLens's ChromaDB.")

        # Section 1: 1-Click Automated Web Downloader (BSE India)
        st.markdown("#### 🌐 1-Click Automated Web Fetcher (BSE India Regulatory Filings)")
        st.caption("Under SEBI LODR Regulation 30, transcripts are publicly filed with BSE. Discover and download them with one click.")

        fetch_c1, fetch_c2 = st.columns([3, 1])
        with fetch_c1:
            web_ticker = st.selectbox(
                "Select Company to Download Transcript for:",
                options=NIFTY_50_TICKERS,
                index=NIFTY_50_TICKERS.index(selected_ticker) if selected_ticker in NIFTY_50_TICKERS else 0,
                key="web_fetch_ticker_select"
            )
        with fetch_c2:
            st.write("")
            st.write("")
            fetch_btn = st.button("📥 1-Click Download & Index", type="primary", key="btn_web_download_tab4")

        if fetch_btn:
            with st.spinner(f"Connecting to regulatory portal, fetching latest BSE PDF for {web_ticker}, and indexing into ChromaDB..."):
                fetch_res = fetch_and_index_company_transcript(web_ticker)
                if fetch_res.get("status") == "SUCCESS":
                    st.success(f"🎉 **Success!** Downloaded `{fetch_res['file_name']}` ({fetch_res['total_pages']} pages) and indexed `{fetch_res['chunks_indexed']}` chunks into ChromaDB for **{fetch_res['ticker']}**!")
                    st.caption(f"Filing source: [{fetch_res['title']}]({fetch_res['pdf_url']})")
                    st.rerun()
                else:
                    st.error(fetch_res.get("message", "Web transcript acquisition failed."))

        with st.expander(f"🔍 Preview Discovered Exchange Filings for {web_ticker}"):
            if st.button("Search Available Filings", key="btn_preview_filings"):
                with st.spinner("Querying disclosure feeds..."):
                    discovered = discover_concall_transcripts(web_ticker)
                    if discovered and "error" not in discovered[0]:
                        for i, doc in enumerate(discovered, 1):
                            st.markdown(f"**{i}. [{doc['title']}]({doc['url']})**")
                    else:
                        st.info("No explicit transcript URLs found for this symbol.")

        st.divider()

        # Section 2: Manual Local PDF Upload
        st.markdown("#### 📤 Manual PDF Upload")
        st.caption("Upload local offline transcript files (e.g. internal broker notes or downloaded PDFs).")

        uploaded_pdf = st.file_uploader("Upload Earnings Call Transcript (PDF):", type=["pdf"])
        
        ingest_c1, ingest_c2, ingest_c3 = st.columns(3)
        with ingest_c1:
            ingest_ticker = st.selectbox("Stock Ticker:", options=NIFTY_50_TICKERS, index=NIFTY_50_TICKERS.index(selected_ticker) if selected_ticker in NIFTY_50_TICKERS else 0, key="manual_ingest_ticker")
        with ingest_c2:
            quarter = st.selectbox("Quarter:", ["Q1", "Q2", "Q3", "Q4"], index=1, key="manual_quarter")
        with ingest_c3:
            fy = st.selectbox("Fiscal Year:", ["FY24", "FY25", "FY26"], index=1, key="manual_fy")

        if st.button("📥 Ingest Local File into ChromaDB", type="secondary", disabled=(uploaded_pdf is None)):
            if uploaded_pdf:
                with st.spinner("Extracting text, chunking, and computing Nomik vector embeddings..."):
                    res = ingest_pdf_transcript(
                        file_path_or_bytes=uploaded_pdf,
                        file_name=uploaded_pdf.name,
                        ticker=ingest_ticker,
                        quarter=quarter,
                        fiscal_year=fy
                    )
                    st.success(f"🎉 Successfully indexed `{res['total_chunks_indexed']}` chunks from {res['file_name']} for {res['ticker']} into ChromaDB!")
                    st.rerun()
