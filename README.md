# 🔍 StockLens (StockLens AI)
### *Sovereign Multi-Agent Equity Research & Earnings Intelligence Platform*

> *"Bring absolute clarity to every stock with multi-lens fundamental analysis, verified conference call intelligence, and automated screening."*

---

## 🌟 Overview
**StockLens** is an institutional-grade, multi-agent stock market intelligence platform tailored for Indian equities (**NSE Nifty 50**). It runs **100% sovereign and offline** using local Ollama (`llama3.2:3b` and `nomic-embed-text`).

Operating through specialized analytical lenses, StockLens coordinates:
- **Director Council:** High-level supervisor orchestrator routing research inquiries to specialized agents.
- **Fundamental Lens:** Fetches live valuation multiples, P/E ratios, and market cap in ₹ Lakh Crores via Yahoo Finance.
- **ConfCall Intelligence (Hybrid CRAG):** Searches quarterly earnings call transcripts in ChromaDB using **BM25 + Dense Vectors (RRF)** with automated DuckDuckGo web search fallback.
- **Nifty 50 Guidance Screener:** Map-Reduce comparative screening across 42 companies and 3,079 chunks to rank future revenue and profit leaders.
- **Human-in-the-Loop Trade Desk:** Suspends state machines via LangGraph `interrupt()` requiring portfolio manager authorization before executing simulated trade orders.
- **Transcript Ingestion Hub:** 1-click automated discovery and downloader fetching official BSE regulatory filings into ChromaDB.

---

## 🏗️ Architecture

```
                               ┌─────────────────────────┐
                               │   Streamlit Web UI      │
                               │  (StockLens Dashboard)  │
                               └────────────┬────────────┘
                                            │
                                            ▼
                               ┌─────────────────────────┐
                               │   StockLens Director    │
                               │  (LangGraph Supervisor) │
                               └────────────┬────────────┘
                                            │
               ┌────────────────────────────┼────────────────────────────┐
               ▼                            ▼                            ▼
    ┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
    │ Fundamental Analyst  │    │ ConfCall Specialist  │    │  Trade Execution     │
    │  (Live Market Data)  │    │  (Hybrid CRAG RAG)   │    │  (Human-in-the-Loop) │
    └──────────────────────┘    └──────────────────────┘    └──────────────────────┘
```

---

## 📁 Project Structure

```
StockLens/
├── app.py                     # Streamlit multi-tab production dashboard
├── data/
│   ├── chroma_db/             # Persistent ChromaDB vector storage (3,079 chunks across 42 companies)
│   └── transcripts/           # Ingested PDF transcript documents
├── src/
│   ├── config.py              # Nifty 50 tickers, Ollama models, paths
│   ├── models/
│   │   └── schemas.py         # Pydantic schemas (Valuation, CRAG, HITL, Supervisor)
│   ├── tools/
│   │   ├── market.py          # Live Yahoo Finance data with ₹ Lakh Cr formatting
│   │   └── search.py          # DuckDuckGo market news and corporate action search
│   ├── rag/
│   │   ├── hybrid_retriever.py# BM25 + Chroma Dense Vector Ensemble (RRF)
│   │   ├── evaluator.py       # Corrective RAG (CRAG) grader & web fallback
│   │   ├── screener.py        # Map-Reduce Nifty 50 comparative guidance screener
│   │   ├── web_fetcher.py     # 1-click BSE India transcript discovery & downloader
│   │   └── ingest.py          # PDF loader, splitter & Chroma indexer
│   ├── agents/
│   │   └── llm_factory.py     # Sovereign Ollama model factory
│   └── graphs/
│       ├── council_graph.py   # LangGraph Director multi-agent supervisor team
│       └── hitl_desk.py       # Stateful Human-in-the-Loop trade desk
```

---

## 🚀 Quickstart

```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/StockLens.git
cd StockLens

# 2. Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull required sovereign Ollama models
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 5. Run the Streamlit Web Application
streamlit run app.py
```

Access the UI at: **http://localhost:8501**
