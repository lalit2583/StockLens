import re
from typing import List, Optional
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from src.config import CHROMA_DIR, COLLECTION_NAME, OLLAMA_EMBED_MODEL

# Financial vocabulary expander: Bridges retail phrasing to corporate jargon
FINANCIAL_TERM_EXPANSIONS = {
    "employee": "headcount \"head count\" workforce associates hiring hired campus recruits attrition onboarded",
    "headcount": "head count workforce associates hiring hired campus recruits attrition",
    "head count": "headcount workforce associates hiring hired campus recruits attrition",
    "hiring": "headcount \"head count\" campus onboarding associates recruits hired",
    "attrition": "turnover voluntary attrition LTM retention",
    "addition": "headcount \"head count\" hiring onboarded campus workforce",
    "additions": "headcount \"head count\" hiring onboarded campus workforce",
    "capex": "capital expenditure investments outlay capacity expansion",
    "capital expenditure": "capex investments outlay capacity expansion",
    "debt": "borrowings leverage net debt solvency interest coverage",
    "margin": "operating margin EBITDA margin EBIT margin basis points",
    "profit": "PAT net profit operating profit bottomline earnings",
    "revenue": "topline constant currency YoY QoQ sales turnover",
    "arpu": "average revenue per user subscriber net adds tariff hike",
    "subscriber": "subscriber base active users net additions churn"
}

def expand_financial_query(query: str) -> str:
    """Enriches a natural language question with official financial terminology."""
    q_lower = query.lower()
    terms_to_append = []
    for trigger, expansion in FINANCIAL_TERM_EXPANSIONS.items():
        if trigger in q_lower:
            terms_to_append.append(expansion)
    if terms_to_append:
        return f"{query} {' '.join(terms_to_append)}"
    return query

_CACHED_RAW_DOCS = None

def get_chroma_db():
    """Returns persistent ChromaDB instance for StockLens."""
    embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

def get_all_raw_documents():
    """In-memory cache for fast BM25 construction without repeated disk reads."""
    global _CACHED_RAW_DOCS
    if _CACHED_RAW_DOCS is None:
        vector_db = get_chroma_db()
        _CACHED_RAW_DOCS = vector_db.get()
    return _CACHED_RAW_DOCS

def clear_document_cache():
    """Call after re-indexing or batch ingestion."""
    global _CACHED_RAW_DOCS
    _CACHED_RAW_DOCS = None

def build_hybrid_retriever(ticker: Optional[str] = None, top_k: int = 5) -> Optional[EnsembleRetriever]:
    """
    Constructs an Ensemble Retriever strictly for the specified ticker.
    Returns None if no documents exist for this ticker to avoid cross-company leakage.
    """
    vector_db = get_chroma_db()
    raw = get_all_raw_documents()
    
    if not raw or "documents" not in raw or not raw["documents"]:
        return None

    normalized_ticker = ticker.upper().replace(".NS", "").replace(".BO", "").strip() if ticker else None
    
    ticker_docs = []
    for text, meta in zip(raw["documents"], raw["metadatas"]):
        metadata = meta or {}
        doc_ticker = metadata.get("ticker", "").upper().strip()
        
        if normalized_ticker:
            if doc_ticker == normalized_ticker:
                ticker_docs.append(Document(page_content=text, metadata=metadata))
        else:
            ticker_docs.append(Document(page_content=text, metadata=metadata))

    if not ticker_docs:
        return None

    k_val = min(top_k, len(ticker_docs))
    search_kwargs = {"k": k_val}
    if normalized_ticker:
        search_kwargs["filter"] = {"ticker": normalized_ticker}

    try:
        vector_retriever = vector_db.as_retriever(search_kwargs=search_kwargs)
    except Exception:
        vector_retriever = vector_db.as_retriever(search_kwargs={"k": k_val})

    bm25_retriever = BM25Retriever.from_documents(
        ticker_docs,
        preprocess_func=lambda text: re.findall(r'\b[a-z0-9_]+\b', text.lower())
    )
    bm25_retriever.k = k_val

    return EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )

def search_transcripts(query: str, ticker: Optional[str] = None, top_k: int = 5) -> List[Document]:
    """
    Queries indexed conference calls using strict company-specific Hybrid RRF retrieval
    combined with automated financial vocabulary expansion.
    """
    enriched_query = expand_financial_query(query)
    ensemble = build_hybrid_retriever(ticker=ticker, top_k=top_k)
    if not ensemble:
        return []
    
    normalized_ticker = ticker.upper().replace(".NS", "").replace(".BO", "").strip() if ticker else None
    try:
        results = ensemble.invoke(enriched_query)
        valid = [
            d for d in results 
            if not normalized_ticker or d.metadata.get("ticker", "").upper().strip() == normalized_ticker
        ]
        return valid[:top_k]
    except Exception:
        return []
