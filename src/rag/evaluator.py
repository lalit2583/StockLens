from typing import List, Optional, Tuple
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from src.config import OLLAMA_LLM_MODEL
from src.models.schemas import DocumentRelevanceGrade, WebSearchQuery
from src.rag.hybrid_retriever import search_transcripts
from src.tools.search import search_market_news, resolve_company_name

def get_ollama_llm(temperature: float = 0.1):
    """Factory for sovereign ChatOllama instance."""
    return ChatOllama(model=OLLAMA_LLM_MODEL, temperature=temperature)

def grade_documents(question: str, documents: List[Document], company_name: str) -> Tuple[List[Document], bool]:
    """
    Corrective RAG Grader: Evaluates retrieved chunks.
    Ensures that the excerpt strictly discusses the requested company.
    """
    if not documents:
        return [], True
        
    llm = get_ollama_llm()
    grader = llm.with_structured_output(DocumentRelevanceGrade)
    
    grade_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an equity research compliance auditor.
Grade whether the retrieved document excerpt is strictly relevant to the user question AND concerns the company '{company_name}'.
If the excerpt is about a DIFFERENT company or unrelated, grade 'no'."""),
        ("human", "Company: {company_name}\nUser Question: {question}\n\nRetrieved Excerpt:\n{document}\n\nIs this excerpt genuinely relevant?")
    ])
    
    grader_chain = grade_prompt | grader
    relevant_docs = []
    
    for doc in documents:
        try:
            res: DocumentRelevanceGrade = grader_chain.invoke({
                "company_name": company_name,
                "question": question,
                "document": doc.page_content[:1200]
            })
            if res.binary_score == "yes":
                relevant_docs.append(doc)
        except Exception:
            # Check metadata ticker
            if doc.metadata.get("ticker", "").upper() == company_name.upper():
                relevant_docs.append(doc)
            
    needs_web = len(relevant_docs) == 0
    return relevant_docs, needs_web

def execute_crag_synthesis(question: str, ticker: Optional[str] = None, top_k: int = 5) -> dict:
    """
    Corrective RAG (CRAG) with Anti-Hallucination Guardrails:
    1. Strictly searches transcripts indexed for the specified ticker.
    2. If no transcripts exist for this company in ChromaDB, avoids cross-company leakage
       and triggers company-specific live financial web news fallback.
    3. Synthesizes a factual response with clear source provenance.
    """
    company_name = resolve_company_name(ticker) if ticker else "the specified company"
    raw_docs = search_transcripts(query=question, ticker=ticker, top_k=top_k)
    
    # If no transcripts in DB for this company
    if not raw_docs:
        relevant_docs = []
        web_search_needed = True
        missing_in_db = True
    else:
        relevant_docs, web_search_needed = grade_documents(
            question=question, 
            documents=raw_docs, 
            company_name=company_name
        )
        missing_in_db = False
    
    used_sources = []
    source_type = "TRANSCRIPTS"
    
    if web_search_needed:
        source_type = "WEB_FALLBACK"
        news_items = search_market_news(query=question, ticker=ticker or "", max_results=4)
        context_parts = []
        for item in news_items:
            date_info = f" ({item['date'][:10]})" if item.get("date") else ""
            context_parts.append(f"• [{item['title']}]{date_info}: {item['snippet']} (Source: {item['url']})")
            used_sources.append({
                "type": "web",
                "title": item["title"],
                "content": item["snippet"],
                "url": item["url"],
                "date": item.get("date", "")
            })
        context = "\n\n".join(context_parts) if context_parts else "No live news items found."
        
        system_instruction = f"""You are StockLens's ConfCall Specialist.
Note: No internal conference call transcripts currently exist in ChromaDB for {company_name} ({ticker}).
The provided context consists of recent financial news and earnings reports.
Answer the question strictly using this provided context for {company_name}.
State clearly in your summary that this intelligence is sourced from recent public financial news feeds, and not internal transcripts."""
    else:
        context_parts = []
        for i, doc in enumerate(relevant_docs, 1):
            page_num = doc.metadata.get("page", 0) + 1
            source_file = doc.metadata.get("source", "Earnings Call")
            context_parts.append(f"[Chunk #{i} | Page {page_num} | {source_file}]:\n{doc.page_content}")
            used_sources.append({
                "type": "transcript",
                "page": page_num,
                "source": source_file,
                "content": doc.page_content
            })
        context = "\n\n---\n\n".join(context_parts)
        
        system_instruction = f"""You are StockLens's ConfCall Specialist.
Answer the user's question strictly using the provided verified earnings call transcript excerpts for {company_name}.
Provide crisp bullet points highlighting key numbers, management quotes, and forward guidance."""

    synthesis_prompt = ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nConcise Analysis for {company}:")
    ])
    
    llm = get_ollama_llm(temperature=0.1)
    chain = synthesis_prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question, "company": company_name})
    
    return {
        "question": question,
        "answer": answer,
        "source_type": source_type,
        "sources": used_sources,
        "web_search_triggered": web_search_needed,
        "missing_in_db": missing_in_db,
        "company_name": company_name
    }
