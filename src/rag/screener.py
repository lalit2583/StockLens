from typing import Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from src.config import OLLAMA_LLM_MODEL
from src.tools.market import fetch_stock_data
from src.rag.hybrid_retriever import search_transcripts

NIFTY_SECTORS = {
    "IT & Technology": ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM"],
    "Banking & Financial Services": ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "BAJFINANCE"],
    "Automobile": ["TATAMOTORS", "M&M", "HEROMOTOCO", "EICHERMOT"],
    "Telecom & Consumer": ["BHARTIARTL", "HINDUNILVR", "TITAN", "BRITANNIA"],
    "Energy, Power & Metals": ["RELIANCE", "NTPC", "POWERGRID", "ONGC", "TATASTEEL", "JSWSTEEL"],
    "Pharma & Healthcare": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB"]
}

ALL_NIFTY_LEADERS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", 
    "BHARTIARTL", "BAJFINANCE", "M&M", "SUNPHARMA", "NTPC"
]

def extract_single_company_metrics(ticker: str, name: str, user_query: str, context_text: str) -> str:
    """
    MAP STEP: Extracts exact figures and management commentary for ONE company
    strictly answering the user's specific screening question.
    """
    if not context_text or "No direct quarterly transcript" in context_text:
        return f"No conference call transcript indexed for {ticker}."

    map_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an institutional financial research analyst at StockLens.
Analyze the conference call transcript excerpt for this specific company and extract exact facts and figures answering the user's inquiry.

CRITICAL EXTRACTION RULES:
1. Exact Metrics & Numbers: Extract any reported numbers, net changes, counts, or targets.
   - For workforce/employee questions: Note total headcount, net additions (or cuts), campus/fresher onboarding, attrition rate (LTM), and hiring plans.
   - Note: "net increase in headcount", "net additions", and "campus onboarding" all represent employee additions.
   - For financial questions: Note revenue growth, margins, capex, deal TCV, etc.
2. Management Outlook: Note management's tone and forward guidance.
3. State 'Not explicitly quantified' only if the transcript does not provide a number for this topic.
Be concise, accurate, and strictly factual based only on the provided excerpt."""),
        ("human", """Company: {name} ({ticker})
Screening Question: {question}

Transcript Excerpts:
{context}

Extracted Analysis:""")
    ])

    llm = ChatOllama(model=OLLAMA_LLM_MODEL, temperature=0.0, num_ctx=4096)
    chain = map_prompt | llm | StrOutputParser()
    try:
        return chain.invoke({
            "name": name,
            "ticker": ticker,
            "question": user_query,
            "context": context_text
        })
    except Exception as e:
        return f"Extraction unavailable: {str(e)}"

def get_company_guidance_digest(ticker: str, user_query: str, top_k: int = 4) -> dict:
    """
    Extracts relevant management commentary and numbers from ChromaDB
    strictly aligned with the user's specific screening question.
    """
    scrip = ticker.upper().replace(".NS", "").replace(".BO", "").strip()
    
    # Use the user's actual question so hybrid search and financial query expansion kick in
    chunks = search_transcripts(query=user_query, ticker=scrip, top_k=top_k)
    
    context_text = ""
    sources = []
    if chunks:
        context_text = "\n\n".join([f"[Page {c.metadata.get('page', 0)+1}]: {c.page_content.strip()}" for c in chunks])
        sources = [f"Page {c.metadata.get('page', 0)+1}" for c in chunks]
    else:
        context_text = f"No direct quarterly transcript indexed in ChromaDB for {scrip}."

    market = fetch_stock_data(scrip)
    name = market.get("name", scrip)
    
    # Run Map extraction per company
    extracted = extract_single_company_metrics(scrip, name, user_query, context_text)
    
    return {
        "ticker": scrip,
        "name": name,
        "price": market.get("price", "N/A"),
        "pe": market.get("pe", "N/A"),
        "forward_pe": market.get("forward_pe", "N/A"),
        "market_cap": market.get("market_cap", "N/A"),
        "guidance_context": context_text,
        "extracted_analysis": extracted,
        "sources": sources
    }

def run_cross_company_screener(
    question: str,
    selected_sector: Optional[str] = "All Sectors (Nifty 50 Diversified Leaders)"
) -> dict:
    """
    Executes dynamic Map-Reduce screening across candidate companies:
    1. Map: Searches ChromaDB and extracts focused metrics per company.
    2. Reduce: Uses StockLens strategist prompt to rank candidates with exact numbers and quotes.
    """
    if selected_sector and selected_sector in NIFTY_SECTORS:
        target_tickers = NIFTY_SECTORS[selected_sector]
        sector_label = selected_sector
    else:
        target_tickers = ALL_NIFTY_LEADERS
        sector_label = "Nifty 50 Diversified Leaders"

    # Step 1 (MAP): Collect intelligence and run per-company metric extraction
    company_digests = []
    for scrip in target_tickers:
        digest = get_company_guidance_digest(ticker=scrip, user_query=question, top_k=4)
        company_digests.append(digest)

    # Step 2: Format intelligence payload for StockLens Synthesizer
    formatted_profiles = []
    for comp in company_digests:
        profile = f"""
==================================================
COMPANY: {comp['name']} ({comp['ticker']})
Valuation: Price=₹{comp['price']} | Trailing P/E={comp['pe']}x | Forward P/E={comp['forward_pe']}x | Mcap={comp['market_cap']}
Extracted Findings for User Inquiry:
{comp['extracted_analysis']}
==================================================
"""
        formatted_profiles.append(profile)

    combined_context = "\n".join(formatted_profiles)

    # Step 3 (REDUCE): Run comparative synthesis strictly addressing the question
    screener_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are the Sovereign Chief Investment Strategist of StockLens.
Conduct an institutional comparative screening analysis across the candidate companies based STRICTLY on the user's specific inquiry and the verified findings extracted from each company's transcript.

CRITICAL INSTRUCTIONS:
1. Address the user's inquiry directly. Extract and compare EXACT NUMBERS (e.g. employee additions, net headcount increase, campus hiring targets, attrition, margin bps, revenue growth).
2. Rank the top companies based on the specific metrics requested. Do NOT give vague qualitative statements when specific numbers are present in the text.
3. Provide a crisp Conviction Score (1-10) for each company.
4. Structure your response as:
   - 🏆 **StockLens Conviction Leaderboard** (Ranked with exact numbers and scores)
   - 📊 **Detailed Metrics Comparison Table** (Comparing all candidate companies side-by-side)
   - 🎯 **Executive Takeaway & Strategic Verdict**"""),
        ("human", """User Inquiry: {question}
Screening Universe: {sector}

Candidate Company Dossiers & Extracted Findings:
{candidates}

StockLens Comparative Screening Report:""")
    ])

    llm = ChatOllama(model=OLLAMA_LLM_MODEL, temperature=0.1, num_ctx=4096)
    chain = screener_prompt | llm | StrOutputParser()
    synthesis = chain.invoke({
        "question": question,
        "sector": sector_label,
        "candidates": combined_context
    })

    return {
        "question": question,
        "sector": sector_label,
        "companies_analyzed": [c["ticker"] for c in company_digests],
        "digests": company_digests,
        "synthesis": synthesis
    }
