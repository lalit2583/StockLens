import warnings
from duckduckgo_search import DDGS
from langchain_core.tools import tool

# Suppress rename warning
warnings.filterwarnings("ignore", category=RuntimeWarning, module="duckduckgo_search")

COMPANY_NAME_MAP = {
    "RELIANCE": "Reliance Industries",
    "TCS": "Tata Consultancy Services",
    "INFY": "Infosys",
    "HDFCBANK": "HDFC Bank",
    "BHARTIARTL": "Bharti Airtel",
    "ICICIBANK": "ICICI Bank",
    "TATAMOTORS": "Tata Motors",
    "ITC": "ITC Limited",
    "SBIN": "State Bank of India",
    "LT": "Larsen & Toubro",
    "MARUTI": "Maruti Suzuki",
    "BAJFINANCE": "Bajaj Finance"
}

def resolve_company_name(ticker_or_query: str) -> str:
    cleaned = ticker_or_query.upper().replace(".NS", "").replace(".BO", "").strip()
    return COMPANY_NAME_MAP.get(cleaned, cleaned)

def search_market_news(query: str, ticker: str = "", max_results: int = 4) -> list[dict]:
    """
    Execute targeted financial news search using DuckDuckGo News.
    Ensures company-specific market context.
    """
    results = []
    company = resolve_company_name(ticker) if ticker else ""
    
    # Formulate a crisp financial search term
    if company:
        search_query = f"{company} quarterly earnings results margins capex"
    else:
        search_query = query

    try:
        with DDGS() as ddgs:
            # First try dedicated news engine
            news_items = list(ddgs.news(search_query, max_results=max_results))
            if news_items:
                for item in news_items:
                    results.append({
                        "title": item.get("title", ""),
                        "snippet": item.get("body", ""),
                        "url": item.get("url", item.get("href", "")),
                        "date": item.get("date", "")
                    })
            else:
                # Fallback to web text if no news articles returned
                text_items = list(ddgs.text(search_query, max_results=max_results))
                for item in text_items:
                    results.append({
                        "title": item.get("title", ""),
                        "snippet": item.get("body", ""),
                        "url": item.get("href", ""),
                        "date": ""
                    })
    except Exception as e:
        results.append({
            "title": f"Search fallback for {company or query}",
            "snippet": f"Web search could not retrieve live feeds: {e}",
            "url": ""
        })
        
    return results

@tool
def web_search_tool(query: str, ticker: str = "") -> str:
    """Search the web for current market news, earnings updates, or corporate announcements."""
    articles = search_market_news(query, ticker=ticker, max_results=3)
    formatted = []
    for art in articles:
        date_str = f" ({art['date'][:10]})" if art.get("date") else ""
        formatted.append(f"• {art['title']}{date_str}: {art['snippet']} (Source: {art['url']})")
    return "\n".join(formatted) if formatted else "No articles found."
