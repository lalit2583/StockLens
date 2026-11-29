import re
import urllib.request
from pathlib import Path
from typing import List, Dict, Optional
from bs4 import BeautifulSoup
from src.config import TRANSCRIPTS_DIR
from src.rag.ingest import ingest_pdf_transcript

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

def clean_ticker_symbol(ticker: str) -> str:
    """Normalizes NSE ticker symbol for regulatory and financial portals."""
    cleaned = ticker.strip().upper().replace(".NS", "").replace(".BO", "")
    return cleaned

def discover_concall_transcripts(ticker: str) -> List[Dict[str, str]]:
    """
    Scrapes company document disclosures from Screener.in to find official BSE earnings call transcripts.
    Returns a list of dicts: [{'title': '...', 'url': '...', 'ticker': '...'}]
    """
    scrip = clean_ticker_symbol(ticker)
    url = f"https://www.screener.in/company/{scrip}/"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    
    discovered = []
    try:
        with urllib.request.urlopen(req, timeout=12) as response:
            html = response.read().decode("utf-8")
            soup = BeautifulSoup(html, "html.parser")
            
            # Find all links pointing to BSE PDF transcripts or concall notes
            for a_tag in soup.find_all("a", href=True):
                href = a_tag["href"]
                text = a_tag.get_text(strip=True)
                
                is_concall = any(k in text.lower() for k in ["transcript", "concall", "earnings call"])
                is_bse_pdf = "bseindia.com" in href.lower() and ".pdf" in href.lower()
                
                if (is_concall or "transcript" in href.lower()) and is_bse_pdf:
                    # Avoid duplicate URLs
                    if not any(d["url"] == href for d in discovered):
                        discovered.append({
                            "title": text or f"{scrip} Concall Transcript",
                            "url": href,
                            "ticker": scrip
                        })
    except Exception as e:
        # Fallback or report error
        return [{"error": str(e), "ticker": scrip, "title": "Discovery Error", "url": ""}]
        
    return discovered

def fetch_and_index_company_transcript(
    ticker: str,
    pdf_url: Optional[str] = None,
    quarter: str = "Q2",
    fiscal_year: str = "FY25"
) -> Dict:
    """
    1-Click Automated Ingestion:
    1. Finds the latest BSE transcript PDF URL (or uses provided pdf_url).
    2. Downloads the official PDF directly to data/transcripts/.
    3. Chunks the text and indexes it into ChromaDB vector store.
    """
    scrip = clean_ticker_symbol(ticker)
    
    target_url = pdf_url
    title = f"{scrip} Concall Transcript"
    
    if not target_url:
        discovered = discover_concall_transcripts(scrip)
        if not discovered or "error" in discovered[0] or not discovered[0].get("url"):
            err_msg = discovered[0].get("error", "No transcripts found") if discovered else "No transcripts found"
            return {
                "status": "FAILED",
                "ticker": scrip,
                "message": f"Could not locate official transcript for {scrip}: {err_msg}"
            }
        target_url = discovered[0]["url"]
        title = discovered[0]["title"]
        
    # Download PDF
    file_name = f"{scrip}_{quarter}_{fiscal_year}_transcript.pdf"
    dest_path = Path(TRANSCRIPTS_DIR) / file_name
    
    req = urllib.request.Request(target_url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = resp.read()
            with open(dest_path, "wb") as f:
                f.write(content)
    except Exception as e:
        return {
            "status": "FAILED",
            "ticker": scrip,
            "url": target_url,
            "message": f"Failed to download PDF from {target_url}: {e}"
        }

    # Index into ChromaDB
    try:
        index_result = ingest_pdf_transcript(
            file_path_or_bytes=dest_path,
            file_name=file_name,
            ticker=scrip,
            quarter=quarter,
            fiscal_year=fiscal_year
        )
        return {
            "status": "SUCCESS",
            "ticker": scrip,
            "file_name": file_name,
            "pdf_url": target_url,
            "total_pages": index_result["total_pages"],
            "chunks_indexed": index_result["total_chunks_indexed"],
            "title": title
        }
    except Exception as e:
        return {
            "status": "FAILED",
            "ticker": scrip,
            "file_name": file_name,
            "message": f"Downloaded PDF but indexing failed: {e}"
        }
