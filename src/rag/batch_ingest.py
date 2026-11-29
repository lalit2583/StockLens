import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional, List, Dict, Set, Tuple
from bs4 import BeautifulSoup
from src.config import NIFTY_50_TICKERS, TRANSCRIPTS_DIR
from src.rag.hybrid_retriever import get_chroma_db
from src.rag.ingest import ingest_pdf_transcript
from src.rag.web_fetcher import clean_ticker_symbol

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

TICKER_SLUG_MAP = {
    "TATAMOTORS": "TMCV",
    "BAJAJ-AUTO": "BAJAJ_AUTO",
    "M&M": "M&M"
}

def get_already_indexed_tickers() -> set:
    """Returns the set of tickers already indexed in ChromaDB."""
    try:
        db = get_chroma_db()
        data = db._collection.get()
        if data and "metadatas" in data and data["metadatas"]:
            return set(m.get("ticker", "").upper().strip() for m in data["metadatas"] if m and m.get("ticker"))
    except Exception as e:
        print(f"Error checking existing collection: {e}")
    return set()

def discover_bse_transcript_url(ticker: str, max_retries: int = 3) -> tuple[Optional[str], Optional[str]]:
    """
    Discovers the latest BSE transcript PDF URL for a ticker with polite retry.
    Returns (pdf_url, title).
    """
    scrip = clean_ticker_symbol(ticker)
    slug = TICKER_SLUG_MAP.get(scrip, scrip)
    url = f"https://www.screener.in/company/{slug}/"
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    }

    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=12) as response:
                html = response.read().decode("utf-8")
                soup = BeautifulSoup(html, "html.parser")
                
                for a_tag in soup.find_all("a", href=True):
                    href = a_tag["href"]
                    text = a_tag.get_text(strip=True)
                    is_concall = any(k in text.lower() for k in ["transcript", "concall", "earnings call"])
                    is_bse_pdf = "bseindia.com" in href.lower() and ".pdf" in href.lower()
                    
                    if (is_concall or "transcript" in href.lower()) and is_bse_pdf:
                        return href, text or f"{scrip} Transcript"
            return None, None
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait_sec = (attempt + 1) * 8
                print(f"[{scrip}] Throttled (429), pausing {wait_sec}s before retry...")
                time.sleep(wait_sec)
            elif e.code == 404:
                return None, None
            else:
                return None, None
        except Exception:
            time.sleep(2)
            
    return None, None

def run_batch_ingest(max_companies: Optional[int] = None, delay_between_requests: float = 3.0):
    """
    Batch ingests earnings call transcripts for Nifty 50 constituents.
    Skips any ticker already present in ChromaDB.
    """
    print("=" * 70)
    print("🏛️ ChanakyaAI: One-Time Nifty 50 Batch Transcript Ingestion Pipeline")
    print("=" * 70)

    already_indexed = get_already_indexed_tickers()
    print(f"📊 Currently Indexed Companies ({len(already_indexed)}): {already_indexed}")

    candidates = [t for t in NIFTY_50_TICKERS if clean_ticker_symbol(t) not in already_indexed]
    if max_companies:
        candidates = candidates[:max_companies]

    print(f"🎯 Total Remaining Companies to Ingest: {len(candidates)}")
    print("-" * 70)

    success_list = []
    skipped_list = []
    failed_list = []

    for i, ticker in enumerate(candidates, 1):
        scrip = clean_ticker_symbol(ticker)
        print(f"\n[{i}/{len(candidates)}] Processing {ticker} ({scrip})...")

        # 1. Discover transcript
        pdf_url, title = discover_bse_transcript_url(scrip)
        if not pdf_url:
            print(f"  ⚠️ No official BSE transcript PDF found on disclosure feed for {scrip}.")
            skipped_list.append(scrip)
            time.sleep(delay_between_requests)
            continue

        print(f"  🔗 Discovered: {title} -> {pdf_url[:65]}...")

        # 2. Download PDF
        file_name = f"{scrip}_Q2_FY25_transcript.pdf"
        dest_path = Path(TRANSCRIPTS_DIR) / file_name
        try:
            req = urllib.request.Request(pdf_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                content = resp.read()
                with open(dest_path, "wb") as f:
                    f.write(content)
            print(f"  📥 Downloaded: {file_name} ({len(content) / 1024:.1f} KB)")
        except Exception as e:
            print(f"  ❌ Download failed: {e}")
            failed_list.append((scrip, str(e)))
            time.sleep(delay_between_requests)
            continue

        # 3. Chunk and Index into ChromaDB
        try:
            print(f"  🧠 Computing Nomik vector embeddings and indexing into ChromaDB...")
            res = ingest_pdf_transcript(
                file_path_or_bytes=dest_path,
                file_name=file_name,
                ticker=scrip,
                quarter="Q2",
                fiscal_year="FY25"
            )
            print(f"  ✅ Indexed {res['total_chunks_indexed']} chunks across {res['total_pages']} pages!")
            success_list.append((scrip, res['total_chunks_indexed'], res['total_pages']))
        except Exception as e:
            print(f"  ❌ Indexing failed: {e}")
            failed_list.append((scrip, str(e)))

        time.sleep(delay_between_requests)

    # Final Summary
    db = get_chroma_db()
    total_db_chunks = db._collection.count()
    final_indexed = get_already_indexed_tickers()

    print("\n" + "=" * 70)
    print("🎉 BATCH INGESTION COMPLETE")
    print("=" * 70)
    print(f"• Successfully Ingested: {len(success_list)} companies")
    print(f"• Skipped / No Transcript Filed: {len(skipped_list)} companies")
    print(f"• Failed: {len(failed_list)} companies")
    print(f"• Total Companies in ChromaDB: {len(final_indexed)}")
    print(f"• Total Chunks in ChromaDB: {total_db_chunks}")
    print("=" * 70)

if __name__ == "__main__":
    run_batch_ingest()
