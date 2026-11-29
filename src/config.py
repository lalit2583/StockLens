import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base Project Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = str(DATA_DIR / "chroma_db")
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
COLLECTION_NAME = "nifty500_transcripts"

# Local Sovereign LLM & Embeddings (Ollama)
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:3b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# Source seed directory if available
SEEDED_CHROMA_DIR = os.getenv("SEEDED_CHROMA_DIR", str(DATA_DIR / "chroma_seed"))

# Nifty 50 Watchlist (Constituents on NSE)
NIFTY_50_TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "BHARTIARTL.NS",
    "ICICIBANK.NS",
    "INFY.NS",
    "ITC.NS",
    "SBIN.NS",
    "LT.NS",
    "HINDUNILVR.NS",
    "TATAMOTORS.NS",
    "BAJFINANCE.NS",
    "MARUTI.NS",
    "M&M.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
    "SUNPHARMA.NS",
    "TITAN.NS",
    "NTPC.NS",
    "POWERGRID.NS",
    "ULTRACEMCO.NS",
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "COALINDIA.NS",
    "TATASTEEL.NS",
    "JSWSTEEL.NS",
    "ASIANPAINT.NS",
    "HCLTECH.NS",
    "GRASIM.NS",
    "ONGC.NS",
    "WIPRO.NS",
    "NESTLEIND.NS",
    "BAJAJFINSV.NS",
    "TECHM.NS",
    "HINDALCO.NS",
    "DRREDDY.NS",
    "CIPLA.NS",
    "APOLLOHOSP.NS",
    "HEROMOTOCO.NS",
    "EICHERMOT.NS",
    "DIVISLAB.NS",
    "BPCL.NS",
    "BRITANNIA.NS",
    "SHRIRAMFIN.NS",
    "BEL.NS",
    "TRENT.NS",
    "INDUSINDBK.NS",
    "TATACONSUM.NS",
    "BAJAJ-AUTO.NS",
    "SBILIFE.NS"
]

DEFAULT_WATCHLIST = NIFTY_50_TICKERS[:10]
