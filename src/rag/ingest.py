import os
from pathlib import Path
from typing import Optional, List
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import TRANSCRIPTS_DIR
from src.rag.hybrid_retriever import get_chroma_db

def ingest_pdf_transcript(
    file_path_or_bytes,
    file_name: str,
    ticker: str,
    quarter: Optional[str] = "Q2",
    fiscal_year: Optional[str] = "FY25"
) -> dict:
    """
    Ingests an earnings call transcript PDF into ChanakyaAI's ChromaDB.
    Chunks text preserving page metadata and ticker tags.
    """
    normalized_ticker = ticker.strip().upper().replace(".NS", "").replace(".BO", "")
    
    # Save a copy to data/transcripts if path doesn't exist
    dest_path = Path(TRANSCRIPTS_DIR) / file_name
    if isinstance(file_path_or_bytes, (str, Path)):
        reader = PdfReader(str(file_path_or_bytes))
    else:
        # Bytes / Streamlit UploadedFile
        with open(dest_path, "wb") as f:
            f.write(file_path_or_bytes.getbuffer() if hasattr(file_path_or_bytes, "getbuffer") else file_path_or_bytes)
        reader = PdfReader(str(dest_path))

    docs: List[Document] = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={
                    "source": file_name,
                    "page": page_num,
                    "ticker": normalized_ticker,
                    "quarter": quarter or "",
                    "fiscal_year": fiscal_year or ""
                }
            ))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    
    db = get_chroma_db()
    db.add_documents(chunks)
    
    return {
        "status": "SUCCESS",
        "ticker": normalized_ticker,
        "file_name": file_name,
        "total_pages": len(reader.pages),
        "total_chunks_indexed": len(chunks)
    }
