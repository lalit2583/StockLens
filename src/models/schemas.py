from pydantic import BaseModel, Field
from typing import Literal, List, Optional

class StockValuationMetrics(BaseModel):
    """Normalized valuation metrics for a stock."""
    ticker: str
    company_name: str
    current_price: float
    change: float
    pct_change: float
    market_cap: str
    market_cap_raw: float
    trailing_pe: Optional[float] = None
    forward_pe: Optional[float] = None
    high52: Optional[float] = None
    low52: Optional[float] = None
    summary: str = ""

class DocumentRelevanceGrade(BaseModel):
    """Binary score for relevance check on retrieved transcript documents."""
    binary_score: Literal["yes", "no"] = Field(
        description="Whether the document is relevant to the question: 'yes' or 'no'"
    )
    reason: str = Field(description="Explanation of why the document is or is not relevant")

class WebSearchQuery(BaseModel):
    """Clean search keywords extracted without conversational preamble."""
    search_keywords: str = Field(
        description="Concise 3 to 6 search keywords only, e.g. 'Reliance Jio 5G subscriber additions 2024'"
    )

class SupervisorDecision(BaseModel):
    """Director decision on next specialist worker to assign."""
    next_step: Literal["fundamental_analyst", "confcall_analyst", "synthesize"] = Field(
        description="The next analyst node to run or 'synthesize' if sufficient information is gathered."
    )
    reasoning: str = Field(description="Brief justification for the delegation decision.")

class TradeOrder(BaseModel):
    """Human-in-the-loop trade order specification."""
    ticker: str
    action: Literal["BUY", "SELL"]
    quantity: int
    estimated_price: float
    total_estimated_value: float
    status: Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"] = "PENDING_APPROVAL"
    order_id: Optional[str] = None
