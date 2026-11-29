import yfinance as yf
from langchain_core.tools import tool

def format_inr_crore(amount: float) -> str:
    """Format numerical currency in Indian Lakh Crores (₹)."""
    if amount >= 1e12:
        return f"₹{amount / 1e12:.2f} Lakh Cr"
    elif amount >= 1e7:
        return f"₹{amount / 1e7:.2f} Cr"
    return f"₹{amount:,.2f}"

def fetch_stock_data(ticker: str) -> dict:
    """Fetches key valuation and market data from Yahoo Finance."""
    symbol = ticker.strip().upper()
    # Normalize Indian ticker if needed
    if not symbol.endswith(".NS") and not symbol.endswith(".BO") and "." not in symbol:
        symbol = f"{symbol}.NS"
        
    try:
        stock = yf.Ticker(symbol)
        info = stock.info
        fast = stock.fast_info
        
        price = float(fast.last_price or info.get("currentPrice", 0.0))
        prev_close = float(fast.previous_close or price)
        change = price - prev_close
        pct_change = (change / prev_close) * 100 if prev_close else 0.0
        
        mcap = float(info.get("marketCap", 0) or 0)
        formatted_mcap = format_inr_crore(mcap) if (".NS" in symbol or ".BO" in symbol) else f"${mcap / 1e9:.2f}B"
        
        pe = round(float(info.get("trailingPE", 0) or 0), 2)
        forward_pe = round(float(info.get("forwardPE", 0) or 0), 2)
        high52 = round(float(info.get("fiftyTwoWeekHigh", 0) or 0), 2)
        low52 = round(float(info.get("fiftyTwoWeekLow", 0) or 0), 2)
        
        return {
            "name": info.get("shortName", symbol),
            "symbol": symbol,
            "price": round(price, 2),
            "change": round(change, 2),
            "pct_change": round(pct_change, 2),
            "pe": pe,
            "forward_pe": forward_pe,
            "market_cap": formatted_mcap,
            "market_cap_raw": mcap,
            "summary": info.get("longBusinessSummary", "No summary available."),
            "high52": high52,
            "low52": low52,
            "currency": info.get("currency", "INR")
        }
    except Exception as e:
        return {"error": str(e), "symbol": symbol}

@tool
def get_valuation_metrics(ticker: str) -> dict:
    """Fetch valuation metrics (Market Cap, P/E ratio, 52-week high/low, current price) for a stock."""
    return fetch_stock_data(ticker)

@tool
def request_stock_trade(ticker: str, action: str, quantity: int) -> dict:
    """
    Request to place a stock trade (BUY or SELL).
    Suspends execution for human confirmation.
    """
    data = fetch_stock_data(ticker)
    if "error" in data:
        return {"error": data["error"]}
        
    price = data["price"]
    total_val = round(price * quantity, 2)
    return {
        "status": "APPROVAL_REQUIRED",
        "ticker": data["symbol"],
        "action": action.upper(),
        "quantity": quantity,
        "estimated_price": price,
        "total_estimated_value": total_val
    }
