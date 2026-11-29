import uuid
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from src.tools.market import fetch_stock_data

class TradeDeskState(TypedDict):
    order_id: str
    ticker: str
    action: str
    quantity: int
    price: float
    total_value: float
    status: str
    decision_reason: Optional[str]
    execution_message: Optional[str]

def prepare_order_node(state: TradeDeskState) -> dict:
    ticker = state["ticker"]
    data = fetch_stock_data(ticker)
    price = data.get("price", state.get("price", 0.0))
    total_val = round(price * state["quantity"], 2)
    
    return {
        "price": price,
        "total_value": total_val,
        "status": "AWAITING_PORTFOLIO_MANAGER"
    }

def human_approval_gate_node(state: TradeDeskState) -> dict:
    """
    Suspends LangGraph state execution using interrupt().
    Freezes state until portfolio manager authorizes or denies.
    """
    order_summary = {
        "order_id": state.get("order_id", str(uuid.uuid4())[:8]),
        "ticker": state["ticker"],
        "action": state["action"],
        "quantity": state["quantity"],
        "price": state["price"],
        "total_value": state["total_value"],
        "prompt": f"Authorize {state['action']} of {state['quantity']} shares of {state['ticker']} for ₹{state['total_value']:,.2f}?"
    }
    
    # LangGraph interrupt freezes execution until Command(resume=...)
    human_decision = interrupt(order_summary)
    
    approved = False
    notes = "Action confirmed by portfolio manager"
    if isinstance(human_decision, dict):
        approved = human_decision.get("approved", False)
        notes = human_decision.get("notes", notes)
    elif isinstance(human_decision, bool):
        approved = human_decision

    if approved:
        return {
            "status": "APPROVED",
            "decision_reason": notes,
            "execution_message": f"✅ Trade Executed: Successfully placed {state['action']} order for {state['quantity']} shares of {state['ticker']} at ₹{state['price']} (Total: ₹{state['total_value']:,.2f})."
        }
    else:
        return {
            "status": "REJECTED",
            "decision_reason": notes,
            "execution_message": f"🛑 Trade Cancelled: Order {state['action']} {state['quantity']} {state['ticker']} was rejected by manager."
        }

# MemorySaver checkpointer keeps states persistent across streamlit turns
trade_checkpointer = MemorySaver()

def build_trade_desk_graph():
    builder = StateGraph(TradeDeskState)
    builder.add_node("prepare_order", prepare_order_node)
    builder.add_node("human_gate", human_approval_gate_node)
    
    builder.add_edge(START, "prepare_order")
    builder.add_edge("prepare_order", "human_gate")
    builder.add_edge("human_gate", END)
    
    return builder.compile(checkpointer=trade_checkpointer)

trade_desk_app = build_trade_desk_graph()
