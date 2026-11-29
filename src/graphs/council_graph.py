from typing import Annotated, TypedDict, Optional, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from src.agents.llm_factory import get_agent_llm
from src.models.schemas import SupervisorDecision
from src.tools.market import fetch_stock_data
from src.rag.evaluator import execute_crag_synthesis

class CouncilState(TypedDict):
    ticker: str
    messages: Annotated[List[BaseMessage], add_messages]
    fundamental_data: Optional[dict]
    transcript_insights: Optional[str]
    final_brief: Optional[str]
    trace_steps: List[str]

# -----------------------------------------------------------------------------
# Node 1: Director Router
# -----------------------------------------------------------------------------
def director_node(state: CouncilState) -> dict:
    trace = list(state.get("trace_steps", []))
    fund = state.get("fundamental_data")
    conf = state.get("transcript_insights")
    
    if not fund:
        trace.append("🔍 StockLens Director: Assigning Fundamental Analyst to gather valuation multiples.")
        return {"trace_steps": trace}
    elif not conf:
        trace.append("🔍 StockLens Director: Assigning ConfCall Specialist to inspect earnings transcripts & guidance.")
        return {"trace_steps": trace}
    else:
        trace.append("🔍 StockLens Director: All intelligence gathered. Synthesizing final Strategic Investment Verdict.")
        return {"trace_steps": trace}

def route_director(state: CouncilState) -> str:
    if not state.get("fundamental_data"):
        return "fundamental_analyst"
    elif not state.get("transcript_insights"):
        return "confcall_analyst"
    return "synthesizer"

# -----------------------------------------------------------------------------
# Node 2: Fundamental Analyst
# -----------------------------------------------------------------------------
def fundamental_analyst_node(state: CouncilState) -> dict:
    ticker = state["ticker"]
    data = fetch_stock_data(ticker)
    trace = list(state.get("trace_steps", []))
    trace.append(f"💼 Fundamental Analyst: Retrieved P/E={data.get('pe')}, Mcap={data.get('market_cap')}, 52W Range={data.get('low52')}-{data.get('high52')}.")
    
    msg = AIMessage(
        content=f"Fundamental Analysis for {ticker}: Market Cap is {data.get('market_cap')}, Trailing P/E is {data.get('pe')}x, Forward P/E is {data.get('forward_pe')}x, 52-week range is ₹{data.get('low52')} - ₹{data.get('high52')}."
    )
    return {
        "fundamental_data": data,
        "messages": [msg],
        "trace_steps": trace
    }

# -----------------------------------------------------------------------------
# Node 3: ConfCall Specialist (CRAG)
# -----------------------------------------------------------------------------
def confcall_analyst_node(state: CouncilState) -> dict:
    ticker = state["ticker"]
    trace = list(state.get("trace_steps", []))
    trace.append(f"📑 ConfCall Specialist: Executing Hybrid CRAG search for earnings highlights.")
    
    query = f"What are the key management comments on revenue growth, margins, capital expenditure, and business outlook for {ticker}?"
    result = execute_crag_synthesis(question=query, ticker=ticker)
    
    source_tag = "🌐 Web Search Fallback" if result.get("web_search_triggered") else "📂 ChromaDB Transcripts"
    trace.append(f"📑 ConfCall Specialist: Verified context via {source_tag}.")
    
    msg = AIMessage(
        content=f"ConfCall Commentary ({source_tag}):\n{result.get('answer')}"
    )
    return {
        "transcript_insights": result.get("answer"),
        "messages": [msg],
        "trace_steps": trace
    }

# -----------------------------------------------------------------------------
# Node 4: StockLens Verdict Synthesizer
# -----------------------------------------------------------------------------
def synthesizer_node(state: CouncilState) -> dict:
    ticker = state["ticker"]
    fund = state.get("fundamental_data", {})
    conf = state.get("transcript_insights", "No commentary available.")
    trace = list(state.get("trace_steps", []))
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are the Chief Investment Strategist of StockLens.
Synthesize the provided Fundamental Valuation data and Conference Call commentary into an institutional equity research brief.

Structure your synthesis exactly as:
1. 🎯 StockLens Strategic Verdict (Conviction summary in 2 sentences)
2. 🐂 Bull Case (2-3 concise bullets)
3. 🐻 Bear Case & Key Risks (2-3 concise bullets)
4. ⚖️ Valuation & Margin of Safety Assessment"""),
        ("human", """Stock Symbol: {ticker}
Fundamental Metrics:
- Current Price: ₹{price}
- Market Cap: {mcap}
- Trailing P/E: {pe}x
- 52-Week Range: ₹{low52} - ₹{high52}

Earnings Call & Market Intelligence:
{conf}

Draft StockLens's Comprehensive Strategic Verdict:""")
    ])
    
    llm = get_agent_llm(temperature=0.2)
    chain = prompt | llm | StrOutputParser()
    verdict = chain.invoke({
        "ticker": ticker,
        "price": fund.get("price", "N/A"),
        "mcap": fund.get("market_cap", "N/A"),
        "pe": fund.get("pe", "N/A"),
        "low52": fund.get("low52", "N/A"),
        "high52": fund.get("high52", "N/A"),
        "conf": conf
    })
    
    trace.append("🎯 StockLens Council: Final Strategic Verdict formulated.")
    return {
        "final_brief": verdict,
        "trace_steps": trace
    }

# -----------------------------------------------------------------------------
# Build LangGraph Workflow
# -----------------------------------------------------------------------------
def build_council_graph():
    builder = StateGraph(CouncilState)
    builder.add_node("director", director_node)
    builder.add_node("fundamental_analyst", fundamental_analyst_node)
    builder.add_node("confcall_analyst", confcall_analyst_node)
    builder.add_node("synthesizer", synthesizer_node)
    
    builder.add_edge(START, "director")
    builder.add_conditional_edges("director", route_director, {
        "fundamental_analyst": "fundamental_analyst",
        "confcall_analyst": "confcall_analyst",
        "synthesizer": "synthesizer"
    })
    builder.add_edge("fundamental_analyst", "director")
    builder.add_edge("confcall_analyst", "director")
    builder.add_edge("synthesizer", END)
    
    return builder.compile()

council_app = build_council_graph()
