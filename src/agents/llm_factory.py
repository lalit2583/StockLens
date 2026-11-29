from langchain_ollama import ChatOllama
from src.config import OLLAMA_LLM_MODEL

def get_agent_llm(temperature: float = 0.1):
    """Returns the primary Ollama sovereign LLM instance."""
    return ChatOllama(
        model=OLLAMA_LLM_MODEL,
        temperature=temperature
    )
