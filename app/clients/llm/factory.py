from app.clients.llm.base import LLMClient
from app.clients.llm.groq_client import GroqLLMClient
from app.config import Settings


def create_llm_client(settings: Settings) -> LLMClient:
    """Build the configured Groq client; provider selection stays centralized."""
    if settings.groq_api_key is None:
        raise RuntimeError("GROQ_API_KEY is not set")
    return GroqLLMClient(
        settings.groq_api_key.get_secret_value(),
        settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_transport_retries,
    )
