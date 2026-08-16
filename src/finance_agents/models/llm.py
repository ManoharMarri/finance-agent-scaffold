"""LLM factory for consistent model initialization."""

from langchain_openai import ChatOpenAI

from finance_agents.config.settings import get_settings

settings = get_settings()


def create_llm(
    model: str | None = None,
    temperature: float = 0.1,
    **kwargs: object,
) -> ChatOpenAI:
    """Create a configured LLM instance."""
    return ChatOpenAI(
        model=model or settings.openai_model,
        temperature=temperature,
        api_key=settings.openai_api_key.get_secret_value(),
        **kwargs,
    )
