from pydantic_ai import Agent
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from rag_agent.core.config import config
from rag_agent.core.prompts import get_prompt
from rag_agent.schemas.ner import Entities


def extract_entities(text: str) -> Entities:
    if not config.OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is not configured")
    model = OpenRouterModel(
        config.STRUCTURED_MODEL,
        provider=OpenRouterProvider(api_key=config.OPENROUTER_API_KEY),
    )
    agent = Agent(model, output_type=Entities, instructions=get_prompt("ner").compile())
    return agent.run_sync(text).output
