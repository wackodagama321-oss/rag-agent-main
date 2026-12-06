from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from rag_agent.core.config import config
from rag_agent.core.prompts import get_prompt
from rag_agent.schemas.chunk import Chunk


class ChatOutput(BaseModel):
    answer: str
    history: list[ModelMessage]


def answer_question(
    question: str,
    *,
    chunks: list[Chunk] | None = None,
    history: list[ModelMessage] | None = None,
) -> ChatOutput:
    model = OpenRouterModel(config.CHAT_MODEL, provider=OpenRouterProvider(api_key=config.OPENROUTER_API_KEY))
    agent = Agent(model, system_prompt=get_prompt("chat").compile())
    user_message = question
    if chunks:
        context = "\n\n".join(chunk.text for chunk in chunks)
        user_message = f"## Context\n\n{context}\n\n## Question\n\n{question}"
    result = agent.run_sync(user_message, message_history=history)
    return ChatOutput(answer=result.output, history=result.all_messages())
