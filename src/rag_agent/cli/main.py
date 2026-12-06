import click
import logfire
import pydantic_ai

from rag_agent.cli.chat import chat
from rag_agent.cli.ner import extract
from rag_agent.cli.sentiment import classify
from rag_agent.core.config import config


@click.group()
def main() -> None:
    """Extract entities, classify sentiment, or chat with your data."""
    pydantic_ai.BANNER_ENABLED = False
    logfire.configure(
        token=config.LOGFIRE_TOKEN or None,
        send_to_logfire=bool(config.LOGFIRE_TOKEN),
        service_name="rag-agent",
        console=False,
    )
    logfire.instrument_pydantic_ai()
    logfire.instrument_httpx()


main.add_command(extract)
main.add_command(classify)
main.add_command(chat)
