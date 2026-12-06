from pathlib import Path

import click
import logfire
from rich.console import Console
from rich.markdown import Markdown

from rag_agent.core.config import config
from rag_agent.services.chat import answer_question
from rag_agent.services.rag import RAGService, load_chunks


@click.command("chat")
@click.option(
    "--path",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
    help="CSV with a text column. Defaults to ./data/chunks.csv.",
)
@click.option("--raw", is_flag=True, help="Chat directly with the model, without loading or retrieving context.")
def chat(path: Path | None, raw: bool) -> None:
    """Chat with optional context from a CSV file."""
    if raw and path is not None:
        raise click.UsageError("Use either --path or --raw, not both.")
    console = Console()
    rag = None
    try:
        if not config.OPENROUTER_API_KEY:
            raise ValueError("OPENROUTER_API_KEY is not configured")
        if not config.CHAT_MODEL:
            raise ValueError("CHAT_MODEL is not configured")
        if raw:
            console.print("Chatting without context. Type /exit to leave.")
        else:
            if config.RAG_TOP_K < 1:
                raise ValueError("RAG_TOP_K must be positive")
            rag = RAGService()
            with console.status("Loading and embedding text..."):
                chunks = load_chunks(path if path is not None else config.data_path / "chunks.csv")
                with logfire.span("Index chunks", chunk_count=len(chunks)):
                    rag.index(chunks)
            console.print(f"Indexed {len(chunks)} chunks. Type /exit to leave.")
        history = []
        while True:
            question = click.prompt("You").strip()
            if question.lower() == "/exit":
                break
            if not question:
                continue
            with console.status("Answering..."), logfire.span("Chat turn", question=question):
                relevant_chunks = None
                if rag is not None:
                    with logfire.span("Retrieve context", top_k=config.RAG_TOP_K) as span:
                        relevant_chunks = rag.search(question)
                        span.set_attribute("rows", [chunk.row_number for chunk in relevant_chunks])
                result = answer_question(question, chunks=relevant_chunks, history=history)
                history = result.history
            console.print(Markdown(result.answer))
    except (click.Abort, KeyboardInterrupt, EOFError):
        console.print("\nGoodbye!")
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        if rag is not None:
            rag.close()
