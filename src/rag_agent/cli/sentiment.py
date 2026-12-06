from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from rag_agent.services.sentiment import classify_sentiment
from rag_agent.utils.files import load_text, save_json


@click.command("classify")
@click.argument("text", required=False)
@click.option(
    "--path",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
    help="Read input text from a UTF-8 file instead of TEXT.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    help="Also save the result to a .json file (overwrites an existing file).",
)
def classify(text: str | None, path: Path | None, output: Path | None) -> None:
    """Classify the overall sentiment of TEXT or --path."""
    if (text is None) == (path is None):
        raise click.UsageError("Provide either TEXT or --path, but not both.")
    if output is not None and output.suffix.lower() != ".json":
        raise click.BadParameter("Output path must end in .json.", param_hint="--output")
    try:
        if path is not None:
            text = load_text(path)
        assert text is not None
        result = classify_sentiment(text)
        if output is not None:
            save_json(output, result.model_dump(mode="json"))
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    table = Table(title="Sentiment")
    table.add_column("Sentiment")
    table.add_column("Reason")
    table.add_row(result.sentiment, result.reason)
    Console().print(table)
