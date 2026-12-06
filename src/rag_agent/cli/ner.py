from pathlib import Path

import click

from rag_agent.services.ner import extract_entities
from rag_agent.utils.files import load_text, save_json


@click.command("extract")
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
def extract(text: str | None, path: Path | None, output: Path | None) -> None:
    """Extract people, organizations, and locations from TEXT or --path."""
    if (text is None) == (path is None):
        raise click.UsageError("Provide either TEXT or --path, but not both.")
    if output is not None and output.suffix.lower() != ".json":
        raise click.BadParameter("Output path must end in .json.", param_hint="--output")
    try:
        if path is not None:
            text = load_text(path)
        assert text is not None
        entities = extract_entities(text)
        if output is not None:
            save_json(output, entities.model_dump(mode="json"))
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(entities.model_dump_json(indent=4))
