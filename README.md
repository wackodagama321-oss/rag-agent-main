# rag-agent

A CLI for entity extraction, sentiment analysis, and chatting with your data. It uses
OpenRouter for model calls and embeddings, with Qdrant running in memory for retrieval.

Requires Python 3.13+ and uv. Install dependencies and create your configuration:

```bash
uv sync
cp .env.example .env
```

Fill in `.env` with `OPENROUTER_API_KEY` and full OpenRouter model IDs for
`CHAT_MODEL`, `STRUCTURED_MODEL`, and `EMBEDDING_MODEL`. Optionally set `LOGFIRE_TOKEN`
to trace model calls and retrieval.

Extract people, organizations, and locations as JSON, or classify sentiment with a
short explanation:

```bash
uv run rag-agent extract 'Ada works at Acme in London.'
uv run rag-agent classify 'What a wonderful day!'
```

Both commands also accept a UTF-8 file through `--path`. Add `--output` to save
the result as JSON while displaying it in the terminal:

```bash
uv run rag-agent extract --path text.md --output entities.json
uv run rag-agent classify --path text.md --output sentiment.json
```

Chat with the included data or provide your own CSV. The file needs a `text` column,
with one self-contained chunk per row. Chat embeds the chunks at startup and retrieves
relevant ones for each question. The index stays in memory and is rebuilt each session.

```bash
uv run rag-agent chat
uv run rag-agent chat --path my-chunks.csv
uv run rag-agent chat --raw
```

The default file is `data/chunks.csv`. Use `--raw` for ordinary chat without retrieval.
Both modes keep conversation history during the session. Type `/exit` to leave.
