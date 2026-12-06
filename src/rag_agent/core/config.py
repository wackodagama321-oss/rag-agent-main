from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _get_project_root() -> Path:
    for directory in Path(__file__).resolve().parents:
        if (directory / "pyproject.toml").is_file() or (directory / "uv.lock").is_file():
            return directory
    return Path.cwd()


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
    )
    # OpenRouter API key used by extraction, sentiment, chat, and embeddings.
    OPENROUTER_API_KEY: str = ""

    # Optional Logfire project write token. Leave blank to disable telemetry export.
    LOGFIRE_TOKEN: str = ""

    # Full OpenRouter model IDs (provider/model-name).
    CHAT_MODEL: str = ""
    STRUCTURED_MODEL: str = "gemma-4-31b-it"

    # RAG Settings
    EMBEDDING_MODEL: str = "openai/text-embedding-3-small"
    RAG_TOP_K: int = 5

    # Chat reads chunks.csv from DATA_DIR unless --path is provided.
    # Relative directories are resolved from the project root.
    PROJECT_ROOT: Path = _get_project_root()
    DATA_DIR: str = "data"
    PROMPTS_DIR: str = "prompts"

    @property
    def prompts_path(self) -> Path:
        """Get absolute path to prompts directory."""
        path = Path(self.PROMPTS_DIR)
        return path if path.is_absolute() else self.PROJECT_ROOT / path

    @property
    def data_path(self) -> Path:
        """Get absolute path to data directory."""
        path = Path(self.DATA_DIR)
        return path if path.is_absolute() else self.PROJECT_ROOT / path


config = Config()
