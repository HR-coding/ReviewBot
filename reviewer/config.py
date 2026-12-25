from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The project root: this file is <root>/reviewer/config.py, so two levels up.
# Anchoring .env here (instead of a bare ".env", which pydantic-settings resolves
# against the CURRENT directory) means the same .env is found no matter where
# the process is started from: the repo root, scripts/, an IDE, a test runner.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    github_token: SecretStr = Field(min_length=1)
    # An empty secret would make HMAC signatures forgeable by anyone (the key
    # is ""), so refuse to start rather than run unprotected.
    webhook_secret: SecretStr = Field(min_length=16)
    gemini_api_key: SecretStr = SecretStr("")
    # The API model ID (from `client.models.list()`), not the display name.
    # Must be usable on your key's free tier; override with GEMINI_MODEL in .env.
    gemini_model: str = "gemini-3.5-flash"
    # USD per million tokens, used to report what a review costs. Defaults: the
    # standard paid price of gemini-3.5-flash-lite (output includes thinking).
    # On the free tier nothing is billed: this is the paid-tier equivalent.
    gemini_input_price_per_mtok: float = 0.30
    gemini_output_price_per_mtok: float = 2.50
    # The repo-docs index. Bound to localhost: Qdrant has no auth by default.
    qdrant_url: str = "http://127.0.0.1:6333"
    # The long-lived MCP server. It holds the GitHub token and can post comments,
    # so every request must carry this secret, even on localhost: any local
    # process can reach 127.0.0.1. Both the server and the webhook read it.
    mcp_server_token: SecretStr = Field(min_length=32)
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8100
    # The review graph's memory: per PR, the last reviewed commit and open findings.
    review_memory_path: Path = PROJECT_ROOT / "data" / "review_memory.sqlite"

    @property
    def mcp_url(self) -> str:
        return f"http://{self.mcp_host}:{self.mcp_port}/mcp"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# pydantic-settings fills the required fields from env vars / .env at runtime,
# but Pylance only sees a class with required fields called with no arguments.
settings = Settings()  # pyright: ignore[reportCallIssue]
