"""Where the review graph's memory is kept: a SQLite file, one LangGraph thread per PR."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from reviewer.config import settings


@asynccontextmanager
async def open_memory(path: Path | None = None) -> AsyncIterator[AsyncSqliteSaver]:
    """The checkpointer, on `path` (default: settings.review_memory_path), creating its folder."""
    target = path or settings.review_memory_path
    target.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(target)) as saver:
        yield saver
