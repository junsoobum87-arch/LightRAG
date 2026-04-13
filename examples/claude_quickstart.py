"""Claude + OpenAI-embedding quickstart for LightRAG (library mode).

This example wires Anthropic's Claude models in as the LLM and OpenAI's
``text-embedding-3-large`` as the embedder. The LightRAG API server does
not accept an ``anthropic`` LLM_BINDING, so Claude must be used via the
Python library as shown here.

Required environment variables (see ``.env`` at repo root):
    ANTHROPIC_API_KEY   - Anthropic API key
    OPENAI_API_KEY      - OpenAI API key (used for embeddings)
    CLAUDE_MODEL        - Optional, defaults to ``claude-sonnet-4-5``

Run with:
    uv run python examples/claude_quickstart.py
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from dotenv import load_dotenv

from lightrag import LightRAG, QueryParam
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.llm.anthropic import anthropic_complete_if_cache
from lightrag.llm.openai import openai_embed
from lightrag.utils import EmbeddingFunc

WORKING_DIR = "./rag_storage"
SAMPLE_TEXT = (
    "LightRAG is a graph-augmented retrieval system. It extracts entities and "
    "relations from documents to build a knowledge graph, then combines graph "
    "traversal with vector search to answer questions with grounded context."
)


async def claude_llm_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> str:
    """Adapter that LightRAG can call as ``llm_model_func``."""
    model = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")
    # Anthropic API requires max_tokens; drop any caller-provided value to avoid
    # passing it twice, then set a sensible default.
    kwargs.pop("max_tokens", None)
    return await anthropic_complete_if_cache(
        model,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_tokens=4096,
        **kwargs,
    )


def build_embedding_func() -> EmbeddingFunc:
    """Wrap ``openai_embed`` with the dimensions of text-embedding-3-large."""

    async def _embed(texts: list[str]):
        return await openai_embed.func(
            texts,
            model="text-embedding-3-large",
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    return EmbeddingFunc(
        embedding_dim=3072,
        max_token_size=8192,
        func=_embed,
    )


async def main() -> None:
    load_dotenv()

    missing = [
        name
        for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")
        if not os.getenv(name) or os.getenv(name, "").startswith("<<")
    ]
    if missing:
        print(f"Error: missing required env vars: {', '.join(missing)}")
        print("Set them in your .env file at the repo root and retry.")
        return

    os.makedirs(WORKING_DIR, exist_ok=True)

    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=claude_llm_func,
        llm_model_name=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5"),
        embedding_func=build_embedding_func(),
    )

    await rag.initialize_storages()
    await initialize_pipeline_status()

    try:
        await rag.ainsert(SAMPLE_TEXT)

        answer = await rag.aquery(
            "What does LightRAG combine to answer questions?",
            param=QueryParam(mode="mix"),
        )
        print("\n=== Claude + LightRAG answer ===")
        print(answer)
    finally:
        await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
