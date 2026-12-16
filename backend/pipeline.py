"""Multi-stage AI research pipeline coordinating search, extraction, synthesis, and critique."""

from __future__ import annotations

import logging
from typing import Any, Dict

from .agents import (
    build_reader_agent,
    build_search_agent,
    critic_chain,
    detect_language,
    invoke_with_resilience,
    writer_chain,
)

logger = logging.getLogger(__name__)


def _extract_message_content(agent_result: Any) -> str:
    """Safely extract text content from a LangChain agent result payload."""
    if isinstance(agent_result, dict):
        messages = agent_result.get("messages") or []
        if messages:
            last = messages[-1]
            content = getattr(last, "content", None)
            if content is None and isinstance(last, dict):
                content = last.get("content")
            if content is not None:
                return str(content)
    return str(agent_result or "")


def run_research_pipeline(topic: str) -> Dict[str, Any]:
    """Execute the full search -> scrape -> write -> critique research pipeline."""
    state: Dict[str, Any] = {}
    language = detect_language(topic).lower()

    # 1. Search stage (rate-limited + cached + retried)
    search_agent = build_search_agent()
    search_result = invoke_with_resilience(
        lambda: search_agent.invoke(
            {
                "messages": [
                    ("user", f"Find recent, reliable, and detailed information about: {topic}")
                ]
            }
        )
    )
    state["search_results"] = _extract_message_content(search_result)

    # 2. Reader stage (CAPTCHA-aware; falls back cleanly if target pages are blocked)
    reader_agent = build_reader_agent()
    try:
        reader_result = invoke_with_resilience(
            lambda: reader_agent.invoke(
                {
                    "messages": [
                        (
                            "user",
                            f"Based on the following search results about: {topic}, "
                            f"pick the most relevant URLs and scrape them for deeper content. "
                            f"Skip any URL that reports blocked or CAPTCHA status.\n\n"
                            f"Search Results:\n{state['search_results'][:1200]}",
                        )
                    ]
                }
            )
        )
        state["scraped_content"] = _extract_message_content(reader_result)
    except Exception as exc:
        logger.warning("Reader stage failed; proceeding with search results only: %s", exc)
        state["scraped_content"] = ""

    # 3. Writer stage
    research_combined = (
        f"SEARCH RESULTS:\n{state['search_results']}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
    )
    state["report"] = writer_chain.invoke(
        {
            "topic": topic,
            "research": research_combined,
            "language": language,
        }
    )

    # 4. Critic stage
    state["feedback"] = critic_chain.invoke(
        {
            "report": state["report"],
            "language": language,
        }
    )

    return state


if __name__ == "__main__":  # pragma: no cover
    user_topic = input("\nEnter a Research Topic: ")
    output = run_research_pipeline(user_topic)
    print(output.get("report", ""))
    print(output.get("feedback", ""))
