"""
Single-agent research workflow for the AI Research Assistant.

The agent searches the web with DuckDuckGo and writes a structured report.
Gemini API credentials and model IDs are read from Streamlit secrets.
"""

import os
from typing import Any

from crewai import Agent, Crew, LLM, Process, Task, tool
from ddgs import DDGS


def _get_secret(name: str, default: str = "") -> str:
    """Read a secret from Streamlit Cloud, then environment variables."""
    try:
        import streamlit as st

        value = st.secrets.get(name, default)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, default)


@tool("DuckDuckGo web search")
def duckduckgo_search(query: str) -> str:
    """Search the public web and return result titles, URLs and snippets.

    Args:
        query: A focused web search query.
    """
    try:
        results = DDGS().text(query, max_results=6)
        if not results:
            return "No search results were returned. Try a more specific query."

        formatted = []
        for index, result in enumerate(results, start=1):
            title = result.get("title", "Untitled")
            url = result.get("href") or result.get("url") or ""
            body = result.get("body", "")
            formatted.append(f"{index}. {title}\nURL: {url}\nSummary: {body}")
        return "\n\n".join(formatted)
    except Exception as exc:
        return f"Search tool error: {type(exc).__name__}: {exc}"


def _make_crew(
    topic: str,
    depth: str,
    source_count: int,
    model_name: str,
    api_key: str,
) -> Crew:
    """Create one CrewAI agent and one research task for a specific Gemini model."""
    llm = LLM(
        model=f"gemini/{model_name}",
        api_key=api_key,
        temperature=0.2,
    )

    researcher = Agent(
        role="Web Research Analyst",
        goal=(
            f"Research '{topic}' using credible and relevant web sources, "
            "compare findings, identify uncertainty, and produce a useful report."
        ),
        backstory=(
            "You are a careful research analyst. You search before writing, prefer "
            "primary sources and reputable institutions, distinguish evidence from "
            "interpretation, and never invent facts, quotations, statistics, or URLs."
        ),
        llm=llm,
        tools=[duckduckgo_search],
        verbose=True,
        allow_delegation=False,
        max_iter=8,
    )

    depth_guidance = {
        "Quick": "Keep the report concise and prioritize the most important findings.",
        "Standard": "Provide balanced coverage, explanations, and practical implications.",
        "In-depth": (
            "Provide comprehensive coverage, compare perspectives, discuss limitations, "
            "and identify research gaps and future directions."
        ),
    }.get(depth, "Provide balanced coverage and explanations.")

    task = Task(
        description=(
            f"Research topic: {topic}\n"
            f"Research depth: {depth}\n"
            f"Target number of distinct sources: approximately {source_count}.\n\n"
            "Instructions:\n"
            "1. Break the topic into useful research questions.\n"
            "2. Use DuckDuckGo search several times with focused queries.\n"
            "3. Prefer authoritative sources: government, universities, standards "
            "organizations, peer-reviewed publications and established institutions.\n"
            "4. Treat search snippets as preliminary evidence. Do not claim to have "
            "opened or verified a page if you only saw its search snippet.\n"
            "5. Cross-check important claims across sources where possible.\n"
            "6. Flag conflicting, dated, or insufficient evidence.\n"
            "7. Never fabricate citations, authors, dates, statistics, or URLs.\n\n"
            f"Depth guidance: {depth_guidance}\n\n"
            "Write the report in Markdown using these sections:\n"
            "# Research Report: [topic]\n"
            "## Executive Summary\n"
            "## Introduction and Scope\n"
            "## Key Findings\n"
            "## Detailed Analysis\n"
            "## Challenges, Limitations and Knowledge Gaps\n"
            "## Conclusion\n"
            "## References\n"
            "For each reference, include the exact title and URL returned by search. "
            "If author or date is unavailable, do not guess. Separate evidence-based "
            "findings from your own analysis."
        ),
        expected_output=(
            "A well-structured Markdown research report with an executive summary, "
            "evidence-based findings, limitations, conclusion, and source titles and URLs."
        ),
        agent=researcher,
    )

    return Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )


def get_model_list() -> list[str]:
    """Read comma-separated Gemini model IDs from secrets.

    Example secret:
    GEMINI_MODELS = "your-primary-model-id,backup-model-id"
    """
    raw_models = _get_secret("GEMINI_MODELS", "")
    models = [item.strip() for item in raw_models.split(",") if item.strip()]
    if not models:
        single_model = _get_secret("GEMINI_MODEL", "")
        if single_model:
            models = [single_model.strip()]
    return models


def run_research(topic: str, depth: str = "Standard", source_count: int = 8) -> str:
    """Try configured Gemini models in order; move to the next if one fails."""
    api_key = _get_secret("GEMINI_API_KEY") or _get_secret("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Gemini API key is missing. Add GEMINI_API_KEY in Streamlit Cloud Secrets."
        )

    models = get_model_list()
    if not models:
        raise ValueError(
            "No Gemini model IDs configured. Add GEMINI_MODELS to Streamlit Secrets."
        )

    errors = []
    for model_name in models:
        try:
            crew = _make_crew(topic, depth, source_count, model_name, api_key)
            result: Any = crew.kickoff()
            return str(result)
        except Exception as exc:
            errors.append(f"{model_name}: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        "All configured Gemini models failed. Check model IDs, API access and quotas.\n\n"
        + "\n".join(errors)
    )
