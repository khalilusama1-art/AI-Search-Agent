
"""
AI Research Assistant
Single-agent research system using CrewAI, Gemini and DuckDuckGo.
"""

import os

import streamlit as st
from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool
from ddgs import DDGS


# --------------------------------------------------
# 1. READ STREAMLIT SECRETS
# --------------------------------------------------

def get_secret(name, default=""):
    try:
        value = st.secrets.get(name, default)
        if value:
            return str(value)
    except Exception:
        pass

    return os.getenv(name, default)


# --------------------------------------------------
# 2. DUCKDUCKGO SEARCH TOOL
# --------------------------------------------------

@tool("DuckDuckGo Web Search")
def duckduckgo_search(query: str) -> str:
    """
    Search the internet using DuckDuckGo.

    Returns relevant website titles, URLs and descriptions.
    """

    try:
        results = DDGS().text(
            query,
            max_results=6
        )

        if not results:
            return "No search results found. Try another query."

        search_results = []

        for index, result in enumerate(results, start=1):

            title = result.get("title", "Untitled")
            url = result.get("href") or result.get("url", "")
            description = result.get("body", "")

            search_results.append(
                f"""
                Source {index}
                Title: {title}
                URL: {url}
                Description: {description}
                """
            )

        return "\n".join(search_results)

    except Exception as e:
        return f"Search error: {str(e)}"


# --------------------------------------------------
# 3. GEMINI MODEL CONFIGURATION
# --------------------------------------------------

def get_gemini_models():

    models = get_secret("GEMINI_MODELS", "")

    if not models:
        single_model = get_secret("GEMINI_MODEL", "")
        models = single_model

    model_list = [
        model.strip()
        for model in models.split(",")
        if model.strip()
    ]

    if not model_list:
        raise ValueError(
            "No Gemini models configured in Streamlit Secrets."
        )

    return model_list


# --------------------------------------------------
# 4. CREATE SINGLE RESEARCH AGENT
# --------------------------------------------------

def create_research_agent(model_name, api_key):

    llm = LLM(
        model=f"gemini/{model_name}",
        api_key=api_key,
        temperature=0.2
    )

    researcher = Agent(

        role="Professional AI Research Analyst",

        goal=(
            "Conduct detailed internet research, identify "
            "reliable information, analyze findings and "
            "produce a professional research report."
        ),

        backstory=(
            "You are an experienced research analyst "
            "specializing in technical, academic and "
            "professional research. You prioritize credible "
            "sources, verify important claims where possible "
            "and never fabricate information or references."
        ),

        llm=llm,

        tools=[
            duckduckgo_search
        ],

        verbose=True,

        allow_delegation=False,

        max_iter=8
    )

    return researcher


# --------------------------------------------------
# 5. CREATE RESEARCH TASK
# --------------------------------------------------

def create_research_task(
    researcher,
    topic,
    depth,
    source_count
):

    depth_instructions = {

        "Quick": (
            "Provide a concise report covering "
            "the most important findings."
        ),

        "Standard": (
            "Provide balanced research with detailed "
            "explanations and practical insights."
        ),

        "In-depth": (
            "Provide comprehensive research, compare "
            "different perspectives, discuss limitations "
            "and identify future research opportunities."
        )
    }

    task = Task(

        description=f"""

        RESEARCH TOPIC:
        {topic}

        RESEARCH DEPTH:
        {depth}

        TARGET SOURCES:
        Approximately {source_count} distinct sources.

        RESEARCH INSTRUCTIONS:

        1. Understand the research topic.

        2. Break the topic into relevant research questions.

        3. Use DuckDuckGo to search the internet
           with multiple focused queries.

        4. Prefer credible sources, including:
           - Government websites
           - Universities
           - Research institutions
           - Scientific publications
           - Professional organizations

        5. Analyze the information collected.

        6. Cross-check important findings where possible.

        7. Do not invent statistics, facts, authors,
           publication dates or website URLs.

        8. Clearly identify limitations and conflicting
           information.

        9. Distinguish factual findings from analysis.

        REPORT REQUIREMENTS:

        {depth_instructions.get(depth, depth_instructions["Standard"])}

        Prepare a professional research report using
        the following structure:

        # Research Report

        ## 1. Executive Summary

        ## 2. Introduction

        ## 3. Research Objectives and Scope

        ## 4. Key Findings

        ## 5. Detailed Analysis

        ## 6. Challenges and Limitations

        ## 7. Future Opportunities

        ## 8. Conclusion

        ## 9. References

        Include source titles and exact URLs obtained
        through the search tool.

        Do not claim that a source was independently
        verified if only its search-result snippet
        was available.

        """,

        expected_output=(
            "A comprehensive, professional research report "
            "with structured sections, evidence-based "
            "findings, analysis, conclusions and references."
        ),

        agent=researcher
    )

    return task


# --------------------------------------------------
# 6. BUILD CREW
# --------------------------------------------------

def build_research_crew(
    topic,
    depth="Standard",
    source_count=8,
    model_name=None
):

    api_key = (
        get_secret("GEMINI_API_KEY")
        or get_secret("GOOGLE_API_KEY")
    )

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing from Streamlit Secrets."
        )

    if not model_name:
        model_name = get_gemini_models()[0]

    researcher = create_research_agent(
        model_name,
        api_key
    )

    research_task = create_research_task(
        researcher,
        topic,
        depth,
        source_count
    )

    crew = Crew(

        agents=[researcher],

        tasks=[research_task],

        process=Process.sequential,

        verbose=True
    )

    return crew


# --------------------------------------------------
# 7. RUN RESEARCH WITH MODEL FALLBACK
# --------------------------------------------------

def run_research(
    topic,
    depth="Standard",
    source_count=8
):

    models = get_gemini_models()

    errors = []

    for model_name in models:

        try:

            st.info(
                f"Research agent is using Gemini: {model_name}"
            )

            crew = build_research_crew(
                topic=topic,
                depth=depth,
                source_count=source_count,
                model_name=model_name
            )

            result = crew.kickoff()

            return str(result)

        except Exception as e:

            error_message = str(e)

            errors.append(
                f"{model_name}: {error_message}"
            )

            st.warning(
                f"{model_name} failed. Trying the next configured model..."
            )

            continue

    raise RuntimeError(
        "All configured Gemini models failed:\n\n"
        + "\n".join(errors)
    )
