
import streamlit as st
from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool
from ddgs import DDGS


# ----------------------------------
# Get Gemini API Key
# ----------------------------------

def get_secret(key):
    return st.secrets.get(key, "")


# ----------------------------------
# DuckDuckGo Search Tool
# ----------------------------------

@tool("DuckDuckGo Web Search")
def duckduckgo_search(query: str) -> str:
    """Search the web and return a maximum of three relevant results."""

    try:
        with DDGS(timeout=8) as search:
            results = search.text(
                query,
                max_results=3
            )

        if not results:
            return "No search results found."

        output = []

        for item in results:
            output.append(
                f"Title: {item.get('title', '')}\n"
                f"URL: {item.get('href', '')}\n"
                f"Description: {item.get('body', '')}"
            )

        return "\n\n".join(output)

    except Exception as e:
        return f"Web search failed: {str(e)}"


# ----------------------------------
# Gemini Model Configuration
# ----------------------------------

def get_gemini_models():

    models = get_secret("GEMINI_MODELS")

    if models:
        return [
            model.strip()
            for model in models.split(",")
            if model.strip()
        ]

    single_model = get_secret("GEMINI_MODEL")

    if single_model:
        return [single_model.strip()]

    return ["gemini-helium"]


# ----------------------------------
# Create Research Agent
# ----------------------------------

def create_research_agent(model_name, api_key):

    llm = LLM(
        model=f"gemini/{model_name}",
        api_key=api_key,
        temperature=0.2
    )

    agent = Agent(
        role="Professional AI Research Analyst",

        goal=(
            "Research the given topic using a small number of "
            "relevant web searches and prepare an accurate report."
        ),

        backstory=(
            "You are a professional research analyst. "
            "You provide clear, factual and well-organised reports."
        ),

        tools=[duckduckgo_search],
        llm=llm,

        verbose=False,
        allow_delegation=False,
        max_iter=2,
        max_execution_time=60,
        max_retry_limit=1
    )

    return agent


# ----------------------------------
# Create Research Task
# ----------------------------------

def create_research_task(topic, agent):

    task = Task(

        description=f"""
Research the following topic:

{topic}

Instructions:

1. Perform no more than two web searches.
2. Use the DuckDuckGo search tool when necessary.
3. Avoid unnecessary repeated searches.
4. Use reliable and relevant information.
5. Explain the topic in simple, professional language.
6. Do not invent facts or references.

Prepare a concise research report containing:

- Introduction
- Key concepts
- Applications or examples
- Benefits and limitations
- Conclusion

Keep the report approximately 500-800 words.
""",

        expected_output=(
            "A concise, structured research report with clear headings, "
            "relevant examples and a conclusion."
        ),

        agent=agent
    )

    return task


# ----------------------------------
# Run Research with Model Fallback
# ----------------------------------

def run_research(topic):

    api_key = get_secret("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing from Streamlit Secrets."
        )

    models = get_gemini_models()

    errors = []

    for model_name in models:

        try:

            agent = create_research_agent(
                model_name,
                api_key
            )

            task = create_research_task(
                topic,
                agent
            )

            crew = Crew(
                agents=[agent],
                tasks=[task],
                process=Process.sequential,
                verbose=False
            )

            result = crew.kickoff()

            return str(result)

        except Exception as e:

            errors.append(
                f"{model_name}: {str(e)}"
            )

            st.warning(
                f"{model_name} failed. Trying the next configured model..."
            )

    raise RuntimeError(
        "All configured Gemini models failed:\n\n"
        + "\n\n".join(errors)
    )
