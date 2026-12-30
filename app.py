"""
AI Research Assistant — Streamlit frontend.

The app runs a single CrewAI research agent. Gemini API credentials are
stored in Streamlit secrets, never in source code.
"""

import os
import streamlit as st

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Read secrets safely. Supports Streamlit Cloud secrets and local environment variables.
def get_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, default)


def get_configured_models() -> list[str]:
    """Display the Gemini model fallback order configured in Streamlit Secrets."""
    raw = get_secret("GEMINI_MODELS", get_secret("GEMINI_MODEL", "Not configured"))
    return [item.strip() for item in raw.split(",") if item.strip()]




# Professional, responsive styling.
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0b1220 0%, #111c31 55%, #101827 100%);
        color: #edf2f7;
    }
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    [data-testid="stSidebar"] {
        background: #101a2b;
        border-right: 1px solid rgba(148,163,184,.16);
    }
    .hero {
        padding: 2rem 2.1rem;
        border: 1px solid rgba(148,163,184,.22);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(37,99,235,.22), rgba(14,165,233,.08));
        margin-bottom: 1.5rem;
    }
    .hero h1 { color: #f8fafc; font-size: clamp(2rem, 4vw, 3rem); margin: 0; }
    .hero p { color: #cbd5e1; font-size: 1.05rem; margin: .65rem 0 0; }
    .info-card {
        padding: 1rem 1.1rem;
        border: 1px solid rgba(148,163,184,.2);
        border-radius: 16px;
        background: rgba(15,23,42,.68);
        min-height: 105px;
    }
    .info-card strong { color: #f8fafc; }
    .info-card span { color: #aebdd0; font-size: .9rem; }
    div.stButton > button[kind="primary"] {
        width: 100%;
        border: 0;
        border-radius: 12px;
        min-height: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #2563eb, #0891b2);
        color: white;
    }
    .small-note { color: #9fb0c5; font-size: .85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🔎 Research Studio")
    st.caption("Single-agent AI research workspace")
    st.divider()
    st.markdown("### Research settings")
    depth = st.selectbox(
        "Research depth",
        ["Quick", "Standard", "In-depth"],
        index=1,
        help="Controls how comprehensive the report should be.",
    )
    source_count = st.slider(
        "Target number of sources",
        min_value=4,
        max_value=15,
        value=8,
        help="A target, not a guarantee. Actual sources depend on search results.",
    )
    st.divider()
    st.markdown("### Model")
    st.caption("Gemini model is configured in Streamlit Secrets.")
    st.code(" → ".join(get_configured_models()), language="text")
    st.markdown(
        '<p class="small-note">Free API quotas vary by model, account and region.</p>',
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero">
      <h1>AI Research Assistant</h1>
      <p>Turn a research question into a structured report supported by web search.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        '<div class="info-card">🧠 <strong>Single AI agent</strong><br>'
        '<span>CrewAI handles the research workflow.</span></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        '<div class="info-card">🌐 <strong>Web discovery</strong><br>'
        '<span>DuckDuckGo finds relevant public web results.</span></div>',
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        '<div class="info-card">📝 <strong>Structured output</strong><br>'
        '<span>Generate and download a Markdown report.</span></div>',
        unsafe_allow_html=True,
    )

st.markdown("### What would you like to research?")
topic = st.text_area(
    "Research topic",
    placeholder="Example: Applications of artificial intelligence in civil engineering",
    height=110,
    label_visibility="collapsed",
)

with st.expander("Tips for a better research question"):
    st.write(
        "- Be specific about the subject and context.\n"
        "- Add a time period or geographical scope if relevant.\n"
        "- Mention whether you want technical, business, academic, or general coverage."
    )

if "research_report" not in st.session_state:
    st.session_state.research_report = ""
if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""

if st.button("✨ Generate research report", type="primary"):
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    elif not get_secret("GEMINI_API_KEY"):
        st.error(
            "Gemini API key not found. Add GEMINI_API_KEY in "
            "Streamlit Cloud → App settings → Secrets."
        )
    else:
        try:
            from agent import run_research

            with st.status("Research agent is working…", expanded=True) as status:
                st.write("Preparing the research task…")
                st.write("Searching the web and analyzing available findings…")
                report = run_research(
                    topic=topic.strip(),
                    depth=depth,
                    source_count=source_count,
                )
                status.update(
                    label="Research report generated",
                    state="complete",
                    expanded=False,
                )
            st.session_state.research_report = report
            st.session_state.last_topic = topic.strip()
        except Exception as exc:
            message = str(exc)
            st.error(f"Research could not be completed: {message}")
            st.info(
                "Check that your Gemini API key, model access and package "
                "installation are correct. Free-tier quotas and model access vary."
            )

if st.session_state.research_report:
    st.divider()
    st.markdown("## 📄 Your research report")
    st.caption(f"Topic: {st.session_state.last_topic}")
    st.markdown(st.session_state.research_report)
    st.download_button(
        "⬇️ Download report (.md)",
        data=st.session_state.research_report,
        file_name="research_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    st.download_button(
        "⬇️ Download report (.txt)",
        data=st.session_state.research_report,
        file_name="research_report.txt",
        mime="text/plain",
        use_container_width=True,
    )

st.divider()
st.caption("AI Research Assistant · Verify important claims against the original sources.")
