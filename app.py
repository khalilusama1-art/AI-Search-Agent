
import streamlit as st
from agent import run_research

# ----------------------------------
# Page Configuration
# ----------------------------------
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔍",
    layout="wide"
)

# ----------------------------------
# Custom Styling
# ----------------------------------
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
    max-width: 1100px;
}
h1 {
    color: #17365D;
}
.stButton > button {
    width: 100%;
    height: 48px;
    background-color: #17365D;
    color: white;
    border-radius: 8px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# Application Header
# ----------------------------------
st.title("🔍 AI Research Agent")

st.markdown(
    "### Your intelligent assistant for web-based research"
)

st.write(
    "Enter a research topic below. The AI agent will search "
    "the web, analyse the information and prepare a structured report."
)

st.divider()

# ----------------------------------
# Sidebar
# ----------------------------------
with st.sidebar:
    st.header("About the Agent")
    st.write(
        "This application uses CrewAI to coordinate an AI research "
        "agent, Gemini for reasoning and DuckDuckGo for web search."
    )

    st.divider()

    st.subheader("Research Features")
    st.write("🌐 Web searching")
    st.write("🧠 AI-powered analysis")
    st.write("📄 Structured research reports")

    st.divider()

    st.caption("AI Research Agent | Built with Streamlit and CrewAI")

# ----------------------------------
# Research Input
# ----------------------------------
st.subheader("Enter Your Research Topic")

topic = st.text_area(
    "Research topic",
    placeholder="Example: Application of AI in Civil Engineering",
    height=100
)

# ----------------------------------
# Research Button
# ----------------------------------
if st.button("🚀 Start Research"):

    if not topic.strip():
        st.warning("Please enter a research topic first.")

    elif not st.secrets.get("GEMINI_API_KEY"):
        st.error(
            "Gemini API key not found. Please configure "
            "GEMINI_API_KEY in Streamlit Secrets."
        )

    else:
        st.session_state["research_report"] = None

        with st.spinner(
            "AI Research Agent is searching and analysing information. "
            "Please wait..."
        ):
            try:
                report = run_research(topic.strip())

                st.session_state["research_report"] = str(report)

            except Exception as e:
                st.error("Research could not be completed.")
                st.exception(e)

# ----------------------------------
# Display Research Report
# ----------------------------------
if st.session_state.get("research_report"):

    st.divider()
    st.subheader("📄 Research Report")

    st.markdown(st.session_state["research_report"])

    st.download_button(
        label="⬇️ Download Research Report",
        data=st.session_state["research_report"],
        file_name="AI_Research_Report.txt",
        mime="text/plain"
    )

    st.success("Research completed successfully!")
