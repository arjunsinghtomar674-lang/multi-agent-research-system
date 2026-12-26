import streamlit as st
import os

os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
os.environ["TAVILY_API_KEY"] = st.secrets["TAVILY_API_KEY"]

from pipeline2 import run_research_pipeline

# Page configuration
st.set_page_config(
    page_title="Multi Agent Research System",
    page_icon="🔎",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main-title {
    font-size: 35px;
    font-weight: bold;
    color: #4F8BF9;
}
.subtitle {
    color: gray;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">🔎 Multi Agent Research System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered research using Search, Reader, Writer and Critic Agents</div>',
    unsafe_allow_html=True
)

st.divider()

# Sidebar
with st.sidebar:
    st.title("About Project")
    st.write("This system uses multiple AI agents to perform automated research.")

    st.subheader("Agents")
    st.write("🔍 Search Agent")
    st.write("📖 Reader Agent")
    st.write("📝 Writer Agent")
    st.write("🧠 Critic Agent")

    st.divider()
    st.caption("Powered by LangChain, Gemini and Streamlit")

# Research input
st.subheader("Enter Your Research Topic")

with st.form("research_form"):
    topic = st.text_area(
        "Research Topic",
        placeholder="Example: Indian Team Playing XI for 2027 World Cup",
        height=100
    )

    submit = st.form_submit_button(
        "🚀 Start Research",
        use_container_width=True
    )

# Run research pipeline
if submit:

    if not topic.strip():
        st.warning("Please enter a research topic.")

    else:
        try:
            with st.spinner("AI Agents are working... Please wait!"):

                results = run_research_pipeline(topic.strip())

            st.success("Research Completed Successfully!")

            st.session_state["results"] = results
            st.session_state["topic"] = topic

        except Exception as e:
            st.error("Something went wrong!")
            st.exception(e)


# Display results
if "results" in st.session_state:

    results = st.session_state["results"]

    st.divider()

    st.subheader("Research Results")
    st.write("Topic:", st.session_state["topic"])

    # Four tabs for four stages
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Search Agent",
        "📖 Reader Agent",
        "📝 Writer Agent",
        "🧠 Critic Agent"
    ])

    # Search results
    with tab1:
        st.subheader("Search Agent Results")
        st.write(results.get("search_results", "No results found"))

    # Scraped content
    with tab2:
        st.subheader("Reader Agent Output")
        st.write(results.get("scraped_content", "No content found"))

    # Final report
    with tab3:
        st.subheader("Final Research Report")

        report = results.get("report", "")
        st.markdown(report if isinstance(report, str) else str(report))

        if isinstance(report, str) and report:
            st.download_button(
                label="⬇️ Download Report",
                data=report,
                file_name="research_report.md",
                mime="text/markdown"
            )

    # Critic feedback
    with tab4:
        st.subheader("Critic Agent Feedback")
        st.write(results.get("feedback", "No feedback found"))

    if st.button("Clear Results"):
        del st.session_state["results"]
        del st.session_state["topic"]
        st.rerun()
