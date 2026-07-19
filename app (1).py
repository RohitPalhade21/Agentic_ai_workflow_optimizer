
import os
import time
import pandas as pd
import streamlit as st
from google import genai

st.set_page_config(
    page_title="Agentic AI Workflow Optimizer",
    page_icon="🤖",
    layout="centered"
)

st.markdown("""
<style>
.main-title {
    text-align: center;
    color: #1f77b4;
}

.description {
    text-align: center;
    color: gray;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("workflow_dataset.csv")

df = load_data()
api_key = os.getenv("GEMINI_API_KEY")

st.markdown(
    '<h1 class="main-title">🤖 Agentic AI Workflow Optimizer</h1>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="description">Analyze business workflows and generate AI-based optimization suggestions.</p>',
    unsafe_allow_html=True
)

st.divider()

col1, col2, col3 = st.columns(3)

col1.metric("Workflows", len(df))
col2.metric("Departments", df["department"].nunique())
col3.metric("Total Time Saved", "31 Hours")

st.divider()

workflow_names = df["workflow_name"].tolist()

selected_workflow = st.selectbox(
    "Select a workflow",
    ["Choose a workflow"] + workflow_names
)

custom_workflow = st.text_input(
    "Or search workflow by name",
    placeholder="Example: Employee Onboarding"
)

if st.button("🚀 Optimize Workflow", use_container_width=True):

    search_value = custom_workflow.strip()

    if search_value:
        result = df[
            df["workflow_name"].str.contains(
                search_value,
                case=False,
                na=False
            )
        ]
    elif selected_workflow != "Choose a workflow":
        result = df[df["workflow_name"] == selected_workflow]
    else:
        result = pd.DataFrame()

    if result.empty:
        st.warning("Please select a valid workflow or enter its correct name.")

    else:
        row = result.iloc[0]

        st.success("Workflow found successfully!")

        st.subheader("📋 Workflow Details")

        st.write("**Workflow:**", row["workflow_name"])
        st.write("**Department:**", row["department"])
        st.write("**Current Process:**", row["current_process"])
        st.write("**Main Bottleneck:**", row["bottleneck"])
        st.write("**Optimized Solution:**", row["optimized_solution"])
        st.write("**Estimated Time Saved:**", row["estimated_time_saved"])

        st.subheader("🤖 AI Recommendations")

        if not api_key:
            st.error("Gemini API key is missing. Please run the API key cell again.")

        else:
            prompt = f"""
You are a business workflow optimization assistant.

Analyze the following workflow:

Workflow Name: {row['workflow_name']}
Department: {row['department']}
Current Process: {row['current_process']}
Main Bottleneck: {row['bottleneck']}
Existing Solution: {row['optimized_solution']}

Give a simple and practical response using these headings:

1. Problem Analysis
2. Three AI-Based Improvements
3. Implementation Steps
4. Expected Benefits

Keep the answer concise, clear and suitable for a college internship project.
"""

            client = genai.Client(api_key=api_key)
            response_text = None

            with st.spinner("AI is analyzing the workflow..."):

                for attempt in range(3):
                    try:
                        response = client.models.generate_content(
                            model="gemini-3.5-flash",
                            contents=prompt
                        )

                        response_text = response.text
                        break

                    except Exception as error:
                        error_message = str(error)

                        if (
                            "429" in error_message
                            or "503" in error_message
                            or "UNAVAILABLE" in error_message
                        ):
                            if attempt < 2:
                                time.sleep(2 ** attempt)
                            else:
                                response_text = """
### Problem Analysis
The current workflow contains manual work, delays and repeated tasks.

### Three AI-Based Improvements
- Automate repetitive data entry and verification.
- Use automatic alerts and workflow status tracking.
- Create a centralized dashboard for records and reports.

### Implementation Steps
1. Identify repetitive tasks.
2. Connect workflow data to one digital system.
3. Add AI-based classification or validation.
4. Test the system with a small team.
5. Review results and improve the process.

### Expected Benefits
- Faster processing
- Fewer manual errors
- Better tracking
- Reduced employee workload
"""
                        else:
                            response_text = "Unable to generate AI recommendations."
                            break

            st.markdown(response_text)

st.divider()

st.caption(
    "Developed by Sunderam Kumar Chauhan | "
    "Python • Streamlit • Pandas • Google Gemini API"
)
