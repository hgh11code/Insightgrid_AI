"""
InsightGrid AI Dashboard

This Streamlit dashboard compares all four project stages:

Notebook 1: Basic CrewAI agents, tasks, and crew
Notebook 2: Agents with custom tools
Notebook 3: Professional RAG + memory workflow
Notebook 4: Optimized real MCP workflow

Run from project root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px


# ---------------------------------------------------------
# Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="InsightGrid AI Workflow Comparison Dashboard",
    page_icon="📊",
    layout="wide"
)


# ---------------------------------------------------------
# Project Paths
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def load_json_file(file_path: Path) -> dict:
    if not file_path.exists():
        return {}

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        return {
            "notebook": file_path.stem,
            "error": str(error)
        }


def safe_get(data: dict, key: str, default=None):
    return data.get(key, default)


def load_metrics() -> list[dict]:
    metric_files = [
        METRICS_DIR / "notebook1_metrics.json",
        METRICS_DIR / "notebook2_metrics.json",
        METRICS_DIR / "notebook3_metrics.json",
        METRICS_DIR / "notebook4_metrics.json",
    ]

    metrics = []

    for file_path in metric_files:
        data = load_json_file(file_path)

        if data:
            data["metric_file"] = file_path.name
            metrics.append(data)

    return metrics


def build_comparison_dataframe(metrics: list[dict]) -> pd.DataFrame:
    rows = []

    for metric in metrics:
        rows.append(
            {
                "Notebook ID": safe_get(metric, "notebook_id", "unknown"),
                "Stage": safe_get(metric, "stage_name", "unknown"),
                "Architecture": safe_get(metric, "architecture", "unknown"),
                "Version": safe_get(metric, "version", "unknown"),

                "Agents Used": safe_get(metric, "agents_used", 0),
                "Tasks Used": safe_get(metric, "tasks_used", 0),
                "Workflow Type": safe_get(metric, "workflow_type", "unknown"),

                "LLM Used": safe_get(metric, "llm_used", False),
                "Tools Used": safe_get(metric, "tools_used", False),
                "Custom Tools Used": safe_get(metric, "custom_tools_used", False),
                "Built-in Tools Used": safe_get(metric, "builtin_tools_used", False),
                "RAG Used": safe_get(metric, "rag_used", False),
                "Memory Used": safe_get(metric, "memory_used", False),
                "MCP Used": safe_get(metric, "mcp_used", False),
                "Real MCP Server": safe_get(metric, "real_mcp_server", False),

                "Total Tools Available": safe_get(metric, "total_tools_available", 0),
                "Knowledge Base Used": safe_get(metric, "knowledge_base_used", False),
                "Knowledge Sources Count": safe_get(metric, "knowledge_sources_count", 0),
                "RAG Access Type": safe_get(metric, "rag_access_type", "none"),

                "MCP Transport": safe_get(metric, "mcp_transport", "none"),
                "Execution Time Seconds": safe_get(metric, "execution_time_seconds", 0),
                "Task Completion": safe_get(metric, "task_completion", "unknown"),

                "Main Improvement": safe_get(metric, "main_improvement", ""),
                "Limitation": safe_get(metric, "limitation", ""),
                "Report Path": safe_get(metric, "report_path", ""),
                "Run Timestamp": safe_get(metric, "run_timestamp", "unknown"),
            }
        )

    df = pd.DataFrame(rows)

    if not df.empty:
        df["Notebook ID"] = pd.to_numeric(df["Notebook ID"], errors="coerce")
        df = df.sort_values("Notebook ID")

    return df


def calculate_capability_score(row: pd.Series) -> int:
    score = 0

    if row["Agents Used"] > 0:
        score += 1

    if row["Tools Used"]:
        score += 2

    if row["RAG Used"]:
        score += 3

    if row["Memory Used"]:
        score += 1

    if row["MCP Used"]:
        score += 3

    if row["Real MCP Server"]:
        score += 2

    return score


def read_report(report_name: str) -> str:
    file_path = REPORTS_DIR / report_name

    if not file_path.exists():
        return f"Report file not found: {report_name}"

    try:
        return file_path.read_text(encoding="utf-8")
    except Exception as error:
        return f"Could not read report: {error}"


# ---------------------------------------------------------
# Load Data
# ---------------------------------------------------------
metrics = load_metrics()

if not metrics:
    st.error("No metrics files found in outputs/metrics/. Run the notebooks first.")
    st.stop()

df = build_comparison_dataframe(metrics)
df["Capability Score"] = df.apply(calculate_capability_score, axis=1)


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("InsightGrid AI Workflow Comparison Dashboard")

st.markdown(
    """
This dashboard compares the four development stages of the **InsightGrid AI: CrewAI-Based Enterprise Research and Decision-Support Copilot**.

The goal is to show how the system improves from a basic multi-agent workflow to a tool-using, RAG-grounded, and MCP-enabled enterprise architecture.
"""
)


# ---------------------------------------------------------
# KPI Cards
# ---------------------------------------------------------
st.subheader("Project Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Versions", len(df))

with col2:
    latest_agents = int(df.iloc[-1]["Agents Used"])
    st.metric("Final Agents Used", latest_agents)

with col3:
    latest_tasks = int(df.iloc[-1]["Tasks Used"])
    st.metric("Final Tasks Used", latest_tasks)

with col4:
    latest_time = df.iloc[-1]["Execution Time Seconds"]
    st.metric("Final Execution Time", f"{latest_time}s")


# ---------------------------------------------------------
# Main Comparison Table
# ---------------------------------------------------------
st.subheader("1. Full Workflow Comparison")

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)


# ---------------------------------------------------------
# Architecture Progression
# ---------------------------------------------------------
st.subheader("2. Architecture Progression")

architecture_notes = pd.DataFrame(
    [
        {
            "Stage": "Notebook 1",
            "Main Upgrade": "Basic CrewAI workflow",
            "Description": "Uses agents, tasks, crew, and sequential execution. No tools, RAG, or MCP."
        },
        {
            "Stage": "Notebook 2",
            "Main Upgrade": "Tool integration",
            "Description": "Adds custom tools so agents can use structured company, market, and comparison utilities."
        },
        {
            "Stage": "Notebook 3",
            "Main Upgrade": "Professional RAG and memory",
            "Description": "Adds more agents, more tasks, knowledge base retrieval, RAG pipeline, and memory."
        },
        {
            "Stage": "Notebook 4",
            "Main Upgrade": "Real MCP optimization",
            "Description": "Uses a real local MCP server to expose tools, keeps RAG, reduces agents/tasks, and improves architecture."
        },
    ]
)

st.dataframe(
    architecture_notes,
    use_container_width=True,
    hide_index=True
)


# ---------------------------------------------------------
# Charts
# ---------------------------------------------------------
st.subheader("3. Visual Comparison")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    fig_agents = px.bar(
        df,
        x="Stage",
        y="Agents Used",
        text="Agents Used",
        title="Agents Used Across Versions"
    )
    fig_agents.update_traces(textposition="outside")
    st.plotly_chart(fig_agents, use_container_width=True)

with chart_col2:
    fig_tasks = px.bar(
        df,
        x="Stage",
        y="Tasks Used",
        text="Tasks Used",
        title="Tasks Used Across Versions"
    )
    fig_tasks.update_traces(textposition="outside")
    st.plotly_chart(fig_tasks, use_container_width=True)


chart_col3, chart_col4 = st.columns(2)

with chart_col3:
    fig_time = px.line(
        df,
        x="Stage",
        y="Execution Time Seconds",
        markers=True,
        title="Execution Time Across Versions"
    )
    st.plotly_chart(fig_time, use_container_width=True)

with chart_col4:
    fig_capability = px.bar(
        df,
        x="Stage",
        y="Capability Score",
        text="Capability Score",
        title="Capability Score Across Versions"
    )
    fig_capability.update_traces(textposition="outside")
    st.plotly_chart(fig_capability, use_container_width=True)


# ---------------------------------------------------------
# Feature Matrix
# ---------------------------------------------------------
st.subheader("4. Feature Availability Matrix")

feature_columns = [
    "Stage",
    "Tools Used",
    "RAG Used",
    "Memory Used",
    "MCP Used",
    "Real MCP Server",
]

feature_df = df[feature_columns].copy()

for col in feature_columns[1:]:
    feature_df[col] = feature_df[col].apply(lambda value: "Yes" if value else "No")

st.dataframe(
    feature_df,
    use_container_width=True,
    hide_index=True
)


# ---------------------------------------------------------
# Notebook 3 vs Notebook 4 Focus
# ---------------------------------------------------------
st.subheader("5. Notebook 3 vs Notebook 4 Optimization View")

notebook3 = df[df["Stage"] == "Notebook 3"]
notebook4 = df[df["Stage"] == "Notebook 4"]

if not notebook3.empty and not notebook4.empty:
    n3 = notebook3.iloc[0]
    n4 = notebook4.iloc[0]

    optimization_df = pd.DataFrame(
        [
            {
                "Metric": "Agents Used",
                "Notebook 3": n3["Agents Used"],
                "Notebook 4": n4["Agents Used"],
                "Interpretation": "Notebook 4 should use fewer agents while maintaining output quality."
            },
            {
                "Metric": "Tasks Used",
                "Notebook 3": n3["Tasks Used"],
                "Notebook 4": n4["Tasks Used"],
                "Interpretation": "Notebook 4 should reduce task handoffs and simplify execution."
            },
            {
                "Metric": "RAG Used",
                "Notebook 3": "Yes" if n3["RAG Used"] else "No",
                "Notebook 4": "Yes" if n4["RAG Used"] else "No",
                "Interpretation": "Both versions keep knowledge grounding."
            },
            {
                "Metric": "MCP Used",
                "Notebook 3": "Yes" if n3["MCP Used"] else "No",
                "Notebook 4": "Yes" if n4["MCP Used"] else "No",
                "Interpretation": "Notebook 4 adds real MCP-based tool access."
            },
            {
                "Metric": "Execution Time Seconds",
                "Notebook 3": n3["Execution Time Seconds"],
                "Notebook 4": n4["Execution Time Seconds"],
                "Interpretation": "Notebook 4 is expected to be faster because it uses fewer agents and tasks."
            },
        ]
    )

    st.dataframe(
        optimization_df,
        use_container_width=True,
        hide_index=True
    )

    agent_reduction = n3["Agents Used"] - n4["Agents Used"]
    task_reduction = n3["Tasks Used"] - n4["Tasks Used"]

    col_a, col_b = st.columns(2)

    with col_a:
        st.metric("Agent Reduction", agent_reduction)

    with col_b:
        st.metric("Task Reduction", task_reduction)

else:
    st.info("Notebook 3 and Notebook 4 metrics are both required for this comparison.")


# ---------------------------------------------------------
# Reports Viewer
# ---------------------------------------------------------
st.subheader("6. Generated Report Viewer")

report_options = {
    "Notebook 1 Report": "outputs/reports/01_basic_agents_task_crewAI.md",
    "Notebook 2 Report": "outputs/reports/02_agents_with_tools.md",
    "Notebook 3 Report": "outputs/reports/03_agents_with_rag.md",
    "Notebook 4 Report": "outputs/reports/notebook4_mcp_report.md",
}

selected_report_label = st.selectbox(
    "Select a report to preview:",
    list(report_options.keys())
)

selected_report_path = PROJECT_ROOT / report_options[selected_report_label]

if selected_report_path.exists():
    report_text = selected_report_path.read_text(encoding="utf-8")
    st.markdown(report_text)
else:
    st.warning(f"Report file not found: {selected_report_path}")

# ---------------------------------------------------------
# Final Interpretation
# ---------------------------------------------------------
st.subheader("7. Final Interpretation")

st.markdown(
    """
The project shows a clear architectural progression:

- **Notebook 1** establishes the basic CrewAI foundation.
- **Notebook 2** improves the workflow by adding custom tools.
- **Notebook 3** improves grounding and intelligence using RAG, memory, and a larger agent/task structure.
- **Notebook 4** demonstrates enterprise-style optimization by using a real MCP server, fewer agents, fewer tasks, and MCP-exposed RAG tools.

The most important comparison is between Notebook 3 and Notebook 4. Notebook 3 proves that a larger RAG-based multi-agent system can produce detailed results. Notebook 4 tests whether a smaller but better-architected MCP-based workflow can achieve similar or better results with reduced complexity and stronger tool communication.
"""
)