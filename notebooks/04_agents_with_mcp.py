"""n04_agents_with_mcp.py
Notebook 4: MCP-Based Optimized Multi-Agent Research Workflow

This version uses:
- Fewer agents
- Fewer tasks
- Real local MCP server
- Same RAG knowledge base through MCP

"""

from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters


# ---------------------------------------------------------
# Project Path Setup
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


# ---------------------------------------------------------
# Load Environment Variables
# ---------------------------------------------------------
load_dotenv(PROJECT_ROOT / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found. Please check your .env file.")


# ---------------------------------------------------------
# Output Paths
# ---------------------------------------------------------
REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "notebook4_mcp_report.md"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics" / "notebook4_metrics.json"

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Define LLM
# ---------------------------------------------------------
llm = LLM(
    model="gpt-4o-mini",
    temperature=0.3
)


# ---------------------------------------------------------
# Research Query
# ---------------------------------------------------------
research_query = """
Prepare a competitive intelligence report on Tata Motors and Mahindra in the Indian EV market.
Include company overview, market trends, strengths, risks, opportunities, and recommendations.
"""


# ---------------------------------------------------------
# MCP Server Configuration
# ---------------------------------------------------------
MCP_SERVER_PATH = PROJECT_ROOT / "src" / "mcp" / "insightgrid_mcp_server.py"

if not MCP_SERVER_PATH.exists():
    raise FileNotFoundError(f"MCP server file not found: {MCP_SERVER_PATH}")

server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(MCP_SERVER_PATH)],
    env=os.environ.copy()
)


# ---------------------------------------------------------
# Helper: Save Report
# ---------------------------------------------------------
def save_report(report_text: str) -> None:
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(report_text)

    print(f"Report saved at: {REPORT_PATH}")


# ---------------------------------------------------------
# Helper: Save Metrics
# ---------------------------------------------------------
def save_metrics(metrics: dict) -> None:
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print(f"Metrics saved at: {METRICS_PATH}")


# ---------------------------------------------------------
# Main Workflow
# ---------------------------------------------------------
def main() -> None:
    print("Starting Notebook 4: MCP-Based Research Workflow")
    print(f"MCP Server Path: {MCP_SERVER_PATH}")

    start_time = time.time()

    # CrewAI connects to the local MCP server.
    # The MCP server exposes tools as CrewAI-compatible tools.
    with MCPServerAdapter(server_params) as mcp_tools:
        tool_names = [getattr(tool, "name", "unknown_tool") for tool in mcp_tools]

        print("\nMCP tools loaded successfully:")
        for name in tool_names:
            print(f"- {name}")

        # ---------------------------------------------------------
        # Agents
        # ---------------------------------------------------------

        mcp_research_agent = Agent(
            role="MCP-Enabled Enterprise Research Specialist",
            goal=(
                "Use MCP-discovered tools to collect company, market, and RAG-based knowledge "
                "for the competitive intelligence report."
            ),
            backstory=(
                "You are a research specialist at InsightGrid AI. "
                "Unlike earlier workflows, you do not directly use local tools. "
                "You access tools through a real MCP server. "
                "Your job is to collect concise, useful, and grounded research evidence."
            ),
            tools=mcp_tools,
            llm=llm,
            verbose=True
        )

        strategy_analyst_agent = Agent(
            role="Enterprise Strategy Analyst",
            goal=(
                "Analyze MCP tool outputs and convert them into business insights, risks, "
                "opportunities, and strategic recommendations."
            ),
            backstory=(
                "You are a strategy analyst at InsightGrid AI. "
                "You compare companies, identify business implications, score risks where useful, "
                "and build recommendations using MCP-exposed tools."
            ),
            tools=mcp_tools,
            llm=llm,
            verbose=True
        )

        report_qa_agent = Agent(
            role="Enterprise Report and QA Specialist",
            goal=(
                "Create the final structured report and review it for completeness, grounding, "
                "clarity, and limitations."
            ),
            backstory=(
                "You are responsible for converting the research and analysis into an enterprise-ready "
                "decision-support report. You also include a QA review explaining strengths and limitations."
            ),
            llm=llm,
            verbose=True
        )

        # ---------------------------------------------------------
        # Tasks
        # ---------------------------------------------------------

        research_task = Task(
            description=(
                "Use MCP-discovered tools to collect research for the query:\n\n"
                "{research_query}\n\n"
                "You must use the MCP tools for:\n"
                "1. Tata Motors company profile\n"
                "2. Mahindra company profile\n"
                "3. Indian EV market summary\n"
                "4. RAG retrieval from the knowledge base\n\n"
                "Return a compact research brief with clear source notes and retrieved evidence."
            ),
            expected_output=(
                "A compact MCP-based research brief containing Tata Motors context, Mahindra context, "
                "Indian EV market context, RAG-retrieved evidence, and source notes."
            ),
            agent=mcp_research_agent
        )

        analysis_task = Task(
            description=(
                "Analyze the MCP-based research brief from the previous task. "
                "Use MCP tools where helpful, especially risk_score and recommendation_builder. "
                "Compare Tata Motors and Mahindra in the Indian EV market.\n\n"
                "Focus on:\n"
                "- strengths\n"
                "- risks\n"
                "- opportunities\n"
                "- strategic recommendations\n"
                "- whether the smaller MCP workflow can match Notebook 3 quality"
            ),
            expected_output=(
                "A strategic analysis containing competitor comparison, key strengths, risks, "
                "opportunities, and recommendations."
            ),
            agent=strategy_analyst_agent,
            context=[research_task]
        )

        report_task = Task(
            description=(
                "Create the final Markdown report using the research and analysis context. "
                "The report must include:\n\n"
                "# MCP-Based Competitive Intelligence Report\n"
                "## Executive Summary\n"
                "## Research Objective\n"
                "## MCP Architecture Summary\n"
                "## Market Context: Indian EV Market\n"
                "## Tata Motors Analysis\n"
                "## Mahindra Analysis\n"
                "## Competitor Comparison\n"
                "## Strategic Risks\n"
                "## Recommendations\n"
                "## Notebook 3 vs Notebook 4 Comparison\n"
                "## QA Review\n"
                "## Notebook 4 Limitations\n\n"
                "Clearly mention that this version uses fewer agents and tasks, while exposing tools "
                "through a real local MCP server."
            ),
            expected_output=(
                "A complete enterprise-ready Markdown report with QA notes and Notebook 4 limitations."
            ),
            agent=report_qa_agent,
            context=[research_task, analysis_task]
        )

        # ---------------------------------------------------------
        # Crew
        # ---------------------------------------------------------

        crew = Crew(
            agents=[
                mcp_research_agent,
                strategy_analyst_agent,
                report_qa_agent
            ],
            tasks=[
                research_task,
                analysis_task,
                report_task
            ],
            process=Process.sequential,
            memory=False,
            verbose=True
        )

        # ---------------------------------------------------------
        # Run Crew
        # ---------------------------------------------------------

        result = crew.kickoff(
            inputs={
                "research_query": research_query
            }
        )

        end_time = time.time()
        execution_time = round(end_time - start_time, 2)

        final_report = str(result)

        print("\nCrew execution completed.")
        print(f"Execution time: {execution_time} seconds")

        # ---------------------------------------------------------
        # Save Report
        # ---------------------------------------------------------

        save_report(final_report)

        # ---------------------------------------------------------
        # Save Metrics
        # ---------------------------------------------------------

        metrics = {
    "notebook_id": "04",
    "notebook_name": "04_agents_with_mcp",
    "stage_name": "Notebook 4",
    "architecture": "Optimized Real MCP + RAG",
    "version": "optimized_real_mcp_rag",

    "research_query": research_query,

    "agents_used": 3,
    "tasks_used": 3,
    "workflow_type": "sequential",

    "llm_used": True,
    "tools_used": True,
    "custom_tools_used": True,
    "builtin_tools_used": False,
    "rag_used": True,
    "memory_used": False,
    "mcp_used": True,
    "real_mcp_server": True,

    "total_tools_available": len(tool_names),
    "tool_names": tool_names,

    "knowledge_base_used": True,
    "knowledge_sources_count": 4,
    "rag_access_type": "through_mcp_tool",

    "mcp_transport": "stdio",
    "mcp_server_file": str(MCP_SERVER_PATH),

    "execution_time_seconds": execution_time,
    "task_completion": "success",

    "report_path": "outputs/reports/notebook4_mcp_report.md",
    "metrics_path": "outputs/metrics/notebook4_metrics.json",

    "main_improvement": "Uses a real local MCP server to expose tools and RAG while reducing agents and tasks.",
    "limitation": "CrewAI built-in memory was disabled because LanceDB/PyArrow was blocked by the local Windows policy. Task context passing and RAG grounding are still used.",
    "run_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}

        save_metrics(metrics)

        print("\nNotebook 4 completed successfully.")


if __name__ == "__main__":
    main()