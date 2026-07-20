''' 03_agents_with_rag.py
In this, multi ai agent system we bring addition of RAG along with agents, tasks, tools, 
also only crew runs here and all the required parts of this system are in src/ folder,
like agents, tasks, tools, rag. RAG have four parts documents reader, text splitter,
vector store. These files helps in document loading, text splitting embedding and generating 
chunks based on similarity score from query. Also more agenst and tasks
are added in this system to check if adding agents and atsks improve result 
for better comparison with different systems with less agents.
'''

#1. Libraries
#CrewAi core components
import sys
from pathlib import Path

# Add project root to sys.path so `src.*` imports resolve
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crewai import Agent, Task, Crew, Process, LLM

from src.agents.notebook_03_agents import (
    research_planner_agent,
    market_research_agent,
    rag_knowledge_agent,
    strategy_agent,
    reporting_agent,
    compliance_agent,
)
from src.tasks.notebook_03_tasks import (
    create_planning_task,
    create_market_research_task,
    create_company_intelligence_task,
    create_rag_retrieval_task,
    create_analysis_task,
    create_report_task,
    create_compliance_task,
)

#enviroment variables
from dotenv import load_dotenv
import os

import json
import time
from datetime import datetime


#1. Load environment variables
load_dotenv()

print("All dependencies imported successfully.")


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

#2. Key and path validation
if OPENAI_API_KEY:
    print("API key loaded successfully.")
else:
    print("API key not found. Please check your .env file.")

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = BASE_DIR / "outputs" / "reports" / "03_agents_with_rag.md"
METRICS_PATH = BASE_DIR / "outputs" / "metrics" / "notebook3_metrics.json"

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)


#3. Research Query
research_query = """
Prepare a competitive intelligence report on Tata Motors and Mahindra 
in the Indian EV market. Include company overview, market trends, 
strengths, risks, and recommendations.
"""

#4. llm configuration
llm = LLM(
    model="gpt-4o-mini",
    temperature=0.3
)

print("LLM configured successfully.")


# 5. Tasks in dependency order

planning_task = create_planning_task(research_planner_agent)

compliance_task = create_compliance_task(
    compliance_agent,
    context=[planning_task],
)

market_research_task = create_market_research_task(
    market_research_agent,
    context=[planning_task, compliance_task],
)

company_intelligence_task = create_company_intelligence_task(
    market_research_agent,
    context=[planning_task, compliance_task, market_research_task],
)

rag_retrieval_task = create_rag_retrieval_task(
    rag_knowledge_agent,
    context=[planning_task, compliance_task],
)

analysis_task = create_analysis_task(
    strategy_agent,
    context=[market_research_task, company_intelligence_task, rag_retrieval_task],
)

report_task = create_report_task(
    reporting_agent,
    context=[analysis_task],
)

#6. Assemble Crew

agents_list = [
    research_planner_agent,
    compliance_agent,
    market_research_agent,
    rag_knowledge_agent,
    strategy_agent,
    reporting_agent,
]

tasks_list = [
    planning_task,
    compliance_task,
    market_research_task,
    company_intelligence_task,
    rag_retrieval_task,
    analysis_task,
    report_task,
]

crew = Crew(
    agents=agents_list,
    tasks=tasks_list,
    process=Process.sequential,
    memory=True,
    verbose=True,
)

if __name__ == "__main__":
    start_time = time.time()
    result = crew.kickoff(inputs={"query": research_query.strip()})

    end_time = time.time()
    execution_time = round(end_time - start_time, 2)

    print("Crew execution completed.")
    print(f"Execution time: {execution_time} seconds")

    #8.  Result saving and printing 

    print(result)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(str(result))

    print(f"Report saved at: {REPORT_PATH}")
    print("\n\n===== FINAL REPORT =====\n")
    print(result)

    # Collect real tool names from the agents that actually have tools attached,
    # instead of hardcoding an empty list.
    tool_names = sorted({
        tool.name
        for agent in agents_list
        for tool in getattr(agent, "tools", []) or []
    })

    metrics = {
    "notebook_id": "03",
    "notebook_name": "03_agents_with_rag",
    "stage_name": "Notebook 3",
    "architecture": "Professional Agents + Tools + RAG + Memory",
    "version": "agents_tools_rag_memory",

    "research_query": research_query,

    "agents_used": len(agents_list),   # was hardcoded 7; now computed, can't drift out of sync
    "tasks_used": len(tasks_list),

    "workflow_type": "sequential",

    "llm_used": True,
    "tools_used": bool(tool_names),
    "custom_tools_used": True,
    "builtin_tools_used": True,
    "rag_used": True,
    "memory_used": True,
    "mcp_used": False,
    "real_mcp_server": False,

    "total_tools_available": len(tool_names),  # was hardcoded 0
    "tool_names": tool_names,                  # was hardcoded []

    "knowledge_base_used": True,
    "knowledge_sources_count": 4,
    "rag_access_type": "direct_rag_pipeline",

    "mcp_transport": "none",
    "mcp_server_file": "none",

    "execution_time_seconds": execution_time,
    "task_completion": "success",

    # was hardcoded to a different filename ("notebook3_rag_report.md") than
    # where the report is actually saved; now derived from REPORT_PATH itself.
    "report_path": str(REPORT_PATH.relative_to(BASE_DIR)),
    "metrics_path": str(METRICS_PATH.relative_to(BASE_DIR)),

    "main_improvement": "Adds professional structure, more agents/tasks, memory, built-in/custom tools, and direct RAG over the knowledge base.",
    "limitation": "No MCP-based tool discovery or secure external tool communication is used.",
    "run_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print(f"Metrics saved at: {METRICS_PATH}")