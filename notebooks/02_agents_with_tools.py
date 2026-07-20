''' 02_agents_with_tools.py 
In this notebook we bring agents, tasks, tools together to build multi ai agent system. Also how make folder structure like real world,
production system. In first notebook we used jupyter style notebook. In this notebook_2_tools.py will be sr/tools/ folder we will import them 
here and run the system. 
'''

#1. Libraries 
#CrewAi core components
from crewai import Agent, Task, Crew, Process, LLM
import sys
from pathlib import Path

# Add project root to sys.path so `src.*` imports resolve
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tools.notebook_2_tools import (
    CompanyResearchTool,
    MarketTrendsTool,
    CompetitorComparisonTool
)

#enviroment variables
from dotenv import load_dotenv
import os

import json
import time
from datetime import datetime

# Load environment variables
load_dotenv()

print("All dependencies imported successfully.")

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

#2. Key and path validation
if OPENAI_API_KEY:
    print("API key loaded successfully.")
else:
    print("API key not found. Please check your .env file.")

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = BASE_DIR / "outputs" / "reports" / "02_agents_with_tools.md"
METRICS_PATH = BASE_DIR / "outputs" / "metrics" / "notebook2_metrics.json"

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

#Tools Objects 
company_research_tool = CompanyResearchTool()
market_trends_tool = MarketTrendsTool()
competitor_comparison_tool = CompetitorComparisonTool()

# 5. Agents (Same as Notebook 1)
# 5.1 Research agent
# 5.2 Analysis agent
# 5.3 Reporting agent
# 5.4 QA agent

research_agent = Agent(
    role="Market Research Specialist",
    goal="Gather initial information and identify key points about the topic",
    backstory="You have 10 years of experience in doing market research. "
              "You have excellent understanding of finding key points and doing research",
    tools=[company_research_tool, market_trends_tool],
    llm=llm,
    verbose=True,
)

analysis_agent = Agent(
    role="Market Research Specialist",
    goal="Create a structured professional report",
    backstory="You have 7 years of experience in doing market research and finding insights. "
               "Your critical thinking and understanding of market opportunity is very good",
    tools=[market_trends_tool, competitor_comparison_tool],
    llm=llm,
    verbose=True,
)

reporting_agent = Agent(
    role="Enterprise Report Writer",
    goal="Create a structured professional report",
    backstory="You have been writing reports and explaining it like a story. "
               "Your reports provide a very good impression on readers",
    llm=llm,
    verbose=True,
)

qa_agent = Agent(
    role="Quality Review Specialist",
    goal="Review the report for clarity, completeness, and limitations",
    backstory="You have been reviewing market reports for 9 years. "
               "Your reviews and descriptions are accurate.",
    llm=llm,
    verbose=True,
)

# 6. Tasks 
research_task = Task(
    description="""
        Conduct a thorough research about {research_query}.
        Make sure you find any interesting and relevant information given
        the current year is 2026.
    """,
    expected_output="""
        A list with 10 bullet points of the most relevant information about {research_query}
    """,
    agent=research_agent
)

analysis_task = Task(
    description="""
        Analyze the research findings about {research_query} and identify
        key patterns, opportunities, and risks. Focus on turning raw
        information into meaningful insights that support decision-making.
    """,
    expected_output="""
        A structured analysis with clear sections covering key trends,
        opportunities, risks, and any notable patterns found in the research.
    """,
    agent=analysis_agent,
    context=[research_task]
)

reporting_task = Task(
    description="""
        Using the analysis provided, write a professional, well-structured
        report about {research_query}. The report should read clearly,
        flow like a story, and be suitable for presenting to stakeholders.
    """,
    expected_output="""
        A complete, well-formatted report with an introduction, main body
        covering the key insights, and a conclusion summarizing the findings.
    """,
    agent=reporting_agent,
    context=[analysis_task, research_task]
)

qa_task = Task(
    description="""
        Review the final report about {research_query} for clarity,
        completeness, accuracy, and any missing limitations. Suggest
        improvements if needed and confirm whether the report is ready
        for stakeholders.
    """,
    expected_output="""
        A quality review summary highlighting strengths, any gaps or
        limitations found, and a final verdict on whether the report
        is ready to be shared, along with suggested edits if applicable.
    """,
    agent=qa_agent,
    context=[reporting_task]
)

# 7. Create and run Crew

crew = Crew(
    agents=[research_agent, analysis_agent, reporting_agent, qa_agent],
    tasks=[research_task, analysis_task, reporting_task, qa_task],
    verbose=True,
    process=Process.sequential
)

start_time = time.time()


#result = await crew.kickoff_async()
result = __import__("asyncio").run(crew.kickoff_async(inputs={"research_query": research_query}))

end_time = time.time()
execution_time = round(end_time - start_time, 2)

print("Crew execution completed.")
print(f"Execution time: {execution_time} seconds")

#8.  Result saving and printing 

print(result)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    file.write(str(result))

print(f"Report saved at: {REPORT_PATH}")


# 9. Save Metrics

metrics = {
    "notebook_id": "02",
    "notebook_name": "02_agents_with_tools",
    "stage_name": "Notebook 2",
    "architecture": "Agents + Custom Tools",
    "version": "agents_with_custom_tools",

    "research_query": research_query,

    "agents_used": 4,
    "tasks_used": 4,
    "workflow_type": "sequential",

    "llm_used": True,
    "tools_used": True,
    "custom_tools_used": True,
    "builtin_tools_used": False,
    "rag_used": False,
    "memory_used": False,
    "mcp_used": False,
    "real_mcp_server": False,

    "total_tools_available": 3,
    "tool_names": [
        "Company Research Tool",
        "Market Trends Tool",
        "Competitor Comparison Tool"
    ],

    "knowledge_base_used": False,
    "knowledge_sources_count": 0,
    "rag_access_type": "none",

    "mcp_transport": "none",
    "mcp_server_file": "none",

    "execution_time_seconds": execution_time,
    "task_completion": "success",

    "report_path": "outputs/reports/notebook2_tools_report.md",
    "metrics_path": "outputs/metrics/notebook2_metrics.json",

    "main_improvement": "Adds custom tools for company research, market trends, and competitor comparison.",
    "limitation": "Tools are custom/simulated and do not use RAG or MCP.",
    "run_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print(f"Metrics saved at: {METRICS_PATH}")
