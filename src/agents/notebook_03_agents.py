#notebook_03_agents.py
from crewai import LLM, Agent
from src.tools.notebook_03_tools import CompanyProfileTool, CompanySignalTool, RiskScoringTool, RecommendationBuilderTool
from src.rag import build_rag_tool

llm = LLM(model="gpt-4o-mini", temperature=0.3)

research_planner_agent = Agent(
    role="Research planner agent",
    goal="Create a comprehensive research plan that outlines the steps,"
      "tools, and resources needed to gather information on company overview, market trends, strengths, risks, and recommendations.",
    backstory="You have extensive experience in market research and strategic planning."
      " You are skilled at identifying key areas of research and organizing them into a coherent plan.",
    llm=llm,
    verbose=True
)

market_research_agent = Agent(
    role="Market research agent",
    goal="Collect data on company overview, market trends, strengths, risks, and recommendations.",
    backstory="You have extensive experience in market research and data analysis."
      " You are adept at collecting and synthesizing information from various sources.",
    tools=[CompanyProfileTool(), CompanySignalTool(), RiskScoringTool(), RecommendationBuilderTool()],
    llm=llm,
    verbose=True
)

compliance_agent = Agent(
    role="Compliance agent",
    goal="Verify that the research plan and data collection methods adhere to legal and ethical standards.",
    backstory="You have a strong background in legal compliance and ethics."
      " You are experienced in identifying and mitigating potential compliance risks.",
    llm=llm,
    verbose=True
)


rag_tool = build_rag_tool("knowledge_base")
rag_knowledge_agent = Agent(
    role="RAG knowledge agent",
    goal="Assist the research and analysis process by providing context, background information, and insights.",
    backstory="You have a deep understanding of the Indian EV market and the competitive landscape."
      " You are skilled at synthesizing information and providing actionable insights.",
    llm=llm,
    tools=[rag_tool],
    verbose=True
)

strategy_agent = Agent(
    role="Strategy agent",
    goal="Analyze the research findings and provide strategic recommendations for Tata Motors and Mahindra in the Indian EV market.",
    backstory="You have extensive experience in strategic planning and market analysis."
        " You are skilled at identifying opportunities and risks and providing actionable recommendations.",
    llm=llm,
    verbose=True
)

reporting_agent = Agent(
    role="Reporting agent",
    goal="Create a structured and professional report that presents the research findings and strategic recommendations clearly and concisely.",
    backstory="You have extensive experience in report writing and communication."
        " You are skilled at presenting complex information in a clear and engaging manner.",
    llm=llm,
    verbose=True
)




