#notebook_03_tasks.py
from crewai import Agent, Task, Crew, Process, LLM

#Tasks

# create_planning_task()
# create_market_research_task()
# create_company_intelligence_task()
# create_rag_retrieval_task()
# create_analysis_task()
# create_report_task()
# create_compliance_task()


def create_planning_task(agent):
    """
    Task for the Research Planner Agent.
    Produces a structured research plan that later tasks (market research,
    company intelligence, RAG retrieval, analysis, reporting) will follow.
    """
    return Task(
        description=(
            "Create a detailed research plan for the following competitive "
            "intelligence request: {query}\n\n"
            "The plan must break down the research into five clear areas:\n"
            "1. Company overview (business model, scale, market position)\n"
            "2. Market trends (market dynamics, growth drivers, policy)\n"
            "3. Strengths (competitive advantages for each company)\n"
            "4. Risks (competitive, regulatory, operational)\n"
            "5. Recommendations (strategic opportunities and actions)\n\n"
            "For each area, specify what should be researched and via which "
            "tool/source (e.g. company data tools, RAG knowledge base, public "
            "market data)."
        ),
        expected_output=(
            "A structured research plan in clear sections, one for each of the five "
            "areas above. Each section should list 3-5 specific research points or "
            "questions to be answered, plus a note on the recommended source/tool "
            "type for that section. Output should be formatted as markdown with "
            "headers for each section."
        ),
        agent=agent,
    )


def create_market_research_task(agent, context):
    """
    Task for the Market Research Agent.
    Gathers information on the companies/market in the research request
    based on the research plan produced by the Research Planner Agent.
    """
    return Task(
        description=(
            "Gather information for the following competitive intelligence "
            "request: {query}\n\n"
            "Collect data on company overview, market trends, strengths, risks, "
            "and recommendations, following the research plan and using the "
            "tools/sources it recommends."
        ),
        expected_output=(
            "A comprehensive collection of research findings organized according to "
            "the sections outlined in the research plan. Each section should include "
            "key data points, insights, and references to sources or tools used."
        ),
        agent=agent,
        context=context,
    )


def create_company_intelligence_task(agent, context):
    """
    Task for the Company Intelligence Agent.
    Analyzes the gathered information to provide insights on the companies
    named in the research request.
    """
    return Task(
        description=(
            "For the following competitive intelligence request: {query}\n\n"
            "Analyze the gathered information on the companies involved. "
            "Identify key insights, strengths, risks, and strategic opportunities "
            "for each company."
        ),
        expected_output=(
            "A detailed analysis report highlighting the strengths, risks, and "
            "strategic opportunities for each company covered in the request. "
            "The report should be structured with clear sections for each company."
        ),
        agent=agent,
        context=context,
    )


def create_rag_retrieval_task(agent, context):
    """
    Task for the RAG Retrieval Agent.
    Retrieves relevant information from the internal knowledge base to
    support the analysis of the companies/market named in the request.
    """
    return Task(
        description=(
            "For the following competitive intelligence request: {query}\n\n"
            "Retrieve relevant information from the internal knowledge base to "
            "support the analysis. Focus on company profiles, market trends, "
            "and risk assessments."
        ),
        expected_output=(
            "A collection of relevant documents, data points, and insights retrieved "
            "from the internal knowledge base. The output should be organized "
            "according to the sections outlined in the research plan."
        ),
        agent=agent,
        context=context,
    )


def create_analysis_task(agent, context):
    """
    Task for the Analysis Agent.
    Synthesizes the research findings and RAG retrieval results to produce
    a comprehensive analysis of the companies/market named in the request.
    """
    return Task(
        description=(
            "For the following competitive intelligence request: {query}\n\n"
            "Synthesize the research findings and RAG retrieval results to "
            "produce a comprehensive analysis. Identify key trends, "
            "opportunities, and risks."
        ),
        expected_output=(
            "A structured analysis report that combines insights from the research "
            "findings and RAG retrieval results. The report should highlight key "
            "trends, opportunities, and risks for each company covered in the request."
        ),
        agent=agent,
        context=context,
    )


def create_report_task(agent, context):
    """
    Task for the Reporting Agent.
    Compiles the analysis into a professional report format.
    """
    return Task(
        description=(
            "For the following competitive intelligence request: {query}\n\n"
            "Compile the analysis into a professional report format. Ensure "
            "that the report is clear, concise, and well-structured."
        ),
        expected_output=(
            "A comprehensive report that presents the analysis in a professional "
            "format. The report should include an executive summary, detailed "
            "sections for each company covered, and clear recommendations."
        ),
        agent=agent,
        context=context,
    )


def create_compliance_task(agent, context):
    """
    Task for the Compliance Agent.
    Reviews the research plan for legal/ethical issues before
    downstream research tasks act on it.
    """
    return Task(
        description=(
            "For the following competitive intelligence request: {query}\n\n"
            "Review the research plan. Check that all proposed research methods "
            "and data sources rely only on publicly available information (e.g. "
            "published sales data, official press releases, news coverage, "
            "government policy documents) and do not involve any confidential, "
            "proprietary, or improperly obtained information. Flag any part of "
            "the plan that could raise legal, ethical, or fair-competition "
            "concerns, and confirm whether the plan is approved to proceed "
            "as-is or needs modification."
        ),
        expected_output=(
            "A compliance review with two parts: (1) a clear APPROVED or "
            "NEEDS REVISION verdict, and (2) a short list of any specific concerns "
            "or required changes, if any. If fully approved, state that explicitly "
            "and note there are no blocking issues."
        ),
        agent=agent,
        context=context,
    )