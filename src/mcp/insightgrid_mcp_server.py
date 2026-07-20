"""
InsightGrid AI MCP Server

This file creates a real local MCP server for Notebook 4.

The server exposes research tools through MCP so CrewAI agents can discover
and use them through MCPServerAdapter instead of calling tools directly.

Tools exposed:
1. company_profile
2. market_summary
3. rag_retrieve
4. risk_score
5. recommendation_builder

"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List


# ---------------------------------------------------------
# Project Path Setup
# ---------------------------------------------------------
# This allows this MCP server file to import modules from src/
# even when it is launched as a subprocess by CrewAI.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


#Knowledge base path
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "knowledge_base"
TATA_MOTORS_PROFILE_PATH = KNOWLEDGE_BASE_PATH / "tata_motors_ev.txt"
MAHINDRA_PROFILE_PATH = KNOWLEDGE_BASE_PATH / "mahindra_ev.txt"
INDIAN_EV_MARKET_REPORT_PATH = KNOWLEDGE_BASE_PATH / "indian_ev_market.txt"
EV_POLICY_REPORT_PATH = KNOWLEDGE_BASE_PATH / "ev_policy_summary.txt"

# ---------------------------------------------------------
# MCP Server Import
# ---------------------------------------------------------
from mcp.server.fastmcp import FastMCP


# ---------------------------------------------------------
# Optional: Import Notebook 3 RAG Retriever
# ---------------------------------------------------------
# We try to reuse the same RAG pipeline from Notebook 3.
# If your rag_retriever has a different function name, we will adjust it later.
try:
    from src.rag.rag_retriever import RagRetriever
except Exception as error:
    RagRetriever = None
    RAG_INIT_ERROR = f"RagRetriever class could not be imported. Error: {error}"


# ---------------------------------------------------------
# Create MCP Server
# ---------------------------------------------------------
mcp = FastMCP("InsightGrid AI Research MCP Server")

# ---------------------------------------------------------
# Initialize Notebook 3 RAG Retriever
# ---------------------------------------------------------
rag_retriever = None

if RagRetriever is not None:
    try:
        knowledge_base_path = PROJECT_ROOT / "knowledge_base"
        persist_path = PROJECT_ROOT / "outputs" / "chroma_mcp"

        rag_retriever = RagRetriever(
            collection_name="insightgrid_mcp_knowledge",
            persist_directory=str(persist_path)
        )

        rag_retriever.build_index(
            directory_path=str(knowledge_base_path),
            chunk_size=500,
            chunk_overlap=50
        )

    except Exception as error:
        rag_retriever = None
        RAG_INIT_ERROR = str(error)
else:
    RAG_INIT_ERROR = "RagRetriever class could not be imported."

# ---------------------------------------------------------
# Helper Knowledge Fallback
# ---------------------------------------------------------
def _read_knowledge_base_files() -> str:
    """
    Fallback reader if Notebook 3 RAG retriever import does not work.

    This reads all .txt files from knowledge_base and returns combined text.
    This is not full vector RAG, but it prevents the MCP server from failing.
    """
    knowledge_dir = PROJECT_ROOT / "knowledge_base"

    if not knowledge_dir.exists():
        return "Knowledge base folder not found."

    text_blocks: List[str] = []

    for file_path in knowledge_dir.glob("*.txt"):
        try:
            content = file_path.read_text(encoding="utf-8")
            text_blocks.append(f"\n--- Source: {file_path.name} ---\n{content}")
        except Exception as error:
            text_blocks.append(f"\n--- Source: {file_path.name} ---\nCould not read file: {error}")

    if not text_blocks:
        return "No .txt knowledge files found."

    return "\n".join(text_blocks)


def _simple_keyword_retrieval(query: str, max_chars: int = 2500) -> str:
    """
    Simple fallback retrieval.

    This is used only if the proper Notebook 3 RAG retriever is unavailable.
    It searches knowledge_base text using basic keyword matching.
    """
    combined_text = _read_knowledge_base_files()

    if "Knowledge base folder not found" in combined_text or "No .txt" in combined_text:
        return combined_text

    query_terms = [
        term.lower().strip()
        for term in query.replace(",", " ").replace(".", " ").split()
        if len(term.strip()) > 3
    ]

    chunks = combined_text.split("\n--- Source:")

    scored_chunks = []

    for chunk in chunks:
        chunk_lower = chunk.lower()
        score = sum(1 for term in query_terms if term in chunk_lower)

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    if not scored_chunks:
        return combined_text[:max_chars]

    selected_text = "\n\n".join(chunk for _, chunk in scored_chunks[:3])
    return selected_text[:max_chars]


# ---------------------------------------------------------
# MCP Tool 1: Company Profile
# ---------------------------------------------------------
@mcp.tool()
def company_profile(company_name: str) -> str:
    """
    Return a concise company profile for Tata Motors or Mahindra.

    Use this tool when the agent needs company-level context, EV strategy,
    strengths, risks, and business positioning.
    """
    company = company_name.lower().strip()

   
    filename = None

    if "tata" in company:
        filename = TATA_MOTORS_PROFILE_PATH
    elif "mahindra" in company:
        filename = MAHINDRA_PROFILE_PATH

    if filename and os.path.exists(filename):
        with open(filename, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        return f"""
        No detailed predefined company profile found for {company_name}.
        Provide a general company overview, business segments, strengths, risks, and market position.
        """

# ---------------------------------------------------------
# MCP Tool 2: Market Summary
# ---------------------------------------------------------
@mcp.tool()
def market_summary(market_name: str) -> str:
    """
    Return market summary information from the local knowledge base.

    This tool reads the same Indian EV market and EV policy files used in Notebook 3.
    Use this tool when the agent needs market-level trends, policy context,
    drivers, challenges, and opportunities.
    """

    market_name_clean = market_name.strip()

    market_content = ""
    policy_content = ""

    if os.path.exists(INDIAN_EV_MARKET_REPORT_PATH):
        with open(INDIAN_EV_MARKET_REPORT_PATH, "r", encoding="utf-8") as file:
            market_content = file.read()
    else:
        market_content = "Indian EV market file not found."

    if os.path.exists(EV_POLICY_REPORT_PATH):
        with open(EV_POLICY_REPORT_PATH, "r", encoding="utf-8") as file:
            policy_content = file.read()
    else:
        policy_content = "EV policy summary file not found."

    return f"""
Market Summary Retrieved Through MCP

Requested Market:
{market_name_clean}

Note:
The available local knowledge base is focused on the Indian EV market and EV policy context.

Source File 1:
indian_ev_market.txt

Market Context:
{market_content}

---

Source File 2:
ev_policy_summary.txt

Policy Context:
{policy_content}
"""


# ---------------------------------------------------------
# MCP Tool 3: RAG Retrieve
# ---------------------------------------------------------
@mcp.tool()
def rag_retrieve(query: str) -> str:
    """
    Retrieve relevant context from the project knowledge base.

    This MCP tool reuses the Notebook 3 RagRetriever class.
    If the RAG retriever cannot be initialized, it uses a fallback
    keyword retrieval over knowledge_base .txt files.
    """

    if rag_retriever is not None:
        try:
            results = rag_retriever.retrieve(query=query, top_k=5)

            if not results:
                return f"No relevant information found for query: {query}"

            formatted_results = []

            for index, chunk in enumerate(results, start=1):
                source = chunk.metadata.get("source", "unknown")
                score = chunk.score

                formatted_results.append(
                    f"""
Retrieved Chunk {index}
Source: {source}
Score: {score}

Content:
{chunk.content}
"""
                )

            return "\n\n---\n\n".join(formatted_results)

        except Exception as error:
            fallback_result = _simple_keyword_retrieval(query)

            return f"""
Notebook 3 RagRetriever was initialized but failed during retrieval.

Error:
{error}

Fallback retrieval result:
{fallback_result}
"""

    fallback_result = _simple_keyword_retrieval(query)

    return f"""
Notebook 3 RagRetriever was not available.

Reason:
{RAG_INIT_ERROR}

Fallback retrieval result:
{fallback_result}
"""


# ---------------------------------------------------------
# MCP Tool 4: Risk Score
# ---------------------------------------------------------
@mcp.tool()
def risk_score(risk_text: str) -> str:
    """
    Score a risk description as Low, Medium, or High.

    Use this tool when the agent needs to evaluate strategic or market risks.
    """
    text = risk_text.lower()

    high_keywords = [
        "supply chain",
        "battery dependency",
        "regulatory uncertainty",
        "high competition",
        "execution risk",
        "capital intensive",
        "charging infrastructure",
    ]

    medium_keywords = [
        "pricing pressure",
        "adoption",
        "portfolio",
        "technology",
        "affordability",
        "market uncertainty",
    ]

    high_score = sum(1 for word in high_keywords if word in text)
    medium_score = sum(1 for word in medium_keywords if word in text)

    if high_score >= 2:
        level = "High"
        explanation = "The risk has multiple enterprise-level impact factors."
    elif high_score == 1 or medium_score >= 2:
        level = "Medium"
        explanation = "The risk may affect execution, adoption, or competitiveness."
    else:
        level = "Low"
        explanation = "The risk appears manageable based on the provided description."

    return f"""
Risk Level: {level}

Reason:
{explanation}

Risk Text Analyzed:
{risk_text}
"""


# ---------------------------------------------------------
# MCP Tool 5: Recommendation Builder
# ---------------------------------------------------------
@mcp.tool()
def recommendation_builder(insights: str) -> str:
    """
    Convert business insights into strategic recommendations.

    Use this tool when the agent needs concise recommendations for the final report.
    """
    return f"""
Strategic Recommendations:

1. Strengthen EV Ecosystem Partnerships
Companies should build or expand partnerships around charging, battery supply,
software, and after-sales service.

2. Focus on Segment-Specific EV Positioning
Tata Motors should continue strengthening its early EV leadership, while Mahindra
should focus on electric SUVs and utility-focused EV segments.

3. Improve Affordability and Ownership Experience
Pricing, financing, range confidence, and charging convenience should be treated
as key adoption drivers.

4. Monitor Competitive Pressure
Both companies should track domestic and global EV competitors, especially in
pricing, battery performance, and model launches.

5. Use Knowledge-Grounded Decision Making
Strategic decisions should combine market signals, company capabilities,
policy trends, and retrieved knowledge from trusted internal sources.

Input Insights:
{insights}
"""


# ---------------------------------------------------------
# Server Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":
    # STDIO transport is used so CrewAI MCPServerAdapter can launch this
    # file as a local MCP server subprocess.
    mcp.run(transport="stdio")