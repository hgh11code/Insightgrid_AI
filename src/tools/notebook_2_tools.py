# Tool creation
from crewai.tools import BaseTool

# Data validation for tool inputs
from pydantic import BaseModel, Field

# ==============================
# Define Custom Tools
# ==============================

class CompanyResearchInput(BaseModel):
    company_name: str = Field(..., description="Name of the company to research")


class CompanyResearchTool(BaseTool):
    name: str = "Company Research Tool"
    description: str = (
        "Provides basic enterprise research information about a company, "
        "including business overview, EV strategy, strengths, and risks."
    )
    args_schema: type[BaseModel] = CompanyResearchInput

    def _run(self, company_name: str) -> str:
        company = company_name.lower()

        if "tata" in company:
            return """
            Tata Motors is one of India's leading automobile manufacturers and has a strong position
            in the Indian electric vehicle market. The company benefits from brand trust, early EV
            adoption, a growing passenger EV portfolio, and support from the broader Tata ecosystem,
            including Tata Power for charging and Tata Chemicals for battery-related initiatives.
            Key strengths include market presence, distribution network, and ecosystem integration.
            Key risks include increasing competition, battery cost pressure, and dependency on charging infrastructure growth.
            """

        elif "mahindra" in company:
            return """
            Mahindra is a major Indian automobile manufacturer with strong experience in SUVs,
            commercial vehicles, and utility vehicles. In the EV market, Mahindra is focusing on
            electric SUVs and future mobility platforms. The company has brand strength in rugged
            and utility-focused vehicles. Key strengths include SUV expertise, domestic market understanding,
            and manufacturing experience. Key risks include slower EV portfolio expansion compared to early leaders,
            competitive pressure, and execution challenges in scaling EV adoption.
            """

        else:
            return f"""
            No detailed predefined company profile found for {company_name}.
            Provide a general company overview, business segments, strengths, risks, and market position.
            """


class MarketTrendsInput(BaseModel):
    market_name: str = Field(..., description="Name of the market or industry to analyze")


class MarketTrendsTool(BaseTool):
    name: str = "Market Trends Tool"
    description: str = (
        "Provides key market trends for a selected industry or market."
    )
    args_schema: type[BaseModel] = MarketTrendsInput

    def _run(self, market_name: str) -> str:
        return """
        Key trends in the Indian EV market include rising consumer interest in electric mobility,
        government policy support, expansion of charging infrastructure, increasing competition among
        domestic and global automakers, battery cost reduction efforts, and growing focus on local
        manufacturing. Important challenges include range anxiety, charging availability, battery supply
        chain dependency, affordability, and competition from hybrid and traditional vehicles.
        """


class CompetitorComparisonInput(BaseModel):
    company_a: str = Field(..., description="First company name")
    company_b: str = Field(..., description="Second company name")


class CompetitorComparisonTool(BaseTool):
    name: str = "Competitor Comparison Tool"
    description: str = (
        "Compares two companies based on market position, strengths, risks, and strategic opportunities."
    )
    args_schema: type[BaseModel] = CompetitorComparisonInput

    def _run(self, company_a: str, company_b: str) -> str:
        return f"""
        Competitive comparison between {company_a} and {company_b}:

        1. Market Position:
        Tata Motors currently has stronger visibility in India's passenger EV market, while Mahindra
        has strong brand recognition in SUVs and utility vehicles.

        2. Strengths:
        Tata Motors benefits from early EV movement, broader Tata group ecosystem, charging support,
        and an expanding EV product portfolio. Mahindra benefits from SUV expertise, manufacturing
        knowledge, and strong domestic customer understanding.

        3. Risks:
        Tata Motors faces pressure to maintain leadership as competition increases. Mahindra faces
        execution risk in scaling its EV portfolio and catching up in passenger EV adoption.

        4. Opportunities:
        Tata can strengthen its ecosystem-led EV leadership, while Mahindra can capture demand in
        electric SUVs and utility-focused EV segments.
        """


# Create tool objects
company_research_tool = CompanyResearchTool()
market_trends_tool = MarketTrendsTool()
competitor_comparison_tool = CompetitorComparisonTool()

print("Custom tools created successfully.")