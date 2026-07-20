# InsightGrid AI

**A CrewAI-based multi-agent research and decision-support system**, built as an incremental learning project — starting from a simple sequential agent crew and growing step-by-step into a tool-using, RAG-powered, MCP-secured enterprise-style research pipeline.

Instead of asking one LLM to research, analyze, verify, and report all at once, InsightGrid AI splits the work across specialized agents with their own roles and goals — closer to how a real research team operates.

---

## Why this project exists

This is a hands-on learning project for understanding multi-agent AI systems with [CrewAI](https://github.com/joaomdmoura/crewAI), built in four progressive stages rather than one big system. Each notebook adds one new capability on top of the last, so it's easy to see exactly what each piece contributes.

## The four stages

| Notebook | Adds | What it demonstrates |
|---|---|---|
| **1 — Foundation** | Agents, Tasks, Crew, sequential process | Basic agent collaboration: Research → Analysis → Reporting → QA |
| **2 — Tools** | Web search, file reading, metric calculation, formatting tools | Agents can act on the real world, not just reason from model knowledge |
| **3 — Agentic RAG** | Retrieval-Augmented Generation over a knowledge base | Agents retrieve and cite real evidence instead of relying on memory/assumptions |
| **4 — MCP + Security** | Model Context Protocol, role-based tool access, token validation | Simulates enterprise-grade secure tool access (junior vs. senior agent permissions) |

A shared final dashboard compares all four versions across metrics like number of agents, tool usage, RAG usage, security, execution time, and report quality — to make the step-by-step improvement visible.

## The use case

Every notebook runs the same research query, so improvements are easy to compare side-by-side:

```python
research_query = """
Prepare a competitive intelligence report on Tata Motors and Mahindra 
in the Indian EV market. Include company overview, market trends, 
strengths, risks, and recommendations.
"""
```

## Project structure


insightgrid-ai/
├── dashboard/                  # Final cross-notebook comparison dashboard
├── knowledge_base/             # Source documents used for RAG retrieval
│   ├── ev_policy_summary.txt
│   ├── indian_ev_market.txt
│   ├── mahindra_ev.txt
│   └── tata_motors_ev.txt
├── notebooks/
│   ├── 01_basic_agents_task_crewAI.ipynb
│   ├── 02_agents_with_tools.py
│   ├── 03_agents_with_rag.py
│   └── 04_agents_with_mcp.py
├── outputs/
│   ├── chroma_mcp/              # Chroma vector store persistence (generated, gitignored)
│   ├── reports/                 # Generated markdown reports per run (gitignored)
│   └── metrics/                 # JSON metrics captured per run (gitignored)
├── src/
│   ├── agents/                  # Agent definitions (role, goal, backstory, tools)
│   ├── config/                  # Settings and configuration (e.g. settings.py)
│   ├── mcp/                     # MCP server so CrewAI can discover tools
│   ├── rag/                     # document_loader.py, text_splitter.py, vector_store.py, rag_retriever.py
│   ├── tasks/                   # Task definitions (description, expected_output, context)
│   ├── tools/                   # Custom CrewAI tools used by agents
│   ├── utils/                   # Shared helpers (e.g. output_saver.py)
│   └── __init__.py
├── pyproject.toml
├── requirements.txt
├── .env                         # API keys (gitignored — not pushed)
├── .gitignore
└── README.md



## Getting started

### Prerequisites
- Python 3.10+
- An OpenAI API key (or another LLM provider supported by CrewAI)

### Setup

```bash
git clone https://github.com/<your-username>/insightgrid-ai.git
cd insightgrid-ai

python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Create a `.env` file in the project root with your API key:

```
OPENAI_API_KEY=your-key-here
```

### Running a notebook

```bash
python  notebooks/03_agents_with_rag.py
```

Each run saves:
- A markdown report to `outputs/reports/`
- A metrics JSON to `outputs/metrics/`, used for the cross-notebook comparison later

## Tech stack

- [CrewAI](https://github.com/joaomdmoura/crewAI) — multi-agent orchestration
- OpenAI (`gpt-4o-mini`) — underlying LLM
- Python-dotenv — environment/config management
- (Notebook 3+) A vector store / RAG pipeline for knowledge retrieval
- (Notebook 4) MCP for secure, permissioned tool access

