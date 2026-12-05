# LangGraph Research Assistant Agent

A multi-turn research assistant built in Python with LangGraph. Given a question, the agent plans searches across live web results and a local Markdown knowledge base (`./docs/`), handles tool timeouts without crashing, caps research loops to avoid infinite cycles, keeps conversation state per `thread_id`, and returns answers with source citations.

## Architecture

```mermaid
flowchart TD
    Start(["START (User Query + thread_id)"]) --> Planner["planner (Gap Check & Tool Selection)"]
    Planner -->|"tool_calls requested AND loop_count < max_loops (4)"| Researcher["researcher (ToolNode + Error Capture)"]
    Researcher -->|"Append ToolMessages & loop_count + 1"| Planner
    Planner -->|"Enough evidence OR loop_count >= max_loops"| Responder["responder (Synthesis + Citations)"]
    Responder --> End(["END (Cited Markdown Answer)"])

    subgraph Tools["Tools"]
        WebSearch["web_search (DuckDuckGo + Offline Fallback)"]
        DocRetrieval["document_retrieval (BM25 over ./docs/)"]
    end

    subgraph Persistence["Checkpointer"]
        Memory["MemorySaver (State by thread_id)"]
    end

    Researcher -.->|"Call"| Tools
    Planner -.->|"Read / Write"| Persistence
    Researcher -.->|"Read / Write"| Persistence
    Responder -.->|"Read / Write"| Persistence
```

### Key Features
- **Three-node LangGraph workflow:**
  - `planner`: Reviews conversation history and decides whether to call `web_search`, `document_retrieval`, or move to synthesis.
  - `researcher`: Runs tools via `ToolNode(handle_tool_errors=...)`, collects source URLs and document IDs, increments `loop_count`, and turns tool exceptions into `[TOOL_ERROR]` `ToolMessage` entries.
  - `responder`: Runs without bound tools so it cannot trigger extra loops, producing a structured answer ending with a `### Sources` list.
- **Cycle guard:** Tracks `loop_count` in `ResearchState` (`TypedDict`) with a hard limit (`MAX_RESEARCH_LOOPS = 4`, reset at the start of each user turn).
- **Multi-turn memory:** Uses LangGraph's `MemorySaver` checkpointer keyed by `thread_id` so follow-up questions can build on earlier turns.
- **Tool error recovery:** Catches runtime errors (`TimeoutError`, `IOError`) inside `researcher` and returns them to `planner`, allowing it to fall back to the other tool instead of crashing.
- **Provider support:** Works with OpenAI (`OPENAI_API_KEY`), Google Gemini (`GOOGLE_API_KEY`), or a local fallback model (`DeterministicResearchChatModel`) when no API key is configured.

## Project Layout

```text
.
├── agent.py                          # Graph state, tools, nodes, routing, and checkpointer
├── main.py                           # Interactive CLI, single-query flag, and 3-turn demo
├── docs/                             # Sample Markdown files searched by document_retrieval
│   ├── agentic_rag_architecture.md   # DOC-001: Agentic RAG latency, accuracy, and loop caps
│   ├── llm_inference_optimization.md # DOC-002: PagedAttention, prefix caching, and FP8 KV-cache
│   └── enterprise_ai_governance.md   # DOC-003: Citation rules, timeout recovery, and checkpointers
├── requirements.txt                  # Pinned dependencies
├── .env.example                      # API key and config template
├── README.md                         # Setup and usage guide
└── WRITEUP.md                        # Architecture notes, design choices, and trade-offs
```

## Setup

### 1. Create a virtual environment and install packages
Requires Python 3.10+ (tested with Python 3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and add an OpenAI or Google Gemini API key:

```bash
cp .env.example .env
```

```ini
LLM_PROVIDER=auto

# Set OPENAI_API_KEY or GOOGLE_API_KEY:
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# Or Google Gemini:
# GOOGLE_API_KEY=AIza...
# GEMINI_MODEL=gemini-2.5-flash

MAX_RESEARCH_LOOPS=4
```

If neither key is set, the agent falls back to `DeterministicResearchChatModel` so you can still test the graph routing, local BM25 search, cycle cap, `MemorySaver` state, and fault recovery offline.

## Usage

### 1. Automated 3-turn demo (`--demo`)
Runs a 3-turn sequence on a shared `thread_id`:
1. **Turn 1:** Multi-tool research (`document_retrieval` + `web_search`) with URL and `DOC-ID` citations.
2. **Turn 2:** Follow-up question testing multi-turn state stored in `MemorySaver`.
3. **Turn 3:** Simulated `web_search` `TimeoutError` (HTTP 504) showing error capture in `ToolNode` and fallback to `document_retrieval`.

```bash
python main.py --demo
```

### 2. Interactive CLI
Start an interactive multi-turn session:

```bash
python main.py
```

In-session commands (type any normal text to ask a research question):
- `/help`: List available commands.
- `/sources`: Print all URLs and document IDs collected in the current thread.
- `/history`: Show prior user questions and summarized assistant replies in the current thread.
- `/state`: Print `MemorySaver` checkpoint counters (`persisted_messages`, `turn_loops`, `sources_tracked`, `recovered_error`).
- `/new`: Start a new `thread_id`.
- `/fail-web`: Toggle simulated `web_search` timeouts to test fallback behavior live.
- `exit` / `quit`: Quit the CLI.

### 3. Single query
Run one question and exit:

```bash
python main.py --query "What are the memory and citation accuracy trade-offs between FP8 and INT4 KV-cache quantization?"
```

### 4. Python API

```python
from agent import research_agent, run_research_turn

state = run_research_turn(
    "Summarize our internal Agentic RAG latency benchmarks and governance guardrails.",
    thread_id="session-42",
    graph=research_agent,
    verbose=True,
)
print(state["messages"][-1].content)
```
