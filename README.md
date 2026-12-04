# LangGraph Research Assistant Agent

A stateful, multi-turn **Research Assistant Agent** built in Python with **LangGraph**. Given a research topic or follow-up question, the agent plans targeted searches across live external web sources and a local Markdown knowledge base (`./docs/`), recovers gracefully from transient tool failures, enforces hard iteration caps against infinite cycles, persists multi-turn conversation state per `thread_id`, and synthesizes answers with mandatory source citations.

---

## Architecture Overview

```mermaid
flowchart TD
    Start(["START (User Query + thread_id)"]) --> Planner["planner Node (Gap Analysis & Tool Selection)"]
    Planner -->|"tool_calls requested AND loop_count < max_loops (4)"| Researcher["researcher Node (ToolNode + Error Capture)"]
    Researcher -->|"Append ToolMessages & loop_count + 1"| Planner
    Planner -->|"Evidence sufficient OR loop_count >= max_loops"| Responder["responder Node (Grounded Synthesis + Citations)"]
    Responder --> End(["END (Cited Markdown Report)"])

    subgraph Tools["Bound Research Tools"]
        WebSearch["web_search (Live DuckDuckGo + Offline Fallback)"]
        DocRetrieval["document_retrieval (Local BM25 Search on ./docs/)"]
    end

    subgraph Persistence["Checkpointer"]
        Memory["MemorySaver (State Snapshots by thread_id)"]
    end

    Researcher -.->|"Invoke"| Tools
    Planner -.->|"Read / Write State"| Persistence
    Researcher -.->|"Read / Write State"| Persistence
    Responder -.->|"Read / Write State"| Persistence
```

### Core Capabilities
- **Separated Planning vs. Synthesis (`3` Specialized Nodes):**
  - `planner`: Analyzes conversation state and missing evidence, emitting `web_search` and/or `document_retrieval` tool calls.
  - `researcher`: Wraps LangGraph's `ToolNode(handle_tool_errors=...)` to execute tools, harvest verified source URLs/IDs, increment `loop_count`, and convert runtime exceptions into structured `[TOOL_ERROR]` `ToolMessage` observations.
  - `responder`: Operates without bound tools to guarantee termination, synthesizing gathered evidence into structured prose ending with a `### Sources` citation section.
- **Cycle Protection:** Tracks `loop_count` inside `ResearchState` (`TypedDict`) with a hard cap (`MAX_RESEARCH_LOOPS = 4`, reset at the start of every new user turn) on the conditional edge exiting `planner`.
- **Multi-Turn Persistence:** Uses LangGraph's `MemorySaver` checkpointer keyed by `thread_id` so follow-up questions build on prior research turns without losing context.
- **Self-Healing Error Recovery:** Catches upstream timeouts (`TimeoutError`, `IOError`, etc.) inside `researcher`, feeding actionable recovery guidance back to `planner` so it pivots to healthy tools instead of crashing.
- **Flexible LLM Support:** Supports **OpenAI** (`OPENAI_API_KEY`), **Google Gemini** (`GOOGLE_API_KEY`), and an automatic **deterministic offline fallback** (`DeterministicResearchChatModel`) so `python main.py --demo` can also be verified in air-gapped CI environments prior to API key setup.

---

## Repository Structure

```text
.
├── agent.py                          # LangGraph StateGraph, ResearchState, tools, nodes & MemorySaver
├── main.py                           # Interactive CLI runner, single-query mode & 3-turn --demo suite
├── docs/                             # Sample local Markdown knowledge base searched by document_retrieval
│   ├── agentic_rag_architecture.md   # DOC-001: Agentic RAG latency, accuracy & cycle-guard benchmarks
│   ├── llm_inference_optimization.md # DOC-002: PagedAttention, prefix caching & FP8 KV-cache benchmarks
│   └── enterprise_ai_governance.md   # DOC-003: Citation policy, tool timeout recovery & checkpointers
├── requirements.txt                  # Pinned Python dependencies
├── .env.example                      # Environment variable template
├── README.md                         # Setup, configuration & usage guide
└── WRITEUP.md                        # Technical design decisions & engineering trade-offs
```

---

## Quickstart & Setup

### 1. Create a Virtual Environment & Install Dependencies
Requires **Python 3.10+** (tested on Python 3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add either an OpenAI API key or a Google Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:

```ini
LLM_PROVIDER=auto

# Set either OPENAI_API_KEY or GOOGLE_API_KEY:
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# Or use Google Gemini:
# GOOGLE_API_KEY=AIza...
# GEMINI_MODEL=gemini-2.5-flash

MAX_RESEARCH_LOOPS=4
```

> **Note:** If neither API key is set, the agent automatically falls back to `DeterministicResearchChatModel` so you can immediately verify graph routing, BM25 local retrieval, cycle guards, `MemorySaver` state persistence, and simulated fault recovery offline.

---

## Usage Examples

### 1. Automated 3-Turn Verification Demo (`--demo`)
Runs a complete 3-turn end-to-end test sequence on a persistent `thread_id`:
1. **Turn 1:** Multi-tool research combining `document_retrieval` (`./docs/`) and `web_search` with explicit URL + `DOC-ID` citations.
2. **Turn 2:** Follow-up question verifying multi-turn conversation memory persisted in `MemorySaver`.
3. **Turn 3:** Simulated `web_search` `TimeoutError` (HTTP 504) demonstrating graceful capture via `ToolNode` and automatic planner fallback to `document_retrieval`.

```bash
python main.py --demo
```

### 2. Interactive Multi-Turn CLI Session
Start an interactive terminal session with live execution traces:

```bash
python main.py
```

Available in-session slash commands:
- `/state` — Print live `MemorySaver` checkpoint stats (`persisted_messages`, `turn_loops`, `sources_tracked`, `recovered_error`).
- `/new` — Switch to a fresh `thread_id` to start an isolated research thread.
- `/fail-web` — Toggle simulated `web_search` timeouts interactively to observe live error recovery.
- `exit` / `quit` — Exit the CLI.

### 3. Single-Shot Research Query
Execute a one-off query from the command line:

```bash
python main.py --query "What are the memory and citation accuracy trade-offs between FP8 and INT4 KV-cache quantization?"
```

### 4. Programmatic Python Import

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
