# Technical Write-Up: LangGraph Research Assistant

## 1. Graph Architecture

The agent runs as a bounded state graph (`StateGraph(ResearchState)`) with three nodes (`planner`, `researcher`, and `responder`), a conditional loop guard, and a thread-scoped `MemorySaver` checkpointer.

```mermaid
flowchart LR
    Start(["START"]) --> Planner["planner (Tool-Bound LLM)"]
    Planner -->|"tool_calls present & loop_count < 4"| Researcher["researcher (ToolNode + Error Handler)"]
    Researcher -->|"ToolMessages + loop_count += 1"| Planner
    Planner -->|"No tool_calls OR loop_count >= 4"| Responder["responder (Tool-Free Synthesizer)"]
    Responder --> End(["END"])
```

### State Definition (`ResearchState`)
Each step reads and updates a `TypedDict` state:
- `messages: Annotated[list[BaseMessage], add_messages]`: Conversation and tool history (`HumanMessage`, `AIMessage`, `ToolMessage`) accumulated across turns.
- `research_topic: str`: The active user question for the current turn.
- `loop_count: int` and `max_loops: int`: Tool-call iteration counter and hard per-turn cap (`MAX_RESEARCH_LOOPS = 4`).
- `gathered_sources: list[str]`: Deduplicated list of URLs and local document IDs (`DOC-001` through `DOC-003`) seen during the session.
- `last_error: Optional[str]`: Most recent caught tool error in the active turn, used for trace visibility.

## 2. Key Design Decisions

### 2.1 Separating Planning (`planner`) from Synthesis (`responder`)
Putting tool selection and final answer writing inside one ReAct node often leads to early answers before all sub-questions are checked, dropped URLs when tool outputs grow long, or extra tool calls mid-summary.

Splitting the two steps keeps each prompt narrow:
1. **`planner` (tool-bound):** Calls `llm.bind_tools([web_search, document_retrieval])` to check what evidence is still missing and react to any `[TOOL_ERROR]` messages. `planner` only writes an `AIMessage` to `state["messages"]` when `tool_calls` are present; once it has enough data, it returns without adding a draft message so `responder` writes the turn's single assistant reply.
2. **`responder` (no bound tools):** Calls the base model without tools bound, so it cannot start another tool loop. `_build_synthesis_messages()` converts `ToolMessage` history into plain chat blocks before calling the model. That avoids provider validation errors (for example, Gemini rejecting `ToolMessage` inputs when no tool declarations are bound, or OpenAI rejecting unanswered `tool_calls`). A regex check at the end of `responder` appends a `### Sources` block from `gathered_sources` if the model forgot to include one.

### 2.2 Cycle Guard and Per-Turn Counter Reset
Cyclic tool graphs need a hard stop so bad queries or flaky APIs cannot loop forever:
- **Conditional edge limit:** `route_after_planner` checks `loop_count >= max_loops` (`4`) before checking `tool_calls` and routes straight to `responder` once the cap is reached. `planner` also skips calling the tool-bound model when `loop_count >= max_loops` so no unanswered `AIMessage(tool_calls)` is left in state.
- **Per-turn reset:** Because `MemorySaver` keeps all state fields across turns on the same `thread_id`, `loop_count` from Turn 1 would otherwise carry over into Turn 2. `planner` checks `isinstance(messages[-1], HumanMessage)` to detect a new user turn and resets `loop_count = 0` automatically, even if a caller runs `graph.invoke({"messages": [...]})` directly.

### 2.3 Checkpointer Choice (`MemorySaver`)
The compiled graph uses `MemorySaver` with `config={"configurable": {"thread_id": ...}}`.
- **Why `MemorySaver` fits this scope:** It needs no external database process, isolates concurrent `thread_id` sessions in memory, and lets `graph.get_state(config)` inspect persisted history directly in the CLI and `--demo` checks.
- **Path to multi-worker serving:** Because `build_research_graph(checkpointer=...)` accepts any `BaseCheckpointSaver`, moving to persistent storage across restarts or multiple processes only requires passing `SqliteSaver` or `PostgresSaver` without changing node or routing code.

### 2.4 Graceful Error Handling
External search calls fail in practice due to timeouts, rate limits, or DNS issues. Error handling works at two levels:
1. **Graph-level recovery (`ToolNode(handle_tool_errors=_format_tool_error)`):** Uncaught tool exceptions (`TimeoutError`, `IOError`) are caught inside `researcher` and returned as a `ToolMessage(status="error")` starting with `[TOOL_ERROR]` and a short recovery hint. Control loops back to `planner`, which sees the error and switches to `document_retrieval` (or answers from existing context) instead of crashing or repeating the broken call.
2. **Offline search fallback:** When outbound network access is unavailable during normal runs, `web_search` falls back to a small BM25-ranked reference list with real documentation URLs so local development and CI tests still exercise the full graph.

## 3. Engineering Trade-Offs

| Area | Current Choice | Trade-Off & Next Step at Scale |
| :--- | :--- | :--- |
| **Local retrieval** | Pure-Python **BM25 + 5-char prefix stems** over `##` sections in `./docs/*.md`. | Fast (~1 ms), zero external infra, and strong on exact IDs/flags (`DOC-002`, `FP8`). Misses pure synonym paraphrases; for thousands of docs, combine BM25 with dense embeddings and Reciprocal Rank Fusion (RRF). |
| **Thread history** | Keep full `add_messages` list per `thread_id` in `MemorySaver`. | Preserves exact multi-turn context for follow-ups, but prompt tokens grow with every turn. On long sessions (15+ turns), add `trim_messages` or a rolling summary node once context passes ~16k tokens. |
| **Execution topology** | Single `planner <-> researcher` loop (executing tool batches per step). | Easy to trace and keeps token spend predictable under `max_loops = 4`. Broad research reports with independent sub-questions could fan out parallel worker subgraphs via LangGraph's `Send` API. |
| **Citation checks** | System prompt instructions plus a post-generation `### Sources` check in `responder`. | Adds zero extra model calls and guarantees source links appear at the end, but does not verify claim-by-claim entailment. High-stakes deployments could add a lightweight verification pass to check each inline citation against its passage. |
