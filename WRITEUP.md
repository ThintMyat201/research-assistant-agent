# Research Assistant Agent - Write-Up

## 1. Graph Architecture

This agent is a loop built with LangGraph (`StateGraph`). It has three nodes: `planner`, `researcher`, and `responder`. It also uses a loop limit and `MemorySaver` to remember past turns.

```mermaid
flowchart LR
    Start(["START"]) --> Planner["planner (picks tools)"]
    Planner -->|"needs tools & loop_count < 4"| Researcher["researcher (runs tools)"]
    Researcher -->|"returns results & loop_count + 1"| Planner
    Planner -->|"ready OR loop_count >= 4"| Responder["responder (writes answer)"]
    Responder --> End(["END"])
```

### How Each Node Works
- **`planner`**: Reads the user's question and chat history. Decides which tool to call next (`web_search` or `document_retrieval`). Does not write the final answer.
- **`researcher`**: Runs the chosen tools through LangGraph's `ToolNode`. Adds `1` to `loop_count`. Saves found URLs and doc IDs. Catches tool errors so the app does not crash.
- **`responder`**: Writes the final Markdown answer. Always ends with a `### Sources` list. It has no tools attached, so it cannot start another loop.

### Shared State (`ResearchState`)
Every node reads and updates one shared `TypedDict`:
- `messages`: Full chat and tool history. Uses `add_messages` so new messages are appended.
- `research_topic`: The current question.
- `loop_count` and `max_loops`: Tracks tool rounds for this turn. Default limit is `4`.
- `gathered_sources`: Unique list of URLs and local doc IDs (`DOC-001` to `DOC-003`).
- `last_error`: The latest tool error in this turn, if one happened.

## 2. Design Decisions

### Splitting `planner` and `responder`
If one node picks tools and writes the final reply, it often stops too early or forgets source links. Splitting them keeps each prompt small and clear.

- **`planner` only appends tool calls.** When it decides enough data is ready, it hands off without adding a draft reply. That keeps the chat history clean.
- **`responder` has no bound tools.** It cannot trigger extra searches by mistake. A small helper (`_build_synthesis_messages`) turns raw `ToolMessage` items into plain text blocks first. This stops errors on providers like Gemini, which reject raw tool responses when no tools are bound.
- **Backup source check.** At the end of `responder`, a regex checks for a `### Sources` heading. If the model forgets it, the code appends the collected sources.

### Loop Limit (`max_loops = 4`)
A loop lets the agent do multi-step research and retry with another tool after an error. Still, it needs a hard stop so it never runs forever.

- `route_after_planner` checks `loop_count >= max_loops` first. When the limit hits `4`, it sends the flow straight to `responder`.
- `planner` resets `loop_count` to `0` whenever the newest message is a `HumanMessage`. Without this reset, Turn 1's count would carry into Turn 2 because `MemorySaver` saves the whole state.

### Using `MemorySaver`
I chose `MemorySaver` to save state by `thread_id`.
- It runs in memory and needs no database setup.
- It keeps separate chats isolated by `thread_id`.
- Because `build_research_graph(checkpointer=...)` takes any LangGraph checkpointer, moving to `SqliteSaver` or `PostgresSaver` later is a one-line swap.

### Handling Tool Errors Safely
Web searches can time out or hit rate limits. I handled this in two ways:
- **Catching errors inside the graph:** `ToolNode(handle_tool_errors=_format_tool_error)` catches crashes like `TimeoutError` or `IOError`. It returns a `ToolMessage` starting with `[TOOL_ERROR]` plus a short tip. Then `planner` sees the error and switches to `document_retrieval` instead of crashing.
- **Offline fallback:** If there is no internet during a normal run, `web_search` falls back to a small local reference list with real docs URLs.

## 3. Trade-Offs

| Part | What I Built | Trade-Off |
| :--- | :--- | :--- |
| **Local search** | Simple Python BM25 + 5-letter word stems on `./docs/*.md`. | Fast (~1 ms) and needs no vector DB. Great for exact IDs like `DOC-002` or `FP8`. Misses words with the same meaning but different spelling. |
| **Chat history** | Keep all messages for each `thread_id` in memory. | Follow-up questions have full context. On very long chats (15+ turns), prompts grow larger and cost more tokens. |
| **Loop order** | One `planner <-> researcher` loop at a time. | Easy to trace and keeps cost low under `max_loops = 4`. Slower on big topics with many separate parts. |
| **Source checks** | Prompt rules plus a regex check for `### Sources`. | Zero extra LLM calls and always prints sources. Does not verify every single sentence against its link. |

## 4. What I Would Improve With More Time

1. **Hybrid search:** Add vector embeddings next to BM25, then combine both scores. This handles both exact keywords and similar meanings.
2. **Disk storage and memory trimming:** Switch `MemorySaver` to `SqliteSaver` or `PostgresSaver` so chats survive restarts. Summarize old messages on long threads to save tokens.
3. **Parallel searches:** Split big questions into sub-questions and run them at the same time using LangGraph's `Send` API.
4. **Automated tests and citation checks:** Add a `pytest` suite and a small eval set. Check that each citation actually backs up the claim next to it.
5. **Streaming and logs:** Stream the final answer token by token so it feels faster. Save latency, loop counts, and errors as structured logs.

## 5. One Challenge I Faced and How I Solved It

A surprising bug showed up while testing Turn 3 in `--demo`. In that test, `web_search` throws a fake `TimeoutError`. The agent should switch to `document_retrieval`.

**The problem:** `planner` called `document_retrieval` and loaded `DOC-003` (`docs/enterprise_ai_governance.md`). That file talks about our error rules and includes the exact word `[TOOL_ERROR]` inside its text. My first error check used `if "[TOOL_ERROR]" in text:`. So it thought the normal document was a second error and skipped it.

**The fix:** I wrote one helper called `_is_error_tool_message(msg)` and used it everywhere. It only marks a message as an error if `msg.status == "error"` or if the text *starts* with `[TOOL_ERROR]`. Real failures are still caught, and documents that only mention `[TOOL_ERROR]` work fine.
