# Enterprise AI Agent Governance, Sandboxing & Error Recovery

- **Document ID:** DOC-003
- **Category:** Reliability & Security Policy
- **Last Updated:** 2026-11-22
- **Author:** AI Reliability & Governance Council

## 1. Source Grounding & Citation Policy

Research agents must back factual claims with retrieved tool outputs. Every final response from the `responder` node must end with a `Sources` section listing:

1. **External Web Sources:** Full URLs (`https://...`) returned by `web_search`.
2. **Internal Knowledge Base Documents:** Document IDs and relative paths (for example, `DOC-001` / `docs/agentic_rag_architecture.md`) returned by `document_retrieval`.

When neither web search nor local docs cover a claim, the agent should state what is missing instead of guessing or inventing links.

## 2. Tool Timeout & Graceful Degradation Protocol

External tools like `web_search` rely on third-party endpoints that occasionally fail with `TimeoutError`, `ConnectionError`, or HTTP 5xx errors. Production LangGraph workflows should handle these failures without crashing:

- **Structured Error Capture:** Tool nodes (`ToolNode` or custom `researcher` wrappers) must catch runtime exceptions and return a `ToolMessage` prefixed with `[TOOL_ERROR]` that includes the exception type and recovery hint.
- **Cross-Tool Fallback:** When `planner` sees a `[TOOL_ERROR]` from `web_search`, it should stop retrying the broken endpoint and fall back to `document_retrieval` (`./docs/`) or answer from existing state.
- **Clear Disclosure:** When a fallback path is used, `responder` should briefly note that live web search was unavailable and cite the local documents used instead.

## 3. Cycle Breakers & Resource Guardrails

Unbounded agent loops waste tokens and stall requests when upstream APIs return partial data:

- **Hard Iteration Cap:** Every graph must track `loop_count` in its `TypedDict` state and enforce `max_loops <= 4` on the conditional edge after `planner`.
- **Per-Turn Reset:** `loop_count` must reset to `0` on each new `HumanMessage` turn so later questions in the same session still get a full research budget.

## 4. State Persistence & Auditability

Multi-turn sessions isolate user state via a `thread_id` passed in `config={"configurable": {"thread_id": ...}}`:

- **Local CLI & Tests:** LangGraph's in-memory `MemorySaver` checkpointer is suitable for single-process CLI sessions, integration demos, and ephemeral workers.
- **Multi-Worker Services:** Deployed services should swap `MemorySaver` for `PostgresSaver` (`langgraph-checkpoint-postgres`) or `SqliteSaver` (`langgraph-checkpoint-sqlite`) without changing node or edge code.
