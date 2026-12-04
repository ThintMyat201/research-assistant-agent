# Agentic RAG & Stateful Orchestration Benchmarks

- **Document ID:** DOC-001
- **Category:** AI Systems Engineering
- **Last Updated:** 2026-11-15
- **Author:** Applied Research Engineering Team

## 1. Executive Summary

Single-pass Retrieval-Augmented Generation (RAG) pipelines often miss multi-hop technical questions when the initial query lacks internal terminology or needs both local docs and live web sources. Our internal benchmark compares single-pass dense RAG against a cycle-bounded `planner -> researcher -> responder` graph built with LangGraph.

Across 400 multi-hop engineering questions, separating query planning from final synthesis raised answer completeness from **68.4% to 89.7%** and cut unsupported claims from **11.2% to 2.1%**.

## 2. Retrieval & Latency Benchmarks

We tested three retrieval setups across our technical corpus:

1. **Dense-Only Embeddings (`text-embedding-3-small`):**
   - Recall@5: 76.2%
   - Median Retrieval Latency (p50): 42 ms
   - Weakness: Often misses exact error codes, config flags, and document IDs (`DOC-003`, `HTTP 504`).
2. **Lexical BM25 Section Retrieval:**
   - Recall@5: 81.5%
   - Median Retrieval Latency (p50): 6 ms
   - Strength: Needs no external vector database and matches exact technical identifiers reliably.
3. **Hybrid Agentic Retrieval (BM25 Local Docs + Live Web Search):**
   - Multi-hop Answer Accuracy: 89.7%
   - End-to-End Turn Latency (p50): 2.8 s (1 research loop), 4.9 s (2 research loops)
   - Citation Precision: 96.4% when final writing is isolated in a dedicated `responder` node.

## 3. Separation of Planning vs. Synthesis

Handling tool calls and long-form writing in a single ReAct prompt caused models to summarize partial results too early or drop source URLs after several tool calls. Splitting the graph into three focused nodes fixed those issues:

- **`planner` node:** Checks what information is missing, refines search queries, and decides whether to call `web_search` or `document_retrieval`.
- **`researcher` node:** Runs the requested tools, records `ToolMessage` outputs, and turns runtime exceptions into structured error messages.
- **`responder` node:** Runs without bound tools so it cannot start extra loops, focusing only on writing the answer and listing source citations.

## 4. Cycle Guards & Diminishing Returns

Trace logs from evaluation runs showed that **94.8%** of answerable multi-hop queries finished within **1 to 3 research loops**:

- Loop 1: Initial local + web lookup (61.0% of queries finish here).
- Loop 2: Targeted follow-up search or tool-error fallback (27.5% finish here).
- Loop 3: Resolving conflicting version details (6.3% finish here).
- Loop 4: Rare edge cases; past 4 loops, accuracy improved by less than **0.4%** while token usage and tail latency (p99 > 14 s) climbed steadily.

Based on these numbers, production graphs cap `loop_count` at `max_loops = 4` and route directly to `responder` once `loop_count >= 4`.
