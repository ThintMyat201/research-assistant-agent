"""LangGraph research assistant workflow, tools, and in-memory checkpointer."""

from __future__ import annotations

import contextlib
import math
import os
import re
import uuid
import warnings
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Generator, Literal, Optional, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import Field

load_dotenv()

MAX_RESEARCH_LOOPS: int = int(os.getenv("MAX_RESEARCH_LOOPS", "4"))
BASE_DIR: Path = Path(__file__).resolve().parent
DEFAULT_DOCS_DIR: Path = Path(os.getenv("DOCS_DIR", str(BASE_DIR / "docs")))

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "could", "did",
        "do", "does", "doing", "down", "during", "each", "few", "for", "from",
        "further", "had", "has", "have", "having", "he", "her", "here", "hers",
        "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
        "it", "its", "itself", "just", "me", "more", "most", "my", "myself",
        "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or",
        "other", "our", "ours", "ourselves", "out", "over", "own", "same",
        "she", "should", "so", "some", "such", "than", "that", "the", "their",
        "theirs", "them", "themselves", "then", "there", "these", "they", "this",
        "those", "through", "to", "too", "under", "until", "up", "very", "was",
        "we", "were", "what", "when", "where", "which", "while", "who", "whom",
        "why", "will", "with", "would", "you", "your", "yours", "yourself",
    }
)

# Local fallback snippets used only when DuckDuckGo cannot be reached over the network.
_OFFLINE_WEB_CORPUS: tuple[dict[str, str], ...] = (
    {
        "title": "LangGraph Persistence and Checkpointers Documentation",
        "url": "https://langchain-ai.github.io/langgraph/concepts/persistence/",
        "snippet": (
            "LangGraph checkpointers save graph state snapshots at each step under a "
            "configurable thread_id. MemorySaver stores checkpoints in RAM for local runs, "
            "while PostgresSaver and SqliteSaver persist state across restarts and workers."
        ),
    },
    {
        "title": "LangGraph Low-Level Concepts: Cycles and Conditional Edges",
        "url": "https://langchain-ai.github.io/langgraph/concepts/low_level/",
        "snippet": (
            "Stateful agent graphs pair TypedDict state reducers like add_messages with "
            "conditional edges and explicit loop counters to bound tool execution cycles."
        ),
    },
    {
        "title": "Building Effective Agents - Anthropic Engineering",
        "url": "https://www.anthropic.com/research/building-effective-agents",
        "snippet": (
            "Agent systems work more reliably when planning and routing are separated from "
            "final synthesis, tool definitions stay small, and tool errors are fed back into "
            "context with clear stopping rules."
        ),
    },
    {
        "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
        "url": "https://arxiv.org/abs/2310.11511",
        "snippet": (
            "On-demand retrieval paired with evidence checks improves multi-hop accuracy "
            "and citation precision compared with single-pass RAG."
        ),
    },
    {
        "title": "vLLM Quantized KV-Cache (FP8) and PagedAttention Guide",
        "url": "https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html",
        "snippet": (
            "PagedAttention reduces KV-cache fragmentation in multi-turn serving, and FP8 "
            "KV-cache quantization cuts GPU memory usage by roughly half with minimal "
            "accuracy loss."
        ),
    },
    {
        "title": "OWASP Top 10 for LLM Applications: Excessive Agency",
        "url": "https://genai.owasp.org/llmrisk/llm082025-excessive-agency/",
        "snippet": (
            "Production agents should enforce iteration limits, scoped tool permissions, "
            "timeout handling, and source attribution on generated answers."
        ),
    },
)

_SIMULATED_TOOL_FAILURES: dict[str, bool] = {
    "web_search": False,
    "document_retrieval": False,
}


def set_simulated_tool_failure(tool_name: str, enabled: bool = True) -> None:
    """Toggle simulated runtime errors for a tool (used in tests and `--demo`)."""
    if tool_name not in _SIMULATED_TOOL_FAILURES:
        raise ValueError(f"Unknown tool '{tool_name}'. Valid tools: {list(_SIMULATED_TOOL_FAILURES)}")
    _SIMULATED_TOOL_FAILURES[tool_name] = enabled


@contextlib.contextmanager
def simulate_tool_failure(tool_name: str = "web_search") -> Generator[None, None, None]:
    """Temporarily force `tool_name` to raise an exception within the context block."""
    previous = _SIMULATED_TOOL_FAILURES.get(tool_name, False)
    set_simulated_tool_failure(tool_name, True)
    try:
        yield
    finally:
        set_simulated_tool_failure(tool_name, previous)


class ResearchState(TypedDict):
    """Graph state shared across the planner, researcher, and responder nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    research_topic: str
    loop_count: int
    max_loops: int
    gathered_sources: list[str]
    last_error: Optional[str]


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase tokens, adding hyphen parts and 5-char stems."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS or len(tok) < 2:
            continue
        tokens.append(tok)
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) >= 2 and part not in _STOPWORDS:
                    tokens.append(part)
        if len(tok) >= 6:
            tokens.append(f"stem:{tok[:5]}")
    return tokens


def _bm25_rank(
    query: str,
    documents: Sequence[dict[str, str]],
    text_fields: Sequence[str],
    top_k: int = 3,
) -> list[tuple[float, dict[str, str]]]:
    """Score and return the top `top_k` documents using BM25 plus a bigram title bonus."""
    if not documents:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return [(1.0, doc) for doc in documents[:top_k]]

    doc_token_counters: list[Counter[str]] = []
    doc_lengths: list[int] = []
    doc_freq: Counter[str] = Counter()

    for doc in documents:
        combined = " ".join(doc.get(field, "") for field in text_fields)
        tokens = _tokenize(combined)
        counts = Counter(tokens)
        doc_token_counters.append(counts)
        doc_lengths.append(max(len(tokens), 1))
        for unique_tok in counts:
            doc_freq[unique_tok] += 1

    num_docs = len(documents)
    avg_dl = sum(doc_lengths) / num_docs
    # Standard BM25 saturation (k1) and length-normalization (b) parameters.
    k1 = 1.5
    b = 0.75
    query_lower = query.lower()

    scored: list[tuple[float, dict[str, str]]] = []
    for idx, doc in enumerate(documents):
        counts = doc_token_counters[idx]
        dl = doc_lengths[idx]
        score = 0.0
        for q_tok in query_tokens:
            tf = counts.get(q_tok, 0)
            if tf == 0:
                continue
            df = doc_freq.get(q_tok, 0)
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
            # Down-weight 5-char prefix stems so exact token matches rank higher.
            weight = 0.5 if q_tok.startswith("stem:") else 1.0
            score += weight * idf * ((tf * (k1 + 1.0)) / denom)

        # Boost documents whose title or section heading contains an exact query bigram.
        heading_text = " ".join(doc.get(field, "") for field in text_fields[:2]).lower()
        raw_words = [w for w in re.findall(r"[a-z0-9]+", query_lower) if w not in _STOPWORDS]
        for i in range(len(raw_words) - 1):
            bigram = f"{raw_words[i]} {raw_words[i + 1]}"
            if bigram in heading_text:
                score += 1.25

        if score > 0.0:
            scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


def _load_markdown_chunks(docs_dir: Path) -> list[dict[str, str]]:
    """Split Markdown files in `docs_dir` into `##` sections with document metadata."""
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Local knowledge base directory not found: {docs_dir}")

    md_files = sorted(docs_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown (.md) documents found in: {docs_dir}")

    chunks: list[dict[str, str]] = []
    for md_path in md_files:
        raw_text = md_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            continue

        # Read explicit `**Document ID:**` metadata if present; otherwise derive from filename.
        doc_id_match = re.search(r"\*\*Document ID:\*\*\s*([A-Za-z0-9_-]+)", raw_text)
        doc_id = (
            doc_id_match.group(1).strip()
            if doc_id_match
            else f"DOC-{md_path.stem.upper()}"
        )

        title_match = re.search(r"^#\s+(.+)$", raw_text, flags=re.MULTILINE)
        doc_title = title_match.group(1).strip() if title_match else md_path.stem

        try:
            rel_path = md_path.relative_to(BASE_DIR).as_posix()
        except ValueError:
            rel_path = md_path.name

        # Split on level-2 headings so each indexed chunk is a complete topic section.
        sections = re.split(r"(?=^##\s+)", raw_text, flags=re.MULTILINE)
        for section in sections:
            cleaned = section.strip()
            if not cleaned:
                continue
            sec_heading_match = re.match(r"^##\s+(.+)$", cleaned, flags=re.MULTILINE)
            if sec_heading_match:
                sec_title = sec_heading_match.group(1).strip()
            elif cleaned.startswith("# "):
                if len(sections) > 1:
                    continue
                sec_title = "Overview"
            else:
                sec_title = "Overview"

            chunks.append(
                {
                    "doc_id": doc_id,
                    "file_path": rel_path,
                    "doc_title": doc_title,
                    "section": sec_title,
                    "content": cleaned,
                }
            )

    return chunks


@tool
def web_search(query: str, max_results: int = 4) -> str:
    """Search the web via DuckDuckGo and return snippets with source URLs."""
    # Optional fault injection used by tests, `--demo`, and `/fail-web` in the CLI.
    if _SIMULATED_TOOL_FAILURES.get("web_search") or os.getenv(
        "SIMULATE_WEB_SEARCH_ERROR", ""
    ).lower() in {"1", "true", "yes"}:
        raise TimeoutError(
            f"Simulated upstream search timeout for query '{query}': "
            "DuckDuckGo endpoint did not respond within 8.0s (HTTP 504 Gateway Timeout)."
        )

    bounded_k = max(1, min(int(max_results), 6))
    force_offline = os.getenv("OFFLINE_WEB_SEARCH", "").lower() in {"1", "true", "yes"}
    strict_live = os.getenv("STRICT_WEB_SEARCH", "").lower() in {"1", "true", "yes"}

    if not force_offline:
        try:
            # DDGS.__init__ calls warnings.simplefilter("always"); record=True keeps stderr clean.
            with warnings.catch_warnings(record=True):
                try:
                    from ddgs import DDGS  # type: ignore[import-not-found]
                except ImportError:
                    from duckduckgo_search import DDGS  # type: ignore[no-redef]

                with DDGS() as ddgs:
                    live_hits = list(ddgs.text(query, max_results=bounded_k))

            if live_hits:
                lines = [f"[Web Search Results - Live DuckDuckGo | Query: '{query}']"]
                for idx, item in enumerate(live_hits, start=1):
                    title = item.get("title", "Untitled Result").strip()
                    href = item.get("href") or item.get("url") or "https://duckduckgo.com"
                    body = item.get("body") or item.get("snippet") or ""
                    lines.append(
                        f"\nResult {idx}:\n"
                        f"  Title: {title}\n"
                        f"  URL: {href}\n"
                        f"  Snippet: {body.strip()}"
                    )
                return "\n".join(lines)
        except Exception as exc:
            if strict_live:
                raise ConnectionError(f"Live DuckDuckGo search failed: {exc}") from exc

    # Fall back to the local reference index when outbound search is unavailable.
    ranked_fallback = _bm25_rank(
        query=query,
        documents=_OFFLINE_WEB_CORPUS,
        text_fields=("title", "snippet"),
        top_k=bounded_k,
    )
    if not ranked_fallback:
        ranked_fallback = [(1.0, entry) for entry in _OFFLINE_WEB_CORPUS[:bounded_k]]

    lines = [f"[Web Search Results - Offline Reference Index | Query: '{query}']"]
    for idx, (_score, item) in enumerate(ranked_fallback, start=1):
        lines.append(
            f"\nResult {idx}:\n"
            f"  Title: {item['title']}\n"
            f"  URL: {item['url']}\n"
            f"  Snippet: {item['snippet']}"
        )
    return "\n".join(lines)


@tool
def document_retrieval(query: str, top_k: int = 3) -> str:
    """Search local Markdown files in `./docs/` and return matching sections with Document IDs."""
    if _SIMULATED_TOOL_FAILURES.get("document_retrieval") or os.getenv(
        "SIMULATE_DOC_RETRIEVAL_ERROR", ""
    ).lower() in {"1", "true", "yes"}:
        raise IOError(
            f"Simulated local knowledge base read failure for query '{query}': "
            "Index lock timeout on './docs/'."
        )

    docs_dir = Path(os.getenv("DOCS_DIR", str(DEFAULT_DOCS_DIR)))
    chunks = _load_markdown_chunks(docs_dir)
    bounded_k = max(1, min(int(top_k), 5))

    ranked = _bm25_rank(
        query=query,
        documents=chunks,
        text_fields=("doc_title", "section", "content"),
        top_k=bounded_k,
    )

    if not ranked:
        available = sorted({f"{c['doc_id']} ({c['file_path']}): {c['doc_title']}" for c in chunks})
        return (
            f"No exact section matches found in local docs for query '{query}'.\n"
            "Available local documents:\n- " + "\n- ".join(available)
        )

    formatted_passages = [f"[Local Knowledge Base Results | Query: '{query}']"]
    for idx, (score, chunk) in enumerate(ranked, start=1):
        formatted_passages.append(
            f"\nResult {idx} | Source ID: {chunk['doc_id']} | "
            f"File: {chunk['file_path']} | Section: {chunk['section']} "
            f"(Score: {score:.2f})\n"
            f"{chunk['content']}"
        )
    return "\n".join(formatted_passages)


TOOLS: list[BaseTool] = [web_search, document_retrieval]


class DeterministicResearchChatModel(BaseChatModel):
    """Local `BaseChatModel` fallback used when no OpenAI or Google API key is set."""

    bound_tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        """Identifier reported by LangChain tracing and serialization."""
        return "deterministic-research-fallback"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Optional[Any] = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        """Return a copy recording bound tool names so `_generate` enters planner mode."""
        names = [getattr(t, "name", str(t)) for t in tools]
        return self.model_copy(update={"bound_tool_names": names})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Dispatch to rule-based planning when tools are bound, or synthesis otherwise."""
        if self.bound_tool_names:
            ai_msg = self._plan_next_step(messages)
        else:
            ai_msg = self._synthesize_response(messages)
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    def _plan_next_step(self, messages: list[BaseMessage]) -> AIMessage:
        """Pick which tool(s) to call next for the active user turn."""
        turn_idx = 0
        for idx in range(len(messages) - 1, -1, -1):
            if isinstance(messages[idx], HumanMessage):
                turn_idx = idx
                break

        query = str(messages[turn_idx].content)
        q_lower = query.lower()
        turn_tool_msgs = [m for m in messages[turn_idx + 1 :] if isinstance(m, ToolMessage)]

        called_tools = {m.name for m in turn_tool_msgs if m.name}
        failed_tools = {
            m.name for m in turn_tool_msgs if m.name and _is_error_tool_message(m)
        }

        # Fall back to the other tool if one failed on the previous loop
        if "web_search" in failed_tools and "document_retrieval" not in called_tools:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "document_retrieval",
                        "args": {"query": query, "top_k": 3},
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "tool_call",
                    }
                ],
            )
        if "document_retrieval" in failed_tools and "web_search" not in called_tools:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "web_search",
                        "args": {"query": query, "max_results": 3},
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "tool_call",
                    }
                ],
            )

        if not turn_tool_msgs:
            wants_web_first = (
                ("search the web" in q_lower or "external" in q_lower)
                and ("fall back" in q_lower or "fallback" in q_lower or "if external" in q_lower)
            )
            is_memory_followup_internal = any(
                phrase in q_lower
                for phrase in (
                    "based on the research",
                    "you just gathered",
                    "earlier",
                    "previous",
                    "kv-cache",
                    "our internal",
                )
            ) and "external" not in q_lower and "web" not in q_lower

            tool_calls: list[dict[str, Any]] = []
            if wants_web_first:
                tool_calls.append(
                    {
                        "name": "web_search",
                        "args": {"query": query, "max_results": 3},
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "tool_call",
                    }
                )
            elif is_memory_followup_internal:
                tool_calls.append(
                    {
                        "name": "document_retrieval",
                        "args": {"query": query, "top_k": 3},
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "tool_call",
                    }
                )
            else:
                tool_calls.append(
                    {
                        "name": "document_retrieval",
                        "args": {"query": query, "top_k": 3},
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "tool_call",
                    }
                )
                tool_calls.append(
                    {
                        "name": "web_search",
                        "args": {"query": query, "max_results": 3},
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "tool_call",
                    }
                )
            return AIMessage(content="", tool_calls=tool_calls)

        return AIMessage(content="Ready to synthesize.", tool_calls=[])

    def _synthesize_response(self, messages: list[BaseMessage]) -> AIMessage:
        """Format retrieved tool evidence into a Markdown summary with source citations."""
        human_indices = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
        turn_idx = human_indices[-1] if human_indices else 0
        query = str(messages[turn_idx].content) if messages else "Research Topic"

        prior_queries = [str(messages[i].content) for i in human_indices[:-1]]
        turn_tools = [m for m in messages[turn_idx + 1 :] if isinstance(m, ToolMessage)]
        prior_tools = [m for m in messages[:turn_idx] if isinstance(m, ToolMessage)]

        errors = [
            _message_text(m).splitlines()[0]
            for m in turn_tools
            if _is_error_tool_message(m)
        ]

        doc_findings: list[tuple[str, str, str, str]] = []
        web_findings: list[tuple[str, str, str]] = []
        source_entries: list[str] = []

        def _harvest_tool_messages(tool_msgs: Sequence[ToolMessage], limit_per_msg: int = 3) -> None:
            for t_msg in tool_msgs:
                if _is_error_tool_message(t_msg):
                    continue
                text = _message_text(t_msg)

                doc_pattern = re.compile(
                    r"Result \d+ \| Source ID: (?P<id>[^\s|]+) \| File: (?P<file>[^\s|]+) \| "
                    r"Section: (?P<sec>[^\n]+)\n(?P<body>.*?)(?=\nResult \d+ \| Source ID:|\Z)",
                    flags=re.DOTALL,
                )
                for count, match in enumerate(doc_pattern.finditer(text)):
                    doc_id = match.group("id").strip()
                    file_path = match.group("file").strip()
                    sec = re.sub(r"\s*\(Score:[^)]+\)", "", match.group("sec")).strip()
                    body = match.group("body").strip()
                    summary_line = _extract_concise_excerpt(body)
                    if count < limit_per_msg:
                        doc_findings.append((doc_id, file_path, sec, summary_line))
                    cite = f"[{doc_id}] `{file_path}` (Section: *{sec}*)"
                    if cite not in source_entries:
                        source_entries.append(cite)

                web_pattern = re.compile(
                    r"Result \d+:\n\s*Title: (?P<title>[^\n]+)\n\s*URL: (?P<url>[^\n]+)\n\s*Snippet: (?P<snip>.*?)(?=\n\nResult \d+:|\Z)",
                    flags=re.DOTALL,
                )
                for count, match in enumerate(web_pattern.finditer(text)):
                    title = match.group("title").strip()
                    url = match.group("url").strip()
                    snip = " ".join(match.group("snip").strip().split())
                    if count < limit_per_msg:
                        web_findings.append((title, url, snip))
                    cite = f"[{title}]({url}) - `{url}`"
                    if cite not in source_entries:
                        source_entries.append(cite)

        _harvest_tool_messages(turn_tools, limit_per_msg=3)
        references_prior_turn = bool(prior_queries) and any(
            cue in query.lower()
            for cue in ("based on", "just gathered", "earlier", "previous", "above", "prior")
        )
        if not doc_findings and not web_findings and prior_tools:
            _harvest_tool_messages(prior_tools[-2:], limit_per_msg=2)
        elif references_prior_turn and prior_tools:
            _harvest_tool_messages(prior_tools[:1], limit_per_msg=1)

        parts: list[str] = [f"## Research Summary\n\n**Topic:** {query}"]

        if errors:
            parts.append(
                "\n> **Tool Recovery Note:** A tool call failed during this turn "
                f"(`{errors[0]}`). The answer below uses fallback evidence from local docs."
            )

        if references_prior_turn and prior_queries:
            parts.append(
                f"\n### Session Context\n"
                f"Following up on the previous turn (*\"{prior_queries[-1]}\"*), "
                "these findings combine prior thread state with newly retrieved sections."
            )

        if doc_findings:
            parts.append("\n### Local Documentation Findings")
            seen_sections: set[tuple[str, str]] = set()
            for doc_id, file_path, sec, excerpt in doc_findings:
                if (doc_id, sec) in seen_sections:
                    continue
                seen_sections.add((doc_id, sec))
                parts.append(f"- **{sec}** (`{doc_id}`, `{file_path}`): {excerpt}")

        if web_findings:
            parts.append("\n### Web Search Findings")
            seen_urls: set[str] = set()
            for title, url, snip in web_findings:
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                parts.append(f"- **{title}**: {snip} ([Source]({url}))")

        if not doc_findings and not web_findings:
            parts.append(
                "\nNo matching external or local passages were found for this query. "
                "Try refining the search terms or adding Markdown files to `./docs/`."
            )

        parts.append("\n### Sources")
        if source_entries:
            for idx, entry in enumerate(source_entries, start=1):
                parts.append(f"{idx}. {entry}")
        else:
            parts.append("- No external URLs or local document IDs were retrieved in this turn.")

        return AIMessage(content="\n".join(parts))


def _extract_concise_excerpt(section_body: str, max_chars: int = 280) -> str:
    """Pull a short plain-text excerpt from a Markdown section."""
    clean_lines: list[str] = []
    for line in section_body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        stripped = re.sub(r"^[-*]\s+", "", stripped)
        stripped = re.sub(r"^\d+\.\s+", "", stripped)
        clean_lines.append(stripped)
    joined = " ".join(clean_lines)
    if len(joined) <= max_chars:
        return joined
    return joined[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def _is_configured_key(raw_value: Optional[str]) -> bool:
    """Check whether an API key environment variable is set to a real value."""
    if not raw_value:
        return False
    cleaned = raw_value.strip()
    if not cleaned:
        return False
    # Reject `.env.example` template values without false-positives on substrings in real keys.
    lowered = cleaned.lower()
    placeholder_prefixes = ("your_", "sk-...", "insert_", "changeme", "placeholder", "xxx")
    placeholder_exact = {"none", "null", "replace_me", "api_key", "test"}
    if lowered in placeholder_exact or lowered.startswith(placeholder_prefixes):
        return False
    return "api_key_here" not in lowered


def get_chat_model(provider: Optional[str] = None) -> tuple[BaseChatModel, str]:
    """Return `(chat_model, label)` based on `provider` or environment keys."""
    selected = (provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    openai_key = os.getenv("OPENAI_API_KEY")
    google_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

    if selected in {"mock", "offline", "fallback"}:
        return DeterministicResearchChatModel(), "DeterministicFallback (offline mode)"

    if selected in {"auto", "openai"} and _is_configured_key(openai_key):
        from langchain_openai import ChatOpenAI

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(model=model_name, temperature=0), f"OpenAI ({model_name})"

    if selected in {"auto", "google", "gemini"} and _is_configured_key(google_key):
        from langchain_google_genai import ChatGoogleGenerativeAI

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return (
            ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=google_key,
                temperature=0,
            ),
            f"Google Gemini ({model_name})",
        )

    if selected not in {"auto"}:
        raise EnvironmentError(
            f"LLM_PROVIDER='{selected}' was requested, but the matching API key "
            "(OPENAI_API_KEY or GOOGLE_API_KEY) is not set in the environment or .env."
        )

    return DeterministicResearchChatModel(), "DeterministicFallback (no API key set)"


PLANNER_SYSTEM_PROMPT = """You plan tool calls for a research workflow. Do not write the final user answer here.

Available tools:
1. `document_retrieval`: Searches local Markdown files in `./docs/` (RAG benchmarks, KV-cache quantization, agent governance and timeout handling). Returns Document IDs such as `DOC-001` and file paths.
2. `web_search`: Searches the web for public documentation, papers, and industry references. Returns titles, snippets, and URLs.

Guidelines:
- Check existing messages in this thread before repeating searches that were already answered.
- Call both `document_retrieval` and `web_search` when a question touches both internal docs/benchmarks and external practices.
- If a previous `ToolMessage` starts with `[TOOL_ERROR]`, do not retry the same failing tool call; switch to the other tool or finish with the evidence already collected.
- When you have enough information to answer the user's question, return no tool calls so the graph moves to the responder node.
"""

RESPONDER_SYSTEM_PROMPT = """Write a clear, structured Markdown answer grounded in the retrieved tool outputs and thread context.

Output requirements:
1. Organize findings with short headings and concrete details (metrics, trade-offs, and technical specifics) from the retrieved passages.
2. If a tool failed with `[TOOL_ERROR]` during this turn, briefly mention that it was unavailable and note which fallback sources were used.
3. End every response with a `### Sources` section listing every source used:
   - Web results: `[Title](URL)` with the full URL.
   - Local docs: `[DOC-ID] (docs/filename.md)` with the section name.
4. Do not invent URLs or Document IDs that do not appear in the tool outputs.
"""


def _message_text(msg: BaseMessage) -> str:
    """Extract string content from a message whether `.content` is `str` or block dicts."""
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "\n".join(parts)
    return str(content)


def _build_synthesis_messages(
    messages: Sequence[BaseMessage],
    system_prompt: str,
) -> list[BaseMessage]:
    """Flatten tool outputs into plain chat messages for the tool-free responder call.

    Some chat providers (such as Gemini) reject `ToolMessage` history if tools are not
    bound on the model call, so converting tool observations to text blocks lets the
    responder run without bound tools across providers.
    """
    synthesized: list[BaseMessage] = [SystemMessage(content=system_prompt)]
    pending_query: Optional[str] = None
    pending_evidence: list[str] = []

    def _flush_pending_human() -> None:
        nonlocal pending_query, pending_evidence
        if pending_query is None:
            return
        if pending_evidence:
            evidence_block = "\n\n---\n".join(pending_evidence)
            combined = (
                f"User Research Request:\n{pending_query}\n\n"
                f"Retrieved Tool Evidence & Status Logs:\n{evidence_block}\n\n"
                "Write a well-supported answer and end with a `### Sources` section."
            )
        else:
            combined = pending_query
        synthesized.append(HumanMessage(content=combined))
        pending_query = None
        pending_evidence = []

    for msg in messages:
        if isinstance(msg, HumanMessage):
            _flush_pending_human()
            pending_query = _message_text(msg)
        elif isinstance(msg, ToolMessage):
            tool_label = msg.name or "tool"
            pending_evidence.append(f"[Tool: {tool_label}]\n{_message_text(msg)}")
        elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            _flush_pending_human()
            text = _message_text(msg).strip()
            if text:
                synthesized.append(AIMessage(content=text))

    _flush_pending_human()
    return synthesized


def _is_error_tool_message(msg: ToolMessage) -> bool:
    """Check if `msg` is an actual tool error rather than normal text mentioning `[TOOL_ERROR]`."""
    if getattr(msg, "status", "") == "error":
        return True
    return _message_text(msg).lstrip().startswith("[TOOL_ERROR]")


def _format_tool_error(exc: Exception) -> str:
    """Format a caught tool exception as a `[TOOL_ERROR]` string for the planner."""
    return (
        f"[TOOL_ERROR] {type(exc).__name__}: {exc}\n"
        "Recovery hint: Do not repeat this failing tool call. Use the other tool "
        "(`document_retrieval` or `web_search`) or answer from existing evidence."
    )


def _extract_sources_from_text(text: str) -> list[str]:
    """Pull URLs and `DOC-ID` references out of a tool output string."""
    if text.lstrip().startswith("[TOOL_ERROR]"):
        return []

    found: list[str] = []
    for match in re.finditer(
        r"Source ID:\s*([A-Za-z0-9_-]+)\s*\|\s*File:\s*([^\s|]+)", text
    ):
        entry = f"[{match.group(1)}] ({match.group(2)})"
        if entry not in found:
            found.append(entry)

    for match in re.finditer(r"https?://[^\s)>\]\"']+", text):
        url = match.group(0).rstrip(".,;:")
        if url not in found:
            found.append(url)

    return found


def _merge_unique(existing: Sequence[str], additions: Sequence[str]) -> list[str]:
    """Append unseen items while keeping original order."""
    merged = list(existing)
    seen = set(merged)
    for item in additions:
        if item not in seen:
            merged.append(item)
            seen.add(item)
    return merged


def build_research_graph(
    checkpointer: Optional[BaseCheckpointSaver] = None,
    llm: Optional[BaseChatModel] = None,
    tools: Optional[Sequence[BaseTool]] = None,
    max_loops: int = MAX_RESEARCH_LOOPS,
) -> Any:
    """Build and compile the `planner -> researcher -> responder` LangGraph workflow."""
    active_tools = list(tools) if tools is not None else list(TOOLS)
    active_llm, _provider_label = (llm, "custom") if llm is not None else get_chat_model()
    planner_llm = active_llm.bind_tools(active_tools)
    tool_executor = ToolNode(active_tools, handle_tool_errors=_format_tool_error)
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()

    def planner_node(state: ResearchState) -> dict[str, Any]:
        """Decide whether more tool calls are needed or evidence is ready for synthesis."""
        messages = list(state.get("messages", []))
        configured_cap = state.get("max_loops") or max_loops

        # Reset loop_count whenever the newest message is a fresh user turn.
        is_new_turn = bool(messages) and isinstance(messages[-1], HumanMessage)
        current_loop = 0 if is_new_turn else state.get("loop_count", 0)
        topic = (
            str(messages[-1].content)
            if is_new_turn
            else state.get("research_topic", "")
        )
        last_error = None if is_new_turn else state.get("last_error")

        # Short-circuit once the loop cap is hit so no unanswered tool_calls are appended.
        if current_loop >= configured_cap:
            return {
                "research_topic": topic,
                "loop_count": current_loop,
                "max_loops": configured_cap,
                "last_error": last_error,
            }

        planner_messages: list[BaseMessage] = [
            SystemMessage(
                content=(
                    f"{PLANNER_SYSTEM_PROMPT}\n"
                    f"Research loop: {current_loop} of {configured_cap}."
                )
            ),
            *messages,
        ]
        response = planner_llm.invoke(planner_messages)

        # Only append `response` if it requests tools; otherwise let `responder` write
        # the turn's single assistant message.
        if isinstance(response, AIMessage) and getattr(response, "tool_calls", None):
            return {
                "messages": [response],
                "research_topic": topic,
                "loop_count": current_loop,
                "max_loops": configured_cap,
                "last_error": last_error,
            }

        return {
            "research_topic": topic,
            "loop_count": current_loop,
            "max_loops": configured_cap,
            "last_error": last_error,
        }

    def researcher_node(state: ResearchState) -> dict[str, Any]:
        """Execute pending tool calls, capture errors, and increment `loop_count`."""
        current_loop = state.get("loop_count", 0)
        existing_sources = state.get("gathered_sources", [])

        # Catch unexpected outer ToolNode errors and return matching error ToolMessages.
        try:
            raw_result = tool_executor.invoke({"messages": state.get("messages", [])})
            tool_messages: list[ToolMessage] = list(raw_result.get("messages", []))
        except Exception as exc:
            last_msg = state.get("messages", [])[-1]
            fallback_calls = getattr(last_msg, "tool_calls", []) or []
            tool_messages = [
                ToolMessage(
                    content=_format_tool_error(exc),
                    tool_call_id=tc.get("id", "unknown_call"),
                    name=tc.get("name", "unknown_tool"),
                    status="error",
                )
                for tc in fallback_calls
            ]

        discovered_sources: list[str] = []
        latest_error: Optional[str] = state.get("last_error")

        for t_msg in tool_messages:
            content_str = _message_text(t_msg)
            if _is_error_tool_message(t_msg):
                latest_error = content_str.splitlines()[0]
            else:
                discovered_sources.extend(_extract_sources_from_text(content_str))

        return {
            "messages": tool_messages,
            "loop_count": current_loop + 1,
            "gathered_sources": _merge_unique(existing_sources, discovered_sources),
            "last_error": latest_error,
        }

    def responder_node(state: ResearchState) -> dict[str, Any]:
        """Synthesize gathered tool observations into the final cited answer."""
        messages = list(state.get("messages", []))
        gathered_sources = list(state.get("gathered_sources", []))

        source_hint = ""
        if gathered_sources:
            formatted = "\n".join(f"- {src}" for src in gathered_sources)
            source_hint = (
                "\n\nSources collected in this session "
                f"(cite the ones used in your answer):\n{formatted}"
            )

        if isinstance(active_llm, DeterministicResearchChatModel):
            synthesis_messages: list[BaseMessage] = [
                SystemMessage(content=RESPONDER_SYSTEM_PROMPT + source_hint),
                *messages,
            ]
        else:
            synthesis_messages = _build_synthesis_messages(
                messages=messages,
                system_prompt=RESPONDER_SYSTEM_PROMPT + source_hint,
            )

        final_response = active_llm.invoke(synthesis_messages)
        content = _message_text(final_response).strip()

        # Append a Sources section if the model omitted one despite retrieved sources.
        if gathered_sources and not re.search(
            r"(^|\n)#{1,4}\s*sources\b|\bsources:\s*(\n|$)", content, flags=re.IGNORECASE
        ):
            appended_citations = "\n".join(f"- {src}" for src in gathered_sources)
            content = f"{content}\n\n### Sources\n{appended_citations}"

        return {"messages": [AIMessage(content=content)]}

    def route_after_planner(
        state: ResearchState,
    ) -> Literal["researcher", "responder"]:
        """Send tool requests to `researcher` until `max_loops` is hit, else `responder`."""
        loop_count = state.get("loop_count", 0)
        cap = state.get("max_loops") or max_loops

        # Hard cycle guard: force synthesis once the turn's research budget is spent.
        if loop_count >= cap:
            return "responder"

        messages = state.get("messages", [])
        if not messages:
            return "responder"

        # Continue to `researcher` only when the planner appended pending tool calls.
        last_message = messages[-1]
        if isinstance(last_message, AIMessage) and getattr(last_message, "tool_calls", None):
            return "researcher"

        return "responder"

    # Wire the 3-node cyclic workflow: START -> planner <-> researcher, planner -> responder -> END.
    workflow = StateGraph(ResearchState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("responder", responder_node)

    workflow.add_edge(START, "planner")
    workflow.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "researcher": "researcher",
            "responder": "responder",
        },
    )
    workflow.add_edge("researcher", "planner")
    workflow.add_edge("responder", END)

    return workflow.compile(checkpointer=active_checkpointer)


memory_checkpointer = MemorySaver()
_default_research_agent: Optional[Any] = None


def get_default_agent() -> Any:
    """Lazily build and cache the shared graph backed by `memory_checkpointer`."""
    global _default_research_agent
    if _default_research_agent is None:
        _default_research_agent = build_research_graph(checkpointer=memory_checkpointer)
    return _default_research_agent


def __getattr__(name: str) -> Any:
    """Support `from agent import research_agent` without initializing an LLM on import."""
    if name == "research_agent":
        return get_default_agent()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run_research_turn(
    query: str,
    *,
    thread_id: str = "default-session",
    graph: Optional[Any] = None,
    max_loops: int = MAX_RESEARCH_LOOPS,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run a single user turn on `thread_id` and return the updated graph state."""
    active_graph = graph if graph is not None else get_default_agent()
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    turn_input: dict[str, Any] = {
        "messages": [HumanMessage(content=query)],
        "research_topic": query,
        "loop_count": 0,
        "max_loops": max_loops,
        "last_error": None,
    }

    if verbose:
        for event in active_graph.stream(turn_input, config=config, stream_mode="updates"):
            for node_name, update in event.items():
                _print_step_trace(node_name, update)
        snapshot = active_graph.get_state(config)
        return dict(snapshot.values)

    return dict(active_graph.invoke(turn_input, config=config))


def _print_step_trace(node_name: str, update: dict[str, Any]) -> None:
    """Log node transitions and tool calls to stdout when `verbose=True`."""
    msgs: Sequence[BaseMessage] = update.get("messages", [])
    if node_name == "planner":
        loop_idx = update.get("loop_count", 0)
        if msgs and isinstance(msgs[-1], AIMessage) and getattr(msgs[-1], "tool_calls", None):
            calls = ", ".join(
                f"{tc['name']}({tc.get('args', {})})" for tc in msgs[-1].tool_calls
            )
            print(f"  [planner | loop {loop_idx}] -> Requesting tools: {calls}")
        else:
            print(f"  [planner | loop {loop_idx}] -> Routing to responder.")
    elif node_name == "researcher":
        loop_idx = update.get("loop_count", 0)
        for m in msgs:
            if isinstance(m, ToolMessage):
                text = _message_text(m)
                if _is_error_tool_message(m):
                    first_line = text.splitlines()[0]
                    print(f"  [researcher | loop {loop_idx}] !! Caught error in `{m.name}`: {first_line}")
                else:
                    preview = text.splitlines()[0] if text else "OK"
                    print(f"  [researcher | loop {loop_idx}] -> `{m.name}` returned: {preview}")
    elif node_name == "responder":
        print("  [responder] -> Answer ready.")
