"""CLI entrypoint and 3-turn demo script for the LangGraph research assistant."""

from __future__ import annotations

import argparse
import sys
import textwrap
import uuid
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from agent import (
    MAX_RESEARCH_LOOPS,
    _is_error_tool_message,
    _message_text,
    build_research_graph,
    get_chat_model,
    run_research_turn,
    set_simulated_tool_failure,
    simulate_tool_failure,
)

DIVIDER = "=" * 78
SUBDIVIDER = "-" * 78


def _extract_last_ai_answer(messages: list[BaseMessage]) -> str:
    """Return the latest non-tool-call assistant message from state."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            return _message_text(msg).strip()
    return "(No response generated.)"


def _get_thread_state(graph: Any, thread_id: str) -> dict[str, Any]:
    """Read the latest checkpoint values stored for `thread_id`."""
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    return dict(snapshot.values) if snapshot and snapshot.values else {}


def _print_checkpoint_summary(graph: Any, thread_id: str) -> dict[str, Any]:
    """Print `MemorySaver` state counters for `thread_id`."""
    values = _get_thread_state(graph, thread_id)
    msgs = values.get("messages", [])
    sources = values.get("gathered_sources", [])
    loop_count = values.get("loop_count", 0)
    max_loops = values.get("max_loops", MAX_RESEARCH_LOOPS)
    last_error = values.get("last_error")

    print(
        f"  [checkpoint] thread_id='{thread_id}' | persisted_messages={len(msgs)} | "
        f"turn_loops={loop_count}/{max_loops} | sources_tracked={len(sources)} | "
        f"recovered_error={'yes' if last_error else 'none'}"
    )
    return values


def _print_help() -> None:
    """Display interactive CLI usage and available slash commands."""
    print(
        "\nType any research question to run the agent, or use a command:\n"
        "  /help      Show this help message\n"
        "  /sources   List all sources collected in the current thread\n"
        "  /history   Show prior user questions and assistant answers\n"
        "  /state     Show MemorySaver checkpoint counters for this thread\n"
        "  /new       Start a fresh conversation thread\n"
        "  /fail-web  Toggle simulated web_search timeouts\n"
        "  exit       Quit the CLI (also: quit, /exit, /quit)"
    )


def _print_sources(graph: Any, thread_id: str) -> None:
    """List deduplicated URLs and local document IDs gathered in `thread_id`."""
    sources = _get_thread_state(graph, thread_id).get("gathered_sources", [])
    if not sources:
        print(f"No sources collected in thread '{thread_id}' yet.")
        return
    print(f"\nSources in thread '{thread_id}' ({len(sources)}):")
    for idx, src in enumerate(sources, start=1):
        print(f"  {idx}. {src}")


def _print_history(graph: Any, thread_id: str) -> None:
    """Print user/assistant dialogue turns saved in `thread_id`."""
    messages = _get_thread_state(graph, thread_id).get("messages", [])
    visible = [
        m
        for m in messages
        if isinstance(m, HumanMessage)
        or (isinstance(m, AIMessage) and not getattr(m, "tool_calls", None))
    ]
    if not visible:
        print(f"No conversation history in thread '{thread_id}' yet.")
        return

    print(f"\nConversation history for thread '{thread_id}':")
    turn_no = 0
    for msg in visible:
        text = " ".join(_message_text(msg).split())
        if isinstance(msg, HumanMessage):
            turn_no += 1
            print(f"\n  Turn {turn_no} - You:\n    {text}")
        else:
            preview = textwrap.shorten(text, width=260, placeholder="...")
            print(f"  Assistant:\n    {preview}")


def run_demo(provider: str | None = None, max_loops: int = MAX_RESEARCH_LOOPS) -> int:
    """Run a 3-turn demo covering multi-tool citations, thread memory, and tool failure recovery."""
    llm, provider_label = get_chat_model(provider)
    checkpointer = MemorySaver()
    graph = build_research_graph(
        checkpointer=checkpointer,
        llm=llm,
        max_loops=max_loops,
    )
    thread_id = "demo-research-session-001"

    print(DIVIDER)
    print("RESEARCH ASSISTANT - 3-TURN DEMO")
    print(DIVIDER)
    print(f"LLM Provider : {provider_label}")
    print("Checkpointer : MemorySaver")
    print(f"Thread ID    : {thread_id}")
    print(f"Max Loops    : {max_loops}")
    print(DIVIDER)

    # Turn 1: combined local + web research with citations
    turn1_prompt = (
        "Compare our internal Agentic RAG benchmark accuracy and cycle-guard findings "
        "with external best practices for stateful LangGraph agents."
    )
    print("\n[TURN 1/3] Multi-Tool Research & Citations")
    print(f"User > {turn1_prompt}\n")
    print("Execution Trace:")
    state_t1 = run_research_turn(
        turn1_prompt,
        thread_id=thread_id,
        graph=graph,
        max_loops=max_loops,
        verbose=True,
    )
    _print_checkpoint_summary(graph, thread_id)
    answer_t1 = _extract_last_ai_answer(state_t1.get("messages", []))
    print(f"\nAssistant >\n{answer_t1}\n")
    print(SUBDIVIDER)

    # Turn 2: follow-up on the same thread_id to verify conversation persistence
    turn2_prompt = (
        "Based on the research you just gathered, how do our internal KV-cache "
        "quantization and prefix-caching benchmarks reduce multi-turn latency?"
    )
    print("\n[TURN 2/3] Follow-Up Question (MemorySaver Persistence)")
    print(f"User > {turn2_prompt}\n")
    print("Execution Trace:")
    state_t2 = run_research_turn(
        turn2_prompt,
        thread_id=thread_id,
        graph=graph,
        max_loops=max_loops,
        verbose=True,
    )
    _print_checkpoint_summary(graph, thread_id)
    answer_t2 = _extract_last_ai_answer(state_t2.get("messages", []))
    print(f"\nAssistant >\n{answer_t2}\n")
    print(SUBDIVIDER)

    # Turn 3: inject a TimeoutError in web_search to test fallback to document_retrieval
    turn3_prompt = (
        "Search the web for enterprise AI agent tool-timeout circuit breaker standards, "
        "and fall back to our internal governance docs if external search is unavailable."
    )
    print("\n[TURN 3/3] Simulated Tool Timeout & Fallback Recovery")
    print("Fault Injection: Forcing `web_search` to raise TimeoutError (HTTP 504)...")
    print(f"User > {turn3_prompt}\n")
    print("Execution Trace:")
    with simulate_tool_failure("web_search"):
        state_t3 = run_research_turn(
            turn3_prompt,
            thread_id=thread_id,
            graph=graph,
            max_loops=max_loops,
            verbose=True,
        )
    _print_checkpoint_summary(graph, thread_id)
    answer_t3 = _extract_last_ai_answer(state_t3.get("messages", []))
    print(f"\nAssistant >\n{answer_t3}\n")

    # Sanity checks across the three turns
    all_messages: list[BaseMessage] = state_t3.get("messages", [])
    tool_msgs = [m for m in all_messages if isinstance(m, ToolMessage)]
    errored_tool_msgs = [m for m in tool_msgs if _is_error_tool_message(m)]

    checks = [
        ("Turn 1 included source citations", "sources" in answer_t1.lower()),
        (
            "Turn 2 retained prior turn history in MemorySaver",
            len(state_t2.get("messages", [])) > len(state_t1.get("messages", [])),
        ),
        (
            "Turn 3 captured TimeoutError as an error ToolMessage",
            len(errored_tool_msgs) >= 1,
        ),
        (
            "Turn 3 stayed within max_loops and produced a cited answer",
            state_t3.get("loop_count", 0) <= max_loops and "sources" in answer_t3.lower(),
        ),
    ]

    print(DIVIDER)
    print("DEMO CHECKS")
    print(DIVIDER)
    all_passed = True
    for label, passed in checks:
        status_tag = "PASS" if passed else "FAIL"
        print(f"  [{status_tag}] {label}")
        if not passed:
            all_passed = False
    print(DIVIDER)

    return 0 if all_passed else 1


def run_interactive_cli(
    thread_id: str,
    provider: str | None = None,
    max_loops: int = MAX_RESEARCH_LOOPS,
    verbose: bool = True,
) -> int:
    """Run an interactive multi-turn terminal chat loop."""
    llm, provider_label = get_chat_model(provider)
    checkpointer = MemorySaver()
    graph = build_research_graph(
        checkpointer=checkpointer,
        llm=llm,
        max_loops=max_loops,
    )

    active_thread = thread_id
    fail_web_toggle = False

    print(DIVIDER)
    print("Research Assistant - Interactive CLI")
    print(DIVIDER)
    print(f"Model     : {provider_label}")
    print(f"Thread ID : {active_thread}")
    print(f"Max Loops : {max_loops}")
    print(
        "Commands  : /help | /sources | /history | /state | /new | /fail-web | exit"
    )
    print("Tip       : Type any research question to begin.")
    print(DIVIDER)

    while True:
        try:
            user_input = input(f"\n[{active_thread}] Query > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"exit", "quit", "/exit", "/quit"}:
            print("Exiting.")
            return 0
        if cmd == "/help":
            _print_help()
            continue
        if cmd == "/sources":
            _print_sources(graph, active_thread)
            continue
        if cmd == "/history":
            _print_history(graph, active_thread)
            continue
        if cmd == "/new":
            active_thread = f"session-{uuid.uuid4().hex[:6]}"
            print(f"Switched to new thread: {active_thread}")
            continue
        if cmd == "/state":
            _print_checkpoint_summary(graph, active_thread)
            continue
        if cmd == "/fail-web":
            fail_web_toggle = not fail_web_toggle
            set_simulated_tool_failure("web_search", fail_web_toggle)
            state_str = "ENABLED" if fail_web_toggle else "DISABLED"
            print(f"Simulated `web_search` failure: {state_str}")
            continue
        if cmd.startswith("/"):
            print(f"Unknown command '{user_input}'. Type /help to see available commands.")
            continue

        if verbose:
            print("\nExecution Trace:")
        final_state = run_research_turn(
            user_input,
            thread_id=active_thread,
            graph=graph,
            max_loops=max_loops,
            verbose=verbose,
        )
        if verbose:
            _print_checkpoint_summary(graph, active_thread)

        answer = _extract_last_ai_answer(final_state.get("messages", []))
        print(f"\n{answer}\n")
        print(SUBDIVIDER)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="LangGraph Research Assistant CLI and multi-turn demo runner."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the 3-turn demo (multi-tool citations, thread memory, and error recovery).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a single query and print the response.",
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        default="interactive-session-001",
        help="Conversation thread_id used by MemorySaver.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["auto", "openai", "google", "mock"],
        default=None,
        help="LLM provider override (defaults to auto-detection from .env).",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=MAX_RESEARCH_LOOPS,
        help=f"Max tool loops per turn (default: {MAX_RESEARCH_LOOPS}).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Hide step-by-step node execution output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the selected CLI mode."""
    args = parse_args(argv)

    if args.demo:
        return run_demo(provider=args.provider, max_loops=args.max_loops)

    if args.query:
        llm, provider_label = get_chat_model(args.provider)
        graph = build_research_graph(
            checkpointer=MemorySaver(),
            llm=llm,
            max_loops=args.max_loops,
        )
        if not args.quiet:
            print(f"[Model: {provider_label} | Thread: {args.thread_id}]")
        state = run_research_turn(
            args.query,
            thread_id=args.thread_id,
            graph=graph,
            max_loops=args.max_loops,
            verbose=not args.quiet,
        )
        print("\n" + _extract_last_ai_answer(state.get("messages", [])))
        return 0

    return run_interactive_cli(
        thread_id=args.thread_id,
        provider=args.provider,
        max_loops=args.max_loops,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    sys.exit(main())
