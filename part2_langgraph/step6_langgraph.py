"""
Step 6: Code Reviewer in LangGraph
====================================
Concept: The same pipeline as step4, rebuilt as a directed graph.

Graph structure:
    [START]
       ↓
   [orchestrate]          ← decides to run workers
      ↙        ↘
[bug_finder]  [style_agent]   ← parallel fan-out
      ↘        ↙
   [summarizer]          ← fan-in: receives both results
       ↓
    [END]

Key LangGraph concepts:
- State: TypedDict shared across all nodes
- Nodes: Python functions (or agents) that update state
- Edges: transitions between nodes (including parallel fan-out/fan-in)
- send_api: used to fan-out to parallel workers

Run: python step6_langgraph.py
"""

import json
import operator
from typing import Annotated, TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

# ── Shared State ──────────────────────────────────────────────────────────────
# Every node reads from and writes to this TypedDict.
# Annotated[list, operator.add] means "append to list" (not overwrite).

class ReviewState(TypedDict):
    code: str                                          # input code
    bugs: Annotated[list, operator.add]                # Bug Finder output
    style_notes: Annotated[list, operator.add]         # Style Agent output
    summary: str                                       # Summarizer output

# ── Config ────────────────────────────────────────────────────────────────────

MODEL = "claude-sonnet-4-6"
client = anthropic.Anthropic()

# ── Mock Linter ───────────────────────────────────────────────────────────────

def run_linter(code: str) -> dict:
    issues = []
    for i, line in enumerate(code.splitlines(), 1):
        if "except:" in line:
            issues.append({"line": i, "code": "E722", "message": "bare except"})
    if "/" in code:
        issues.append({"line": 0, "code": "W401", "message": "possible division by zero"})
    return {"issues": issues}

LINTER_TOOL = {
    "name": "run_linter",
    "description": "Runs a static linter on Python code",
    "input_schema": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    },
}

# ── Helper: Run single-agent loop ─────────────────────────────────────────────

def run_agent_loop(system: str, user_msg: str, tools: list | None = None) -> list:
    """Thin wrapper around Claude API agent loop. Returns parsed JSON list."""
    messages = [{"role": "user", "content": user_msg}]

    while True:
        kwargs = dict(model=MODEL, max_tokens=1024, system=system, messages=messages)
        if tools:
            kwargs["tools"] = tools

        response = client.messages.create(**kwargs)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text"):
                    text = block.text.strip()
                    s, e = text.find("["), text.rfind("]") + 1
                    if s != -1 and e > s:
                        try:
                            return json.loads(text[s:e])
                        except json.JSONDecodeError:
                            pass
            return []

        if response.stop_reason == "tool_use":
            results = []
            for block in response.content:
                if block.type == "tool_use" and block.name == "run_linter":
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(run_linter(block.input["code"])),
                    })
            messages.append({"role": "user", "content": results})


# ── Node: Orchestrate ─────────────────────────────────────────────────────────
# In LangGraph, a node that returns a list of Send() objects triggers fan-out.

def orchestrate(state: ReviewState):
    """Decide which workers to run and fan-out using Send."""
    print("  [Orchestrate node] Dispatching to Bug Finder + Style Agent...")
    # Fan-out: return a list of Send(node_name, state_update)
    # Both workers receive the same code and run in parallel.
    return [
        Send("bug_finder", {"code": state["code"]}),
        Send("style_agent", {"code": state["code"]}),
    ]


# ── Node: Bug Finder ──────────────────────────────────────────────────────────

def bug_finder(state: ReviewState) -> dict:
    """LangGraph node: runs Bug Finder agent, updates state.bugs."""
    print("  [bug_finder node] Running...")
    bugs = run_agent_loop(
        system="""You are a Bug Finder agent. Analyze Python code for bugs.
Call run_linter first, then return JSON:
[{"line": <int>, "severity": "error"|"warning", "description": "...", "fix": "..."}]""",
        user_msg=f"Find bugs:\n```python\n{state['code']}\n```",
        tools=[LINTER_TOOL],
    )
    print(f"  [bug_finder node] Found {len(bugs)} bugs")
    return {"bugs": bugs}  # LangGraph merges this into state


# ── Node: Style Agent ─────────────────────────────────────────────────────────

def style_agent(state: ReviewState) -> dict:
    """LangGraph node: runs Style agent, updates state.style_notes."""
    print("  [style_agent node] Running...")
    notes = run_agent_loop(
        system="""You are a Style Review agent. Check Python code for style issues and PEP 8 compliance.
Return JSON: [{"line": <int>|null, "category": "naming"|"readability"|"pep8"|"structure", "note": "...", "suggestion": "..."}]""",
        user_msg=f"Review style:\n```python\n{state['code']}\n```",
    )
    print(f"  [style_agent node] Found {len(notes)} style notes")
    return {"style_notes": notes}


# ── Node: Summarizer ──────────────────────────────────────────────────────────

def summarizer(state: ReviewState) -> dict:
    """LangGraph node: fan-in point. Receives completed state from both workers."""
    print("  [summarizer node] Combining results...")
    user_msg = (
        f"Summarize this code review.\n\n"
        f"Code:\n```python\n{state['code']}\n```\n\n"
        f"Bugs:\n{json.dumps(state['bugs'], indent=2)}\n\n"
        f"Style:\n{json.dumps(state['style_notes'], indent=2)}"
    )
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system="""You are a Code Review Summarizer. Write a clear report:
- Executive Summary (2-3 sentences)
- Critical Issues
- Style Improvements
- Overall Rating: Needs Work / Acceptable / Good / Excellent""",
        messages=[{"role": "user", "content": user_msg}],
    )
    summary = next((b.text for b in response.content if hasattr(b, "text")), "")
    return {"summary": summary}


# ── Build Graph ───────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    builder = StateGraph(ReviewState)

    # Add nodes
    builder.add_node("orchestrate", orchestrate)
    builder.add_node("bug_finder", bug_finder)
    builder.add_node("style_agent", style_agent)
    builder.add_node("summarizer", summarizer)

    # Edges
    builder.add_edge(START, "orchestrate")
    # orchestrate returns Send() objects → LangGraph handles fan-out automatically
    # After both bug_finder and style_agent finish → summarizer (fan-in)
    builder.add_edge("bug_finder", "summarizer")
    builder.add_edge("style_agent", "summarizer")
    builder.add_edge("summarizer", END)

    return builder.compile()


# ── Main ──────────────────────────────────────────────────────────────────────

BUGGY_CODE = """\
def calculate_average(numbers):
    total = 0
    for n in numbers:
        total =+ n
    return total / len(numbers)

def find_user(users, name):
    for user in users:
        if user["name"] = name:
            return user
    return None

try:
    result = calculate_average([])
except:
    print("error")
"""

if __name__ == "__main__":
    print("=" * 60)
    print("Step 6: Code Reviewer in LangGraph")
    print("=" * 60)

    graph = build_graph()

    # Invoke with initial state
    final_state = graph.invoke({"code": BUGGY_CODE, "bugs": [], "style_notes": [], "summary": ""})

    print("\n" + "=" * 60)
    print(f"Bugs ({len(final_state['bugs'])} found):")
    for b in final_state["bugs"]:
        print(f"  Line {b.get('line','?')}: {b.get('description','?')}")

    print(f"\nStyle Notes ({len(final_state['style_notes'])} found):")
    for s in final_state["style_notes"]:
        print(f"  {s.get('note','?')}")

    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    print(final_state["summary"])
