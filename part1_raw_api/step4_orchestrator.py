"""
Step 4: Orchestrator + Parallel Workers + Summarizer
=====================================================
Concept: Orchestrator delegates work; Bug Finder + Style Agent run in PARALLEL
         (asyncio); Summarizer combines both outputs.

Pipeline:
    Code
     ↓
  Orchestrator  ──── decides to run both workers
     ├── Bug Finder Agent  ──┐  (parallel, asyncio)
     └── Style Agent      ──┤
                            ↓
                     Summarizer Agent → Final Report

Key ideas:
- asyncio.gather() runs agents concurrently
- Orchestrator uses tool_use to trigger workers (demonstrates routing)
- Summarizer receives ALL context and writes a human-readable report

Run: python step4_orchestrator.py
"""

import asyncio
import json
import anthropic

MODEL = "claude-sonnet-4-6"

# ── System Prompts ────────────────────────────────────────────────────────────

ORCHESTRATOR_SYSTEM = """You are an Orchestrator agent for a code review system.

Given code, decide which review workers to run. You have access to:
- run_bug_finder(code): finds bugs and errors
- run_style_review(code): checks style and conventions

Always run BOTH workers for a complete review. Call them in your response."""

BUG_FINDER_SYSTEM = """You are a Bug Finder agent. Analyze Python code and identify bugs.
Call run_linter first, then return JSON:
[{"line": <int>, "severity": "error"|"warning", "description": "...", "fix": "..."}]"""

STYLE_AGENT_SYSTEM = """You are a Style Review agent. Check Python code for style issues, PEP 8 compliance, and readability.
Return JSON: [{"line": <int>|null, "category": "naming"|"readability"|"pep8"|"structure", "note": "...", "suggestion": "..."}]"""

SUMMARIZER_SYSTEM = """You are a Code Review Summarizer. You receive:
1. The original code
2. Bug findings from the Bug Finder agent
3. Style findings from the Style agent

Write a clear, structured code review report with:
- Executive Summary (2-3 sentences)
- Critical Issues (bugs that must be fixed)
- Style Improvements (suggestions)
- Overall Rating: Needs Work / Acceptable / Good / Excellent

Be direct and actionable. Format as plain text."""

# ── Mock Linter Tool ──────────────────────────────────────────────────────────

LINTER_TOOL = {
    "name": "run_linter",
    "description": "Runs a static linter on Python code",
    "input_schema": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    },
}


def run_linter(code: str) -> dict:
    issues = []
    for i, line in enumerate(code.splitlines(), 1):
        if "except:" in line:
            issues.append({"line": i, "code": "E722", "message": "bare except"})
        if len(line.rstrip()) > 79:
            issues.append({"line": i, "code": "E501", "message": "line too long"})
    if "/" in code:
        issues.append({"line": 0, "code": "W401", "message": "possible division by zero"})
    return {"issues": issues}


# ── Async Worker Agents ───────────────────────────────────────────────────────

async def run_worker_async(name: str, system_prompt: str, user_message: str, use_linter: bool = False) -> list:
    """Async agent loop for parallel execution."""
    client = anthropic.AsyncAnthropic()
    messages = [{"role": "user", "content": user_message}]
    tools = [LINTER_TOOL] if use_linter else []

    print(f"  [{name}] Started (async)")

    while True:
        kwargs = dict(model=MODEL, max_tokens=1024, system=system_prompt, messages=messages)
        if tools:
            kwargs["tools"] = tools

        response = await client.messages.create(**kwargs)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text"):
                    text = block.text.strip()
                    pos = 0
                    while True:
                        start = text.find("[", pos)
                        if start == -1:
                            break
                        end = text.find("]", start)
                        while end != -1:
                            try:
                                result = json.loads(text[start:end + 1])
                                print(f"  [{name}] Done — {len(result)} items")
                                return result
                            except json.JSONDecodeError:
                                end = text.find("]", end + 1)
                        pos = start + 1
            print(f"  [{name}] Done (no JSON found)")
            return []

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use" and block.name == "run_linter":
                    print(f"  [{name}] Tool call: run_linter")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(run_linter(block.input["code"])),
                    })
            messages.append({"role": "user", "content": tool_results})


# ── Summarizer (sync, runs after workers finish) ──────────────────────────────

def run_summarizer(code: str, bugs: list, style_notes: list) -> str:
    client = anthropic.Anthropic()
    user_msg = (
        f"Summarize this code review.\n\n"
        f"Original code:\n```python\n{code}\n```\n\n"
        f"Bug findings:\n{json.dumps(bugs, indent=2)}\n\n"
        f"Style findings:\n{json.dumps(style_notes, indent=2)}"
    )
    print("  [Summarizer] Running...")
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SUMMARIZER_SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
    )
    for block in response.content:
        if hasattr(block, "text"):
            return block.text
    return "No summary generated."


# ── Orchestrator ──────────────────────────────────────────────────────────────

ORCHESTRATOR_TOOLS = [
    {
        "name": "run_bug_finder",
        "description": "Runs the Bug Finder agent on code",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    },
    {
        "name": "run_style_review",
        "description": "Runs the Style Review agent on code",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    },
]


async def orchestrate(code: str) -> str:
    """Orchestrator decides which workers to call, runs them in parallel."""
    client = anthropic.Anthropic()

    print("\n[Orchestrator] Deciding which workers to run...")
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        system=ORCHESTRATOR_SYSTEM,
        tools=ORCHESTRATOR_TOOLS,
        messages=[{"role": "user", "content": f"Please review this code:\n\n```python\n{code}\n```"}],
    )

    # Collect all tool calls the orchestrator wants to make
    worker_calls = []
    for block in response.content:
        if block.type == "tool_use":
            print(f"  [Orchestrator] Dispatching: {block.name}")
            worker_calls.append(block.name)

    print(f"\n[Orchestrator] Running {len(worker_calls)} workers in PARALLEL...")

    # ── PARALLEL EXECUTION ────────────────────────────────────────────────────
    bug_task = run_worker_async(
        "BugFinder",
        BUG_FINDER_SYSTEM,
        f"Find all bugs:\n```python\n{code}\n```",
        use_linter=True,
    )
    style_task = run_worker_async(
        "StyleAgent",
        STYLE_AGENT_SYSTEM,
        f"Review style:\n```python\n{code}\n```",
        use_linter=False,
    )

    # asyncio.gather runs both concurrently
    bugs, style_notes = await asyncio.gather(bug_task, style_task)

    print("\n[Orchestrator] Both workers done. Handing off to Summarizer...")

    # ── SUMMARIZER ────────────────────────────────────────────────────────────
    report = run_summarizer(code, bugs, style_notes)

    return report, bugs, style_notes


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
    print("Step 4: Orchestrator + Parallel Workers + Summarizer")
    print("=" * 60)

    report, bugs, style_notes = asyncio.run(orchestrate(BUGGY_CODE))

    print("\n" + "=" * 60)
    print("RAW WORKER OUTPUTS")
    print("=" * 60)
    print(f"\nBugs ({len(bugs)} found):")
    for b in bugs:
        print(f"  Line {b.get('line','?')}: {b.get('description','?')}")

    print(f"\nStyle Notes ({len(style_notes)} found):")
    for s in style_notes:
        print(f"  {s.get('note','?')}")

    print("\n" + "=" * 60)
    print("FINAL REVIEW REPORT (from Summarizer)")
    print("=" * 60)
    print(report)
