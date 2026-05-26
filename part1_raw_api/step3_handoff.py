"""
Step 3: Two Agents — Bug Finder → Style Agent (Sequential Handoff)
===================================================================
Concept: Output from Agent 1 becomes input context for Agent 2.

Pipeline:
    Code → Bug Finder Agent → [bugs list]
                                    ↓
                         Style Agent (code + bugs as context) → [style notes]

Key ideas:
- Each agent has a focused, different persona
- Context is passed explicitly between agents
- Sequential: Style agent sees Bug Finder's work

Run: python step3_handoff.py
"""

import json
import anthropic

MODEL = "claude-sonnet-4-6"

# ── Agent 1: Bug Finder ───────────────────────────────────────────────────────

BUG_FINDER_SYSTEM = """You are a Bug Finder agent. Analyze Python code for bugs, errors, and logical issues.

Call the run_linter tool first, then return a JSON list:
[{"line": <int>, "severity": "error"|"warning", "description": "...", "fix": "..."}]"""

# ── Agent 2: Style Agent ──────────────────────────────────────────────────────

STYLE_AGENT_SYSTEM = """You are a Style Review agent. Your job is to evaluate Python code quality, readability, and PEP 8 compliance.

You will receive: (1) the original code, and (2) bugs already found by the Bug Finder agent.
Focus ONLY on style issues — do NOT repeat bugs already identified.

Return a JSON list of style notes:
[{"line": <int>|null, "category": "naming"|"readability"|"pep8"|"structure", "note": "...", "suggestion": "..."}]"""

# ── Shared Tool ───────────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "run_linter",
        "description": "Runs a static linter on Python code",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to lint"}
            },
            "required": ["code"],
        },
    }
]


def run_linter(code: str) -> dict:
    issues = []
    for i, line in enumerate(code.splitlines(), 1):
        if "except:" in line:
            issues.append({"line": i, "code": "E722", "message": "bare except"})
        if len(line) > 79:
            issues.append({"line": i, "code": "E501", "message": f"line too long ({len(line)} > 79)"})
    if "/" in code:
        issues.append({"line": 0, "code": "W401", "message": "possible division by zero"})
    return {"issues": issues}


# ── Generic Agent Runner ──────────────────────────────────────────────────────

def run_agent(name: str, system_prompt: str, user_message: str, use_tools: bool = True):
    """Reusable agent loop. Returns parsed JSON list or raw string."""
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": user_message}]

    print(f"  [{name}] Starting...")

    while True:
        kwargs = dict(
            model=MODEL,
            max_tokens=1024,
            system=system_prompt,
            messages=messages,
        )
        if use_tools:
            kwargs["tools"] = TOOLS

        response = client.messages.create(**kwargs)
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
                                return json.loads(text[start:end + 1])
                            except json.JSONDecodeError:
                                end = text.find("]", end + 1)
                        pos = start + 1
                    return text
            return []

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"  [{name}] Tool call: {block.name}")
                    result = run_linter(block.input["code"]) if block.name == "run_linter" else {}
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    })
            messages.append({"role": "user", "content": tool_results})


# ── Handoff Pipeline ──────────────────────────────────────────────────────────

def review_code(code: str) -> dict:
    """Run Bug Finder → pass output to Style Agent."""

    # Stage 1: Bug Finder
    print("\n[Stage 1] Running Bug Finder Agent...")
    bugs = run_agent(
        name="BugFinder",
        system_prompt=BUG_FINDER_SYSTEM,
        user_message=f"Find all bugs in this Python code:\n\n```python\n{code}\n```",
    )
    if not isinstance(bugs, list):
        bugs = []

    # ── HANDOFF ── pass code + bugs to Style Agent
    bugs_summary = json.dumps(bugs, indent=2)
    style_prompt = (
        f"Review this Python code for style issues.\n\n"
        f"Code:\n```python\n{code}\n```\n\n"
        f"Bugs already identified (do NOT repeat these):\n{bugs_summary}"
    )

    # Stage 2: Style Agent
    print("\n[Stage 2] Running Style Agent (with Bug Finder context)...")
    style_notes = run_agent(
        name="StyleAgent",
        system_prompt=STYLE_AGENT_SYSTEM,
        user_message=style_prompt,
        use_tools=False,  # Style agent doesn't need linter
    )
    if not isinstance(style_notes, list):
        style_notes = []

    return {"bugs": bugs, "style_notes": style_notes}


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
    print("Step 3: Bug Finder → Style Agent (Sequential Handoff)")
    print("=" * 60)

    result = review_code(BUGGY_CODE)

    print("\n" + "=" * 60)
    print("[Bug Finder Results]")
    for bug in result["bugs"]:
        print(f"  Line {bug.get('line','?')} [{bug.get('severity','?')}]: {bug.get('description','?')}")
        print(f"    Fix: {bug.get('fix','?')}")

    print("\n[Style Agent Results]")
    for note in result["style_notes"]:
        line = f"Line {note.get('line')}" if note.get("line") else "General"
        print(f"  {line} [{note.get('category','?')}]: {note.get('note','?')}")
        print(f"    Suggestion: {note.get('suggestion','?')}")

    print(f"\nSummary: {len(result['bugs'])} bugs, {len(result['style_notes'])} style issues")
