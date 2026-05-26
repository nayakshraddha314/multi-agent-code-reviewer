"""
Step 2: Single Agent — Bug Finder
==================================
Concept: An agent = LLM + system prompt + tool loop

This agent:
1. Receives buggy code
2. Can call a mock `run_linter` tool
3. Returns a structured list of bugs

Run: python step2_bug_finder.py
"""

import json
import anthropic

# ── Config ────────────────────────────────────────────────────────────────────

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are a Bug Finder agent. Your job is to analyze Python code and identify bugs, errors, and potential issues.

When given code, you MUST:
1. Call the run_linter tool first to get automated lint results
2. Combine lint output with your own analysis
3. Return a JSON list of bugs in this exact format:
   [{"line": <int>, "severity": "error"|"warning", "description": "<what's wrong>", "fix": "<how to fix it>"}]

Be specific and practical. Focus on actual bugs, not style."""

# ── Mock Tool ─────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "run_linter",
        "description": "Runs a static linter on Python code and returns lint warnings/errors",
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
    """Mock linter — in a real agent this would call pyflakes/pylint/etc."""
    issues = []
    lines = code.splitlines()
    for i, line in enumerate(lines, 1):
        if "==" in line and "if" not in line and "while" not in line and "assert" not in line:
            pass  # not a comparison issue just by itself
        if "except:" in line:
            issues.append({"line": i, "code": "E722", "message": "bare 'except:' catches all exceptions"})
        if line.strip().startswith("print ") and not line.strip().startswith("print("):
            issues.append({"line": i, "code": "E999", "message": "Python 2 print statement"})
        if "= None" in line and "==" not in line and "is" not in line:
            pass  # valid assignment
    # Always flag division without zero-check as a hint
    if "/" in code and "ZeroDivisionError" not in code:
        issues.append({"line": 0, "code": "W401", "message": "possible division by zero — no ZeroDivisionError guard found"})
    return {"issues": issues, "lines_checked": len(lines)}


# ── Agent Loop ────────────────────────────────────────────────────────────────

def run_bug_finder(code: str) -> list:
    """Run the Bug Finder agent on the given code. Returns list of bug dicts."""
    client = anthropic.Anthropic()

    messages = [
        {"role": "user", "content": f"Find all bugs in this Python code:\n\n```python\n{code}\n```"}
    ]

    print("  [BugFinder] Starting agent loop...")

    # Agent loop: keep going until the model stops calling tools
    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # Add assistant's response to message history
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Extract JSON from final text response
            # Scan for every [...] block and try each one until valid JSON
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
            return []

        if response.stop_reason == "tool_use":
            # Process each tool call
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"  [BugFinder] Calling tool: {block.name}({list(block.input.keys())})")
                    if block.name == "run_linter":
                        result = run_linter(block.input["code"])
                    else:
                        result = {"error": f"Unknown tool: {block.name}"}

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    })

            messages.append({"role": "user", "content": tool_results})


# ── Main ──────────────────────────────────────────────────────────────────────

BUGGY_CODE = """\
def calculate_average(numbers):
    total = 0
    for n in numbers:
        total =+ n          # bug: should be +=
    return total / len(numbers)  # bug: ZeroDivisionError if empty list

def find_user(users, name):
    for user in users:
        if user["name"] = name:   # bug: assignment instead of comparison
            return user
    return None

try:
    result = calculate_average([])
except:                            # bug: bare except
    print("error")
"""

if __name__ == "__main__":
    print("=" * 60)
    print("Step 2: Bug Finder Agent")
    print("=" * 60)
    print("\nAnalyzing code:\n")
    print(BUGGY_CODE)
    print("\n" + "-" * 60)

    bugs = run_bug_finder(BUGGY_CODE)

    print("\n[Bug Finder Results]")
    for i, bug in enumerate(bugs, 1):
        print(f"\n  Bug #{i}")
        print(f"    Line     : {bug.get('line', '?')}")
        print(f"    Severity : {bug.get('severity', '?')}")
        print(f"    Issue    : {bug.get('description', '?')}")
        print(f"    Fix      : {bug.get('fix', '?')}")

    print(f"\nTotal bugs found: {len(bugs)}")
