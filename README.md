# Multi-Agent Code Reviewer — Learning Session

A hands-on 60-minute workshop for learning multi-agent systems by building a Code Reviewer twice: once with the raw Claude API, once with LangGraph.

## Quick Start

```bash
cd code_reviewer
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...

# Run each step in order:
python part1_raw_api/step2_bug_finder.py
python part1_raw_api/step3_handoff.py
python part1_raw_api/step4_orchestrator.py
python part2_langgraph/step6_langgraph.py

# Open UI in browser (no server needed):
open ui/step1_concept.html
```

## Session Structure

| Step | File | Time | Pattern |
|------|------|------|---------|
| 1 | `ui/step1_concept.html` | 5 min | What is an agent? (concept + diagram) |
| 2 | `part1_raw_api/step2_bug_finder.py` | 10 min | Single agent + tool use |
| 3 | `part1_raw_api/step3_handoff.py` | 10 min | Sequential handoff |
| 4 | `part1_raw_api/step4_orchestrator.py` | 10 min | Orchestrator + parallel workers |
| 5 | `ui/step5_langgraph_concept.html` | 5 min | LangGraph concepts |
| 6 | `part2_langgraph/step6_langgraph.py` | 15 min | Rebuild in LangGraph |
| ★ | `ui/dashboard.html` | 5 min | Comparison + decision guide |

## Architecture

```
Code Input
    ↓
Orchestrator Agent
    ├── Bug Finder Agent  → bugs list
    └── Style Agent       → style notes
          ↓ (both finish)
    Summarizer Agent → Final Review Report
```

## Patterns Covered

- **Agent Loop**: LLM + system prompt + while loop + tool dispatch
- **Tool Use**: `run_linter` mock tool, Claude decides when to call it
- **Sequential Handoff**: Agent 1 output → Agent 2 context
- **Parallel Workers**: `asyncio.gather()` / LangGraph `Send()`
- **Orchestrator**: Meta-agent that routes work to specialists
- **Fan-in**: Summarizer waits for all workers, combines results

## File Structure

```
code_reviewer/
  part1_raw_api/
    step2_bug_finder.py      # single agent + tool use
    step3_handoff.py         # sequential handoff
    step4_orchestrator.py    # orchestrator + parallel + summarizer
  part2_langgraph/
    step6_langgraph.py       # full LangGraph rebuild
  ui/
    step1_concept.html       # agent anatomy diagram
    step2_agent_config.html  # live config editor
    step3_handoff.html       # handoff visualization
    step4_orchestrator.html  # full system diagram
    step5_langgraph_concept.html  # graph visualization
    step6_langgraph.html     # interactive node inspector
    dashboard.html           # comparison + tradeoffs
  requirements.txt
  README.md
```
