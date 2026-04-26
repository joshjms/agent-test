# agent-test-infra

A composable evaluation framework for testing Claude agent skills and subagents. Define an agent, a sandboxed environment, and a set of harnesses — run N trials and get back structured results.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Set your Anthropic API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Quick start

```python
import asyncio
from framework import (
    InlineAgent,
    FixtureEnvironment,
    SubmissionHarness, AssertionHarness,
    TestCase,
)

submission = SubmissionHarness()
assertion = AssertionHarness(submitted=True, max_tool_calls=5)

case = TestCase(
    agent=InlineAgent(
        system="Count the number of lines in data.txt and submit it.",
        tools=["Read"],
    ),
    environment=FixtureEnvironment(
        files={"data.txt": "line 1\nline 2\nline 3\n"},
        allowed_real=["Read"],
    ),
    harnesses=[submission, assertion],
    prompt="How many lines does data.txt have?",
    name="line-count",
    trials=3,
)

report = asyncio.run(case.run())
print(report.submission_rate())   # fraction of trials that submitted
assertion.assert_ok()
```

## Concepts

A test is assembled from four independently swappable parts:

| Part | Purpose |
|---|---|
| **Agent** | What's under test — a `FileAgent` loaded from a `.claude/agents/*.md` file, or an `InlineAgent` defined in Python. |
| **Environment** | A sandboxed tempdir pre-populated with fixture files, mock tools, and an allowlist of real tools the agent may use. |
| **Harnesses** | Composable capabilities (submission, tracing, assertions, scoring, budgets, …) attached to the run. |
| **Prompt** | The user message sent to the agent at the start of each trial. |

`TestCase.run()` executes the trials sequentially and returns a `Report`. Each `RunResult` inside the report exposes the full message trajectory plus all harness instances for inspection.

## Defining agents

### From a file

```python
from framework import FileAgent

agent = FileAgent("path/to/agent.md")
```

Agent files are markdown with YAML frontmatter:

```markdown
---
name: my-agent
description: Counts things.
tools:
  - Read
  - Bash
model: claude-sonnet-4-6
skills:
  - answer-format
---

You are a precise counting assistant. Always submit your answer with `mcp__harness__test_submit`.
```

### Inline

```python
from framework import InlineAgent

agent = InlineAgent(
    system="You are a coding assistant.",
    tools=["Read", "Bash"],
    model="claude-sonnet-4-6",
)
```

## Environments

`FixtureEnvironment` creates an isolated tempdir for each run.

```python
from framework import FixtureEnvironment, MockTool

env = FixtureEnvironment(
    # Files written to the tempdir before the agent starts
    files={
        "problem.py": "def solve(): ...",
        "data/input.csv": csv_content,
    },
    # Shell commands run in the tempdir during setup
    setup_commands=["git init", "pip install -q numpy"],
    # Python callable receiving the tempdir Path
    setup_fn=lambda root: (root / "config.json").write_text("{}"),
    # Path to a .py or .sh setup script
    setup_script=Path("fixtures/setup.sh"),
    # Real Claude tools the agent is allowed to use
    allowed_real=["Read", "Bash"],
    # Fake tools the agent can call (responses you control)
    mock_tools=[
        MockTool(
            name="fetch_price",
            description="Returns a stock price.",
            input_schema={"type": "object", "properties": {"ticker": {"type": "string"}}},
            handler=lambda args: {"price": 42.0},
        )
    ],
)
```

`NullEnvironment` is a no-op for tests that don't need filesystem isolation.

## Harnesses

All built-in harnesses are importable from `framework`. They can be freely combined — contributions (MCP tools, hooks, prompt suffixes) are merged automatically before each trial.

| Harness | What it does |
|---|---|
| `SubmissionHarness` | Registers `mcp__harness__test_submit`; optionally validates with a Pydantic schema. |
| `TracingHarness` | Records every tool call (pre and post) as `TraceEvent` objects. |
| `LiveTracingHarness` | Prints each tool call and outcome in real time with elapsed time. |
| `TimeoutHarness` | Blocks further tool calls after `max_tool_calls`. |
| `AssertionHarness` | Declarative post-run assertions; call `assert_ok()` or inspect `failures`. |
| `ScoringHarness` | Multi-dimensional rubric scoring with per-dimension weights. |
| `BudgetHarness` | Blocks tool calls once a token budget is exceeded. |
| `RetryHarness` | Injects retry hints via `additionalContext` after tool errors. |
| `SkillCoverageHarness` | Tracks skill invocations; validates expected/forbidden skills. |
| `MultiStepHarness` | Multi-round submit → feedback → submit workflows with per-step schemas. |

Full reference with code examples: [`framework/README.md`](framework/README.md).

### Example: submission + assertion

```python
submission = SubmissionHarness(schema=MyAnswer)
assertion = AssertionHarness(
    submitted=True,
    tool_called="Read",
    tool_not_called="Write",
    max_tool_calls=8,
    submission_matches=lambda args: args.get("verdict") == "correct",
)

report = await TestCase(..., harnesses=[submission, assertion]).run()
assertion.assert_ok()
print(submission.submission)
```

### Example: scoring

```python
scorer = ScoringHarness(rubric={
    "correctness": (0.7, lambda r: 1.0 if r.harnesses["submission"].submitted else 0.0),
    "efficiency":  (0.3, lambda r: max(0.0, 1.0 - r.total_tokens() / 10_000)),
})
results = await case.run()
scorer.compute(results[0])
print(scorer.score, scorer.breakdown)
```

### Example: multi-step

```python
from framework import MultiStepHarness, Step

def after_step1(args):
    (Path(env.cwd()) / "step1_result.txt").write_text(args["answer"])
    return "Step 1 recorded. Proceed to step 2."

harness = MultiStepHarness(steps=[
    Step(schema=Step1Schema, on_submit=after_step1),
    Step(schema=Step2Schema),
])
```

### Writing a custom harness

```python
from framework import Harness, HarnessContribution
from claude_agent_sdk import SdkMcpTool

class NoteHarness(Harness):
    def __init__(self):
        self.notes: list[str] = []

    def name(self) -> str:
        return "notes"

    def reset(self) -> None:
        self.notes = []

    def contribute(self) -> HarnessContribution:
        async def handler(args):
            self.notes.append(args["text"])
            return {"content": [{"type": "text", "text": "noted"}]}

        return HarnessContribution(
            mcp_tools=[SdkMcpTool(
                name="note",
                description="Record a note for the grader.",
                input_schema={"type": "object",
                              "properties": {"text": {"type": "string"}},
                              "required": ["text"]},
                handler=handler,
            )],
            allowed_tools=["mcp__harness__note"],
            prompt_suffix="\n\nUse `mcp__harness__note` to annotate your reasoning.",
        )
```

## Examples

| File | What it demonstrates |
|---|---|
| [`examples/evaluator.py`](examples/evaluator.py) | Evaluator subagent that reads a Python solution and submits a verdict; 5-trial run with success-rate assertion. |
| [`examples/multistep.py`](examples/multistep.py) | Two-stage data analysis: agent submits partial answers and the environment mutates between steps. |
| [`examples/trace_example.py`](examples/trace_example.py) | Real-time tracing with `LiveTracingHarness`; validates final submission against an expected value. |
| [`examples/skill_ab.py`](examples/skill_ab.py) | A/B test comparing agent output with and without a skill active. |

Run any example from the repo root:

```bash
python examples/evaluator.py
```

## Report API

```python
report = await case.run()

report.submission_rate()          # fraction of trials that submitted
report.token_usage()              # {"input": int, "output": int, "cache_read": int, "cache_creation": int}
report.trials                     # list[RunResult]

result = report.trials[0]
result.total_tokens()             # input + output tokens for this trial
result.harnesses["submission"]    # the SubmissionHarness instance after this trial
result.trajectory                 # full SDK message stream
```

## Project layout

```
framework/          # Core library
  agent.py          # FileAgent, InlineAgent
  environment.py    # FixtureEnvironment, NullEnvironment, MockTool
  harness.py        # All harness implementations
  testcase.py       # TestCase, RunResult, Report
  __init__.py       # Public exports
examples/           # Runnable example tests
tests/              # Unit tests (pytest)
docs/               # Extended documentation
PLAN.md             # Feature roadmap
```
