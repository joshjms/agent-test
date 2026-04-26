# framework/

Deterministic evaluation harness for `.claude/agents/*.md` subagents.

## Public API

```python
from framework import (
    FileAgent, InlineAgent,
    FixtureEnvironment, NullEnvironment, MockTool,
    SubmissionHarness, TracingHarness, LiveTracingHarness, TimeoutHarness,
    AssertionHarness, ScoringHarness, BudgetHarness, RetryHarness,
    TestCase,
)
```

A test is assembled from four independently swappable parts:

1. **Agent** — what's being tested (`FileAgent("path/to/agent.md")`).
2. **Environment** — a tempdir of fixture files, mock tools, and allowed
   real tools (`FixtureEnvironment(files={...})`).
3. **Harnesses** — one or more composable capabilities attached to the run.
4. **Prompt** — the user message kicked into `query()`.

Call `await TestCase(...).run()` to execute N trials and get back a
`Report`. Each `RunResult` exposes the full trajectory plus the (shared)
harness instances so you can assert on captured state.

## Harness reference

### `SubmissionHarness`
Registers `mcp__harness__test_submit` so the agent can report its answer.
Pass a Pydantic `schema` to validate submissions; invalid ones are returned
as errors to the agent so it can self-correct.

```python
submission = SubmissionHarness(schema=MyAnswer)
# after run:
assert submission.submitted
print(submission.submission)
```

### `TracingHarness`
Records every tool call (pre and post) as `TraceEvent` objects.

```python
tracing = TracingHarness()
# after run:
for evt in tracing.tool_calls():   # pre-events only, in order
    print(evt.tool, evt.args)
```

### `LiveTracingHarness`
Prints each tool call and its outcome in real time as the agent runs.
Pass `print_fn` to redirect output to a logger or buffer.

```python
live = LiveTracingHarness()           # prints to stdout
live = LiveTracingHarness(my_logger)  # custom sink
```

### `TimeoutHarness`
Blocks further tool calls after `max_tool_calls` have been made.

```python
TimeoutHarness(max_tool_calls=10)
```

### `AssertionHarness`
Declarative post-run assertions. Call `assert_ok()` to raise on failure,
or read `failures` for a list of strings.

```python
a = AssertionHarness(
    submitted=True,
    tool_called="Bash",          # bare name or list
    tool_not_called="Write",
    max_tool_calls=5,
    submission_matches=lambda args: args.get("count") == 5,
)
# after run:
a.assert_ok()
```

`tool_called` / `tool_not_called` match bare names (e.g. `"Bash"`) against
both `"Bash"` and any `"mcp__server__Bash"` form.

### `ScoringHarness`
Multi-dimensional rubric scoring. Each dimension maps to a `(weight, scorer)`
pair where scorer receives the `RunResult` and returns a float in `[0, 1]`.
Call `compute(result)` after the trial.

```python
scorer = ScoringHarness(rubric={
    "correctness": (0.7, lambda r: 1.0 if r.harnesses["submission"].submitted else 0.0),
    "efficiency":  (0.3, lambda r: max(0.0, 1.0 - r.total_tokens() / 10_000)),
})
result = (await case.run())[0]
scorer.compute(result)
print(scorer.score, scorer.breakdown)
```

### `BudgetHarness`
Blocks further tool calls when an `input + output` token budget is exceeded.
Token counts are read from `AssistantMessage.usage` as messages stream in.

```python
BudgetHarness(max_tokens=8_000)
# after run:
print(budget.tokens_used, budget.tripped)
```

### `MultiStepHarness` + `Step`
Multi-round submit → feedback → submit workflows. The agent calls
`mcp__harness__test_submit` once per step; after each intermediate step it
receives feedback and continues running. Only after the final step does it stop.

```python
from pathlib import Path
from framework import MultiStepHarness, Step, FixtureEnvironment

env = FixtureEnvironment(files={"task.txt": "Solve step 1."}, ...)

def after_step1(args):
    root = Path(env.cwd())
    (root / "step1.txt").write_text(args["answer"])
    (root / "task.txt").write_text("Now solve step 2 using step1.txt.")
    return "Step 1 recorded. Read task.txt for step 2 instructions."

harness = MultiStepHarness(steps=[
    Step(schema=Step1Answer, on_submit=after_step1),
    Step(schema=Step2Answer),   # final step — no on_submit needed
])
```

`Step` fields:
- `schema` — optional Pydantic model; validation failures are returned as
  errors so the agent can self-correct.
- `on_submit(args: dict) -> str | None` — called after successful validation;
  return a string to use as feedback, or `None` to use the static `feedback`.
  May be sync or async.
- `feedback` — static fallback string sent to the agent after this step.

`MultiStepHarness` attributes after the run:
- `submissions` — list of accepted objects (Pydantic instances or raw dicts), one per step.
- `current_step` — index of the next awaiting step (`== len(steps)` when done).
- `completed` — `True` once all steps have been accepted.
- `rejected` — list of `{"step": int, "args": dict}` for each failed validation.

### `SkillCoverageHarness`
Tracks which skills the agent invoked via the Skill tool. Handles both the
bare `Skill` form (all-skills mode) and the `Skill(name)` form (per-skill
allowlist).

```python
sc = SkillCoverageHarness(
    expected=["answer-format"],   # must be invoked
    forbidden=["other-skill"],    # must not be invoked
)
# after run:
print(sc.invoked)        # ["answer-format"]
print(sc.coverage_rate)  # 1.0
sc.assert_ok()           # raises if missing or unexpected
```

All three constructor arguments are optional — omitting both `expected` and
`forbidden` gives a pure observation harness: `sc.invoked` records every
skill called, and `sc.coverage_rate` is always `1.0`.

### `RetryHarness`
Encourages the model to retry failed tool calls by injecting an
`additionalContext` note after each error response (up to `max_retries`
times per tool). Does not automatically re-execute tool calls — that is
not possible through the hook API.

```python
RetryHarness(max_retries=3)
# after run:
print(retry.retry_counts)  # {"Bash": 1}
print(retry.exhausted)     # set of tools whose retry budget ran out
```

---

## `HarnessContribution` fields

`contribute()` returns a `HarnessContribution`. All fields are additive
and merged across harnesses before the run starts:

| Field | Purpose |
|---|---|
| `mcp_tools` | `SdkMcpTool` instances added to the shared `harness` MCP server. Expose via `mcp__harness__<name>` in `allowed_tools`. |
| `allowed_tools` | Extra entries added to the run's allow-list. |
| `pre_tool_hooks` | Async callables — `PreToolUse` hooks. Return `{"decision": "block", "reason": "..."}` to reject a tool call. |
| `post_tool_hooks` | Async callables — `PostToolUse` hooks. Return `{"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": "..."}}` to inject context. |
| `message_hooks` | Async callables — called with each SDK message as it arrives (e.g. `AssistantMessage`, `ResultMessage`). Used for real-time token tracking. |

## `FixtureEnvironment` setup phases

Setup runs in this order:

1. **`files`** — dict of `{"relative/path": "content"}` written to the tempdir.
2. **`setup_commands`** — list of shell strings, each run with `cwd=tempdir`.
3. **`setup_fn`** — a sync or async Python callable receiving the tempdir `Path`.
4. **`setup_script`** — path to a `.py` or `.sh` file run in the tempdir.

`setup_script` dispatches by extension: `.py` → `python3`, everything else → `bash`.
The tempdir path is available as `sys.argv[1]` / `$1` and as `AGENT_TEST_DIR`.

```python
# Shell script setup
FixtureEnvironment(
    allowed_real=["Bash", "Read"],
    setup_script=Path("fixtures/setup.sh"),
)

# Python script setup
FixtureEnvironment(
    allowed_real=["Bash", "Read"],
    setup_script=Path("fixtures/setup.py"),
)
```

A sample `setup.py`:

```python
import sys, pathlib
root = pathlib.Path(sys.argv[1])
(root / "data.json").write_text('{"value": 42}')
```

A sample `setup.sh`:

```bash
#!/usr/bin/env bash
ROOT="$1"   # or: ROOT="$AGENT_TEST_DIR"
echo '{"value": 42}' > "$ROOT/data.json"
git init "$ROOT"
```
| `prompt_suffix` | Text appended to the agent's system prompt. |

## Adding a custom Harness

```python
from framework import Harness, HarnessContribution
from claude_agent_sdk import SdkMcpTool

class NoteHarness(Harness):
    def __init__(self) -> None:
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

Implementation rules:

- `reset()` must clear everything captured during a previous trial —
  the same instance is reused across `TestCase.trials`.
- Harness names are used as keys in `RunResult.harnesses`; keep them
  unique within a test.
- Hooks run in the order `TestCase` registers them. Returning `{}` is
  the no-op response.
